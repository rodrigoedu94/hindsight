"""Retry sees a consistent batch even if a worker finishes or the request fails mid-write."""

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from hindsight_api.engine.db.oracle import OracleLiteralStr
from hindsight_api.extensions import OperationValidationError
from hindsight_api.worker.poller import ClaimedTask, WorkerPoller
from tests.session_regression_helpers import temp_bank
from tests.test_session_terminal_replay import _assert_unsaved, _queue_and_lose_reply, _status

pytestmark = [pytest.mark.asyncio, pytest.mark.memory_backend_incompatible]


async def test_interrupted_parent_retry_never_exposes_or_keeps_a_partial_requeue(memory, request_context, monkeypatch):
    async with temp_bank(memory, request_context) as bank:
        _, child, plan = await _queue_and_lose_reply(bank, monkeypatch)
        parent_id, child_id = plan["operation_id"], child["operation_id"]
        await memory.cancel_operation(bank.bank_id, child_id, request_context=request_context)
        backend = await memory._get_backend()
        async with backend.acquire() as conn:
            connection_type = type(conn)
        execute = connection_type.execute
        observed = []

        async def interrupt_after_child(connection, query, *args, **kwargs):
            result = await execute(connection, query, *args, **kwargs)
            if "UPDATE" in query.upper() and any(parent_id in str(arg) for arg in args):
                # A separate reader should still see the pre-retry state of both rows.
                observed.append((await _status(bank, parent_id), await _status(bank, child_id)))
                raise RuntimeError("interrupted after child write")
            return result

        with monkeypatch.context() as failure:
            failure.setattr(connection_type, "execute", interrupt_after_child)
            with pytest.raises(RuntimeError, match="interrupted after child write"):
                await memory.retry_operation(bank.bank_id, parent_id, request_context=request_context)
        assert observed == [("cancelled", "cancelled")]
        assert await _status(bank, parent_id) == await _status(bank, child_id) == "cancelled"
        assert await bank.save_plan("s1") == plan
        await _assert_unsaved(bank)
        await memory.retry_operation(bank.bank_id, parent_id, request_context=request_context)
        assert await _status(bank, parent_id) == await _status(bank, child_id) == "pending"


async def _seed_batch(bank, parent_status, statuses):
    await bank.set_document_text(True)
    parent = uuid.uuid4()
    children = [uuid.uuid4() for _ in statuses]
    async with (await bank.memory._get_backend()).acquire() as conn, conn.transaction():
        await conn.execute(
            "INSERT INTO async_operations (operation_id, bank_id, operation_type, status, result_metadata) "
            "VALUES ($1, $2, 'batch_retain', $3, $4::jsonb)",
            parent,
            bank.bank_id,
            parent_status,
            json.dumps({"is_parent": True, "num_sub_batches": len(statuses)}),
        )
        for index, (child, status) in enumerate(zip(children, statuses, strict=True)):
            await conn.execute(
                "INSERT INTO async_operations (operation_id, bank_id, operation_type, status, task_payload, result_metadata) "
                "VALUES ($1, $2, 'retain', $3, $4::jsonb, $5::jsonb)",
                child,
                bank.bank_id,
                status,
                json.dumps({"operation_id": str(child), "type": "batch_retain", "bank_id": bank.bank_id}),
                json.dumps(
                    {"parent_operation_id": str(parent), "sub_batch_index": index, "total_sub_batches": len(statuses)}
                ),
            )
    return str(parent), [str(child) for child in children]


async def test_retry_of_completed_parent_rolls_back_all_child_updates(memory, request_context):
    async with temp_bank(memory, request_context) as bank:
        parent, (child,) = await _seed_batch(bank, "completed", ["failed"])
        with pytest.raises(OperationValidationError) as rejected:
            await memory.retry_operation(bank.bank_id, parent, request_context=request_context)
        assert rejected.value.status_code == 409
        assert await _status(bank, parent) == "completed"
        assert await _status(bank, child) == "failed"


async def test_concurrent_retries_and_worker_completion_only_requeue_missing_work(memory, request_context):
    async with temp_bank(memory, request_context) as bank:
        parent, (done, stopped, running) = await _seed_batch(bank, "pending", ["completed", "cancelled", "processing"])
        results = await asyncio.wait_for(
            asyncio.gather(
                memory.retry_operation(bank.bank_id, parent, request_context=request_context),
                memory.retry_operation(bank.bank_id, parent, request_context=request_context),
                memory._mark_operation_completed(running),
            ),
            timeout=30,
        )
        assert results[0]["success"] and results[1]["success"]
        assert await _status(bank, parent) == await _status(bank, stopped) == "pending"
        assert await _status(bank, done) == await _status(bank, running) == "completed"
        await memory._mark_operation_completed(stopped)
        assert await _status(bank, parent) == "completed"


async def test_parent_retry_rejects_a_still_active_cancelled_child(memory, request_context, monkeypatch):
    async with temp_bank(memory, request_context) as bank:
        parent, (child,) = await _seed_batch(bank, "cancelled", ["cancelled"])
        with monkeypatch.context() as active:
            active.setattr(memory, "_is_operation_active", lambda op, schema: op == child)
            with pytest.raises(OperationValidationError) as rejected:
                await memory.retry_operation(bank.bank_id, parent, request_context=request_context)
            assert rejected.value.status_code == 409
        assert await _status(bank, child) == await _status(bank, parent) == "cancelled"
        await memory.retry_operation(bank.bank_id, parent, request_context=request_context)
        assert await _status(bank, child) == "pending"


async def test_stale_worker_retry_cannot_reopen_finished_or_reclaimed_work(memory, request_context):
    async with temp_bank(memory, request_context) as bank:
        _, (done, newer, unknown, current) = await _seed_batch(bank, "pending", ["completed", *["processing"] * 3])
        backend = await memory._get_backend()
        now = datetime.now(timezone.utc).replace(microsecond=0)
        worker = "retry-test-worker"
        async with backend.acquire() as conn:
            await conn.execute(
                "UPDATE async_operations SET worker_id=$1, claimed_at=$2 WHERE bank_id=$3 AND operation_type='retain'",
                worker,
                now,
                bank.bank_id,
            )
        # A later attempt on the same worker and a peer without a claim token must both survive.
        before = await _retains(bank)
        task = ClaimedTask(
            done,
            {},
            None,
            folded_operation_ids=[newer, unknown, current],
            claimed_at=now,
            member_claimed_at={newer: now - timedelta(seconds=1), current: now},
        )
        poller = WorkerPoller(backend=backend, worker_id=worker, executor=AsyncMock())
        await poller._schedule_retry_all(task, now + timedelta(minutes=1), "delayed retry")
        assert await _status(bank, done) == "completed"
        after = await _retains(bank)
        assert after[newer] == before[newer]
        assert after[unknown] == before[unknown]
        assert after[current]["status"] == "pending"
        assert after[current]["retry_count"] == (before[current]["retry_count"] or 0) + 1


async def _retains(bank):
    async with (await bank.memory._get_backend()).acquire() as conn:
        rows = await conn.fetch(
            "SELECT * FROM async_operations WHERE bank_id = $1 AND operation_type = 'retain'", bank.bank_id
        )
        return {
            str(row["operation_id"]): {**dict(row), "result_metadata": conn.parse_json(row["result_metadata"])}
            for row in rows
        }


async def _claim_for_defer(bank, operation_ids, worker, stamp):
    async with (await bank.memory._get_backend()).acquire() as conn:
        for operation_id in operation_ids:
            await conn.execute(
                "UPDATE async_operations SET worker_id = $2, claimed_at = $3, retry_count = 2 WHERE operation_id = $1",
                uuid.UUID(operation_id),
                OracleLiteralStr(worker),
                stamp,
            )


async def test_defer_matches_each_processing_claim(memory, request_context):
    async with temp_bank(memory, request_context) as bank:
        statuses = [
            "processing",
            "completed",
            "failed",
            "pending",
            "cancelled",
            "processing",
            "processing",
            "processing",
        ]
        _, ids = await _seed_batch(bank, "pending", statuses)
        primary, done, failed, waiting, cancelled, other, newer, missing = ids
        worker = str(uuid.uuid4()).upper()
        stamp = datetime.now(timezone.utc).replace(microsecond=0)
        later = stamp + timedelta(seconds=1)
        await _claim_for_defer(bank, ids, worker, stamp)
        await _claim_for_defer(bank, [other], "another-worker", stamp)
        await _claim_for_defer(bank, [newer], worker, later)
        before = await _retains(bank)
        removed = str(uuid.uuid4())
        peers = [done, failed, waiting, cancelled, other, newer, removed]
        task = ClaimedTask(
            primary,
            {},
            None,
            folded_operation_ids=[*peers, missing],
            claimed_at=stamp,
            member_claimed_at=dict.fromkeys(peers, stamp),
        )
        poller = WorkerPoller(backend=await memory._get_backend(), worker_id=worker, executor=AsyncMock())
        due = stamp + timedelta(minutes=5)
        await poller._defer_all(task, due, "quota", {"defers": 1})
        after = await _retains(bank)
        current = after.pop(primary)
        original = before.pop(primary)
        assert after == before
        assert current["status"] == "pending"
        assert current["claimed_at"] is None and current["worker_id"] is None
        assert current["next_retry_at"] == due
        assert current["retry_count"] == 2 and current["error_message"] is None
        assert current["result_metadata"] == {**original["result_metadata"], "defers": 1}


async def test_partial_defer_replay_preserves_reclaimed_primary(memory, request_context, monkeypatch):
    async with temp_bank(memory, request_context) as bank:
        _, (primary, peer) = await _seed_batch(bank, "pending", ["processing", "processing"])
        worker = "same-worker"
        first = datetime.now(timezone.utc).replace(microsecond=0)
        second = first + timedelta(seconds=1)
        await _claim_for_defer(bank, [primary], worker, first)
        await _claim_for_defer(bank, [peer], worker, second)
        task = ClaimedTask(
            primary, {}, None, folded_operation_ids=[peer], claimed_at=first, member_claimed_at={peer: second}
        )
        backend = await memory._get_backend()
        poller = WorkerPoller(backend=backend, worker_id=worker, executor=AsyncMock())
        due = second + timedelta(minutes=5)
        defer = poller._defer_operation
        reclaimed = None

        async def interrupt_peer(operation_id, *args, **kwargs):
            nonlocal reclaimed
            if operation_id == peer and reclaimed is None:
                async with backend.acquire() as conn:
                    await conn.execute(
                        "UPDATE async_operations SET status='processing', worker_id=$2, claimed_at=$3, next_retry_at=NULL "
                        "WHERE operation_id=$1 AND status='pending'",
                        uuid.UUID(primary),
                        worker,
                        second,
                    )
                reclaimed = (await _retains(bank))[primary]
                raise ConnectionResetError("connection lost before second write")
            await defer(operation_id, *args, **kwargs)

        monkeypatch.setattr(poller, "_defer_operation", interrupt_peer)
        monkeypatch.setattr(poller, "_exit_process", lambda: pytest.fail("terminal write exhausted its retries"))
        with patch("hindsight_api.worker.poller.asyncio", wraps=asyncio) as clock:
            clock.sleep = AsyncMock()
            assert await poller._write_terminal(
                task, "deferred", lambda: poller._defer_all(task, due, "quota", {"defers": 2})
            )
            clock.sleep.assert_awaited_once()
        after = await _retains(bank)
        assert reclaimed is not None and reclaimed["status"] == "processing" and reclaimed["claimed_at"] == second
        assert after[primary] == reclaimed
        assert after[peer]["status"] == "pending" and after[peer]["next_retry_at"] == due
        assert after[peer]["result_metadata"]["defers"] == 2 and after[peer]["retry_count"] == 2
