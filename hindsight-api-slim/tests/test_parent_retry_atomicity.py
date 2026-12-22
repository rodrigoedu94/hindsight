"""Retry sees a consistent batch even if a worker finishes or the request fails mid-write."""

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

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
        _, (done, newer, current) = await _seed_batch(bank, "pending", ["completed", "processing", "processing"])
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
        # One folded member has since been picked up again by the same worker.
        task = ClaimedTask(
            done,
            {},
            None,
            folded_operation_ids=[newer, current],
            claimed_at=now,
            member_claimed_at={newer: now - timedelta(seconds=1), current: now},
        )
        poller = WorkerPoller(backend=backend, worker_id=worker, executor=AsyncMock())
        await poller._schedule_retry_all(task, now + timedelta(minutes=1), "delayed retry")
        assert await _status(bank, done) == "completed"
        assert await _status(bank, newer) == "processing"
        assert await _status(bank, current) == "pending"
