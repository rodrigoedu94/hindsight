"""A status lookup, retry timer or policy change must not consume an unconfirmed session turn."""

import json
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.memory_engine import OperationValidationError
from hindsight_api.engine.schema import fq_table
from hindsight_api.engine.task_backend import WorkerTaskBackend
from hindsight_api.worker.exceptions import DeferOperation
from hindsight_api.worker.poller import WorkerPoller
from tests.session_regression_helpers import install_crash_once_retain, set_env, temp_bank
from tests.test_session_terminal_replay import _append, _assert_unsaved, _children, _queue_and_lose_reply, _status

pytestmark = [pytest.mark.asyncio, pytest.mark.memory_backend_incompatible]


async def test_deleted_child_cannot_confirm_an_unwritten_session(memory, request_context, monkeypatch):
    async with temp_bank(memory, request_context) as bank:
        sync, child, plan = await _queue_and_lose_reply(bank, monkeypatch)
        with monkeypatch.context() as outage:
            outage.setattr(
                memory, "_maybe_update_parent_operation", AsyncMock(side_effect=RuntimeError("rollup failed"))
            )
            await memory.cancel_operation(bank.bank_id, child["operation_id"], request_context=request_context)
        with pytest.raises(OperationValidationError) as exc_info:
            await memory.delete_operation(bank.bank_id, child["operation_id"], request_context=request_context)
        assert exc_info.value.status_code == 409
        async with (await memory._get_backend()).acquire() as conn:
            await conn.execute(
                "DELETE FROM async_operations WHERE operation_id=$1 AND bank_id=$2",
                uuid.UUID(child["operation_id"]),
                bank.bank_id,
            )
        parent = plan["operation_id"]
        detail = await memory.get_operation_status(bank.bank_id, parent, request_context=request_context)
        assert detail["child_operations"] == []
        assert detail["status"] == "pending"
        assert await _status(bank, parent) == "pending"
        with pytest.raises(RuntimeError, match="incomplete child receipts"):
            await memory.sessions.run_sync(sync)
        assert not await bank.documents()
        assert await bank.save_plan("s1") == plan
        await _assert_unsaved(bank)


@pytest.mark.parametrize("mutation", ["completed", "deleted"])
async def test_unreliable_parent_cannot_discard_or_resubmit_a_pending_turn(
    memory, request_context, monkeypatch, mutation
):
    async with temp_bank(memory, request_context) as bank:
        sync, child, plan = await _queue_and_lose_reply(bank, monkeypatch)
        # Simulate a stale rollup or a parent deleted by an older release.
        sql = (
            "DELETE FROM async_operations"
            if mutation == "deleted"
            else "UPDATE async_operations SET status='completed'"
        )
        async with (await memory._get_backend()).acquire() as conn:
            await conn.execute(
                sql + " WHERE operation_id=$1 AND bank_id=$2", uuid.UUID(plan["operation_id"]), bank.bank_id
            )
        with pytest.raises(DeferOperation):
            await memory.sessions.run_sync(sync)
        (retained,) = await _children(bank, "pending")
        assert retained["operation_id"] == child["operation_id"]
        assert await bank.save_plan("s1") == plan
        await _assert_unsaved(bank)


async def test_new_turn_respects_failure_backoff_but_can_wake_an_idle_save(memory, request_context, monkeypatch):
    monkeypatch.setattr(memory, "_task_backend", WorkerTaskBackend())
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    later = datetime.now(timezone.utc) + timedelta(minutes=10)
    backend = await memory._get_backend()
    async with temp_bank(memory, request_context) as bank:
        await bank.set_document_text(True)
        await _append(bank, "first")
        for retry_count, message_id in ((1, "second"), (0, "third")):
            async with backend.acquire() as conn:
                await conn.execute(
                    "UPDATE async_operations SET next_retry_at=$1, retry_count=$2 "
                    "WHERE bank_id=$3 AND operation_type='session_sync' AND status='pending'",
                    later,
                    retry_count,
                    bank.bank_id,
                )
            await _append(bank, message_id)
            async with backend.acquire() as conn:
                (row,) = await conn.fetch(
                    "SELECT next_retry_at, retry_count FROM async_operations "
                    "WHERE bank_id=$1 AND operation_type='session_sync' AND status='pending'",
                    bank.bank_id,
                )
            assert row["retry_count"] == retry_count
            assert (row["next_retry_at"] is not None) == bool(retry_count)


async def test_reenabling_text_keeps_a_pending_replace_executable(memory, request_context, monkeypatch):
    monkeypatch.setattr(memory.sessions, "_queue", AsyncMock())
    monkeypatch.setattr(memory, "_task_backend", WorkerTaskBackend())
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "0")
    calls = install_crash_once_retain(memory, monkeypatch)
    async with temp_bank(memory, request_context) as bank:
        await bank.set_document_text(False)
        await _append(bank, "first")
        sync = {"type": "session_sync", "bank_id": bank.bank_id, "session_id": "s1"}
        with pytest.raises(RuntimeError, match="simulated worker crash"):
            await memory.sessions.run_sync(sync)
        plan = await bank.save_plan("s1")
        (child,) = await _children(bank, "pending")
        assert child["contents"][0]["update_mode"] == "replace"
        await bank.set_document_text(True)
        for attempt in (0, 1):
            with pytest.raises(DeferOperation):
                await memory.execute_task({**sync, "_retry_count": attempt})
            assert await bank.save_plan("s1") == plan
            await _assert_unsaved(bank)
        await memory.execute_task(child)
        await memory.sessions.run_sync(sync)
        (doc,) = await bank.documents()
        assert doc["id"] == calls[0]["document_id"]
        assert await bank.units(doc["id"])
        assert await bank.save_plan("s1") is None
        assert len(await _children(bank, "completed")) == 1
        assert {call["operation_id"] for call in calls} == {plan["operation_id"]}


async def _insert_parent(conn, bank_id, parent):
    await conn.execute(
        "INSERT INTO async_operations (operation_id,bank_id,operation_type,status,result_metadata) "
        "VALUES ($1,$2,'batch_retain','pending',$3::jsonb)",
        parent,
        bank_id,
        json.dumps({"num_sub_batches": 12, "is_parent": True}),
    )


async def _insert_child(conn, bank_id, parent, index):
    child = uuid.uuid4()
    metadata = {"parent_operation_id": str(parent), "sub_batch_index": index, "total_sub_batches": 12}
    await conn.execute(
        "INSERT INTO async_operations (operation_id,bank_id,operation_type,status,result_metadata) "
        "VALUES ($1,$2,'retain','completed',$3::jsonb)",
        child,
        bank_id,
        json.dumps(metadata),
    )
    return child


async def test_partial_batch_stays_pending_until_all_twelve_children_finish(memory, request_context):
    async with temp_bank(memory, request_context) as bank:
        await bank.set_document_text(True)
        parent = uuid.uuid4()
        backend = await memory._get_backend()
        async with backend.acquire() as conn, conn.transaction():
            await _insert_parent(conn, bank.bank_id, parent)
            for index in reversed(range(1, 12)):
                child = await _insert_child(conn, bank.bank_id, parent, index)
            await memory._maybe_update_parent_operation(str(child), conn)
        assert await _status(bank, str(parent)) == "pending"
        partial = await memory.get_operation_status(bank.bank_id, str(parent), request_context=request_context)
        assert partial["status"] == "pending"
        assert [x["sub_batch_index"] for x in partial["child_operations"]] == list(range(1, 12))
        async with backend.acquire() as conn:
            await _insert_child(conn, bank.bank_id, parent, 0)
        complete = await memory.get_operation_status(bank.bank_id, str(parent), request_context=request_context)
        assert complete["status"] == "completed"
        assert [x["sub_batch_index"] for x in complete["child_operations"]] == list(range(12))


async def test_worker_recovery_rejects_an_incomplete_terminal_batch(memory, request_context, monkeypatch):
    async with temp_bank(memory, request_context) as bank:
        await bank.set_document_text(True)
        backend = await memory._get_backend()
        poller = WorkerPoller(backend=backend, worker_id="receipt-test", executor=AsyncMock())
        parent = uuid.uuid4()
        async with backend.acquire() as conn, conn.transaction():
            await _insert_parent(conn, bank.bank_id, parent)
            child = await _insert_child(conn, bank.bank_id, parent, 1)
            await poller._maybe_update_parent_operation(str(child), None, conn)
        assert await _status(bank, str(parent)) == "pending"
        candidates = [{"operation_id": parent, "bank_id": bank.bank_id}]
        monkeypatch.setattr(backend.ops, "fetch_reconcilable_batch_parents", AsyncMock(return_value=candidates))
        assert await poller._reconcile_orphaned_parents(None) == 1
        assert await _status(bank, str(parent)) == "failed"


async def test_pruning_preserves_parent_and_child_of_an_open_save_plan(memory, request_context, monkeypatch):
    async with temp_bank(memory, request_context) as bank:
        _, child, plan = await _queue_and_lose_reply(bank, monkeypatch)
        await memory.cancel_operation(bank.bank_id, child["operation_id"], request_context=request_context)
        backend = await memory._get_backend()
        cutoff = datetime(1990, 1, 1, tzinfo=timezone.utc)
        async with backend.acquire() as conn, conn.transaction():
            await conn.execute(
                "UPDATE async_operations SET updated_at=$1 WHERE bank_id=$2", cutoff - timedelta(days=1), bank.bank_id
            )
            await backend.ops.prune_terminal_operations(conn, fq_table("async_operations"), cutoff, batch_size=100)
        for op in (plan["operation_id"], child["operation_id"]):
            assert await _status(bank, op) == "cancelled"
        await _assert_unsaved(bank)
