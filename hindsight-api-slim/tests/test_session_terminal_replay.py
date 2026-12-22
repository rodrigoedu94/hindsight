"""Recover an interrupted session save through the existing retain retry API."""

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from hindsight_api.config import get_config
from hindsight_api.engine.response_models import Budget
from hindsight_api.engine.sessions.models import SessionMessage, SessionOptions
from hindsight_api.engine.task_backend import WorkerTaskBackend
from hindsight_api.extensions import OperationValidationError
from hindsight_api.worker.exceptions import DeferOperation, RetryTaskAt
from tests.session_regression_helpers import install_crash_once_retain, set_env, temp_bank

pytestmark = [pytest.mark.asyncio, pytest.mark.memory_backend_incompatible]


async def _append(bank, key):
    msg = SessionMessage(id=key, role="user", content=f"Orion milestone {key} is confirmed.")
    await bank.append_turn("s1", [msg], SessionOptions(document=True, thoughts=False, drop_saved_turns=True))


async def _children(bank, status):
    async with (await bank.memory._get_backend()).acquire() as conn:
        rows = await conn.fetch(
            "SELECT task_payload FROM async_operations WHERE bank_id=$1 AND operation_type='retain' AND status=$2",
            bank.bank_id,
            status,
        )
        return [conn.parse_json(row["task_payload"]) for row in rows]


async def _interrupt(bank, status):
    await bank.set_document_text(True)
    await _append(bank, "first")
    sync = {"type": "session_sync", "bank_id": bank.bank_id, "session_id": "s1"}
    with pytest.raises(RuntimeError, match="simulated worker crash"):
        await bank.memory.sessions.run_sync(sync)
    (child,) = await _children(bank, "pending")
    if status == "failed":
        await bank.memory._mark_operation_failed(child["operation_id"], "interrupted", "")
    else:
        await bank.memory.cancel_operation(bank.bank_id, child["operation_id"], request_context=bank.request_context)
    return sync, child["operation_id"]


async def _assert_blocked(bank, sync, status):
    memory = bank.memory
    plan = await bank.save_plan("s1")
    message = f"{plan['operation_id']} is {status}"
    before = datetime.now(timezone.utc)
    with pytest.raises(RetryTaskAt, match=message) as retry:
        await memory.execute_task(dict(sync))
    assert retry.value.retry_at >= before + timedelta(seconds=30)
    await _append(bank, "second")
    with pytest.raises(RuntimeError, match=message):
        await memory.execute_task({**sync, "_retry_count": get_config().worker_max_retries})
    assert await bank.save_plan("s1") == plan
    assert not await _children(bank, "pending")
    turns = await memory.sessions.read_turns(bank.bank_id, "s1", request_context=bank.request_context)
    assert [turn.id for turn in turns.items] == ["first", "second"]
    return plan["operation_id"]


@pytest.mark.parametrize("status", ["failed", "cancelled"])
async def test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn(
    memory, request_context, monkeypatch, status
):
    monkeypatch.setattr(memory.sessions, "_queue", AsyncMock())
    monkeypatch.setattr(memory, "_task_backend", WorkerTaskBackend())
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "120000")
    set_env(monkeypatch, "HINDSIGHT_API_WORKER_MAX_RETRIES", "2")
    set_env(monkeypatch, "HINDSIGHT_API_WORKER_TASK_RETRY_BACKOFF_SECONDS", "30")
    calls = install_crash_once_retain(memory, monkeypatch)
    async with temp_bank(memory, request_context) as bank:
        sync, child_id = await _interrupt(bank, status)
        parent_id = await _assert_blocked(bank, sync, status)
        assert {c["operation_id"] for c in calls} == {parent_id}
        (blocked,) = await _children(bank, status)
        assert blocked["operation_id"] == child_id

        await memory.retry_operation(bank.bank_id, parent_id, request_context=request_context)
        (first,) = await _children(bank, "pending")
        assert first["operation_id"] == child_id
        await memory.execute_task(first)
        with pytest.raises(DeferOperation):
            await memory.sessions.run_sync(sync)
        with pytest.raises(DeferOperation):
            await memory.sessions.run_sync(sync)
        (second,) = await _children(bank, "pending")
        assert second["operation_id"] != child_id
        assert (await bank.save_plan("s1"))["to_seq"] == 2
        summary = await memory.sessions.get(bank.bank_id, "s1", request_context=request_context)
        assert (summary.saved_turn_count, summary.unsaved_turn_count) == (1, 1)
        await memory.execute_task(second)
        await memory.sessions.run_sync(sync)

        assert len(await _children(bank, "completed")) == 2
        assert await bank.save_plan("s1") is None
        summary = await memory.sessions.get(bank.bank_id, "s1", request_context=request_context)
        assert (summary.saved_turn_count, summary.unsaved_turn_count) == (2, 0)
        (doc,) = await bank.documents()
        assert doc["original_text"].count("Orion milestone first") == 1
        assert doc["original_text"].count("Orion milestone second") == 1
        await _verify_recovered_memory(bank)


async def _verify_recovered_memory(bank):
    units = await bank.units()
    query = "What Orion milestones were confirmed?"
    recalled = await bank.recall(query)
    for name in ("first", "second"):
        phrase = f"milestone {name}"
        assert sum(unit["text"].count(phrase) for unit in units) == 1
        assert any(phrase in record.text for record in recalled.results)
    result = await bank.memory.reflect_async(
        bank_id=bank.bank_id, query=query, budget=Budget.LOW, max_tokens=500, request_context=bank.request_context
    )
    assert result.text.strip()


async def test_concurrent_syncs_after_lost_reply_share_one_committed_batch(memory, request_context, monkeypatch):
    monkeypatch.setattr(memory.sessions, "_queue", AsyncMock())
    monkeypatch.setattr(memory, "_task_backend", WorkerTaskBackend())
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    calls = install_crash_once_retain(memory, monkeypatch)
    async with temp_bank(memory, request_context) as bank:
        await _append(bank, "first")
        sync = {"bank_id": bank.bank_id, "session_id": "s1"}
        with pytest.raises(RuntimeError, match="simulated worker crash"):
            await memory.sessions.run_sync(sync)
        submit = memory.submit_async_retain
        barrier = asyncio.Barrier(2)

        async def overlap(*args, **kwargs):
            await asyncio.wait_for(barrier.wait(), timeout=10)
            return await submit(*args, **kwargs)

        monkeypatch.setattr(memory, "submit_async_retain", overlap)
        outcomes = await asyncio.gather(
            memory.sessions.run_sync(sync), memory.sessions.run_sync(sync), return_exceptions=True
        )
        assert all(isinstance(result, DeferOperation) for result in outcomes)
        assert len(calls) == 3 and len({c["operation_id"] for c in calls}) == 1
        (child,) = await _children(bank, "pending")
        assert (await bank.save_plan("s1"))["operation_id"] == calls[0]["operation_id"]
        await _assert_unsaved(bank)
        monkeypatch.setattr(memory, "submit_async_retain", submit)
        await memory.execute_task(child)
        await _lose_completed_parent(bank, calls[0]["operation_id"])
        await memory.sessions.run_sync(sync)
        assert await bank.save_plan("s1") is None
        summary = await memory.sessions.get(bank.bank_id, "s1", request_context=request_context)
        assert summary.saved_turn_count == 1
        (doc,) = await bank.documents()
        assert doc["original_text"].count("Orion milestone first") == 1


async def _lose_completed_parent(bank, parent_id):
    with pytest.raises(OperationValidationError) as blocked:
        await bank.memory.delete_operation(bank.bank_id, parent_id, request_context=bank.request_context)
    assert blocked.value.status_code == 409
    # A prior version could prune a finished parent before its session confirmed.
    async with (await bank.memory._get_backend()).acquire() as conn:
        await conn.execute(
            "DELETE FROM async_operations WHERE operation_id=$1 AND bank_id=$2", uuid.UUID(parent_id), bank.bank_id
        )


async def _assert_unsaved(bank):
    service = bank.memory.sessions
    summary = await service.get(bank.bank_id, "s1", request_context=bank.request_context)
    assert (summary.saved_turn_count, summary.unsaved_turn_count) == (0, 1)
    turns = await service.read_turns(bank.bank_id, "s1", request_context=bank.request_context)
    assert [turn.id for turn in turns.items] == ["first"]


async def _status(bank, operation_id):
    async with (await bank.memory._get_backend()).acquire() as conn:
        row = await conn.fetchrow(
            "SELECT status FROM async_operations WHERE bank_id=$1 AND operation_id=$2",
            bank.bank_id,
            uuid.UUID(operation_id),
        )
        return row["status"]


async def _queue_and_lose_reply(bank, monkeypatch):
    memory = bank.memory
    monkeypatch.setattr(memory.sessions, "_queue", AsyncMock())
    monkeypatch.setattr(memory, "_task_backend", WorkerTaskBackend())
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    install_crash_once_retain(memory, monkeypatch)
    await bank.set_document_text(True)
    await _append(bank, "first")
    sync = {"bank_id": bank.bank_id, "session_id": "s1"}
    with pytest.raises(RuntimeError, match="simulated worker crash"):
        await memory.sessions.run_sync(sync)
    (child,) = await _children(bank, "pending")
    return sync, child, await bank.save_plan("s1")


async def test_cancelled_child_without_rollup_preserves_turns_until_explicit_retry(
    memory, request_context, monkeypatch
):
    async with temp_bank(memory, request_context) as bank:
        sync, child, plan = await _queue_and_lose_reply(bank, monkeypatch)
        with monkeypatch.context() as outage:
            outage.setattr(
                memory, "_maybe_update_parent_operation", AsyncMock(side_effect=RuntimeError("rollup failed"))
            )
            await memory.cancel_operation(bank.bank_id, child["operation_id"], request_context=request_context)
        parent = plan["operation_id"]
        assert await _status(bank, parent) == "pending"
        assert await _status(bank, child["operation_id"]) == "cancelled"
        with pytest.raises(RuntimeError, match="cancelled"):
            await memory.sessions.run_sync(sync)
        assert await bank.save_plan("s1") == plan
        await _assert_unsaved(bank)
        assert not await _children(bank, "pending")
        await memory.retry_operation(bank.bank_id, parent, request_context=request_context)
        with pytest.raises(DeferOperation):
            await memory.sessions.run_sync(sync)
        await _assert_unsaved(bank)
        (retried,) = await _children(bank, "pending")
        assert retried["operation_id"] == child["operation_id"]
        await memory.execute_task(retried)
        await memory.sessions.run_sync(sync)
        assert await bank.save_plan("s1") is None
        (doc,) = await bank.documents()
        assert doc["original_text"].count("Orion milestone first") == 1


async def test_cancelled_parent_does_not_strand_already_materialized_child(memory, request_context, monkeypatch):
    async with temp_bank(memory, request_context) as bank:
        sync, child, plan = await _queue_and_lose_reply(bank, monkeypatch)
        parent = plan["operation_id"]
        await memory.cancel_operation(bank.bank_id, parent, request_context=request_context)
        await _assert_unsaved(bank)
        await memory.execute_task(child)
        assert await _status(bank, parent) == "cancelled"
        assert await _status(bank, child["operation_id"]) == "completed"
        await memory.sessions.run_sync(sync)
        assert await bank.save_plan("s1") is None
        assert await _status(bank, parent) == "cancelled"
        assert len(await _children(bank, "completed")) == 1
        assert not await _children(bank, "pending")
        (doc,) = await bank.documents()
        assert doc["original_text"].count("Orion milestone first") == 1
