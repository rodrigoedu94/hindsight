"""Regression test for session-save replay after the bank's text policy changes."""

import uuid
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.sessions.models import SessionMessage, SessionOptions
from hindsight_api.engine.task_backend import WorkerTaskBackend
from tests.session_regression_helpers import install_crash_once_retain, set_env, temp_bank


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
@pytest.mark.parametrize("complete_before_policy_change", [False, True])
async def test_replay_marks_turns_saved_only_if_old_target_completed(
    memory, request_context, monkeypatch, complete_before_policy_change
):
    monkeypatch.setattr(memory.sessions, "_queue", AsyncMock())
    monkeypatch.setattr(memory, "_task_backend", WorkerTaskBackend())
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    calls = install_crash_once_retain(memory, monkeypatch)
    async with temp_bank(memory, request_context) as bank:
        await bank.set_document_text(True)
        msg = SessionMessage(id="a", role="user", content="Alice leads the Orion project.")
        await bank.append_turn("s1", [msg], SessionOptions(document=True, thoughts=False, drop_saved_turns=True))
        sync = {"bank_id": bank.bank_id, "session_id": "s1"}
        with pytest.raises(RuntimeError, match="simulated worker crash"):
            await memory.sessions.run_sync(sync)
        plan = await bank.save_plan("s1")
        assert plan["operation_id"] == calls[0]["operation_id"]

        backend = await memory._get_backend()
        async with backend.acquire() as conn:
            rows = await conn.fetch(
                "SELECT task_payload, status FROM async_operations WHERE bank_id=$1 AND operation_type='retain'",
                bank.bank_id,
            )
            (child,) = rows
            assert child["status"] == "pending"
            payload = conn.parse_json(child["task_payload"])
        assert payload["contents"][0]["update_mode"] == "append"

        if complete_before_policy_change:
            await memory.execute_task(payload)
            await bank.set_document_text(False)
            await memory.sessions.run_sync(sync)
            assert await bank.save_plan("s1") is None
            summary = await memory.sessions.get(bank.bank_id, "s1", request_context=request_context)
            assert summary.saved_turn_count == 1
            (doc,) = await bank.documents()
            assert doc["id"] == calls[0]["document_id"]
            assert await bank.units(doc["id"])
            return

        await bank.set_document_text(False)
        with pytest.raises(RuntimeError, match="has not confirmed the planned document"):
            await memory.sessions.run_sync(sync)
        assert calls[1]["update_mode"] == "replace" and calls[1]["operation_id"] == plan["operation_id"]
        assert await bank.save_plan("s1") == plan

        await memory.execute_task(payload)
        async with backend.acquire() as conn:
            status = await conn.fetchrow(
                "SELECT status, error_message FROM async_operations WHERE operation_id=$1",
                uuid.UUID(payload["operation_id"]),
            )
        assert status["status"] == "failed"
        assert "not supported when document text storage" in status["error_message"]
        assert not await bank.documents()

        await bank.set_document_text(True)
        with pytest.raises(RuntimeError, match=f"{plan['operation_id']} is failed"):
            await memory.sessions.run_sync(sync)
        summary = await memory.sessions.get(bank.bank_id, "s1", request_context=request_context)
        assert summary.saved_turn_count == 0 and await bank.save_plan("s1") == plan
        turns = await memory.sessions.read_turns(bank.bank_id, "s1", request_context=request_context)
        assert [turn.content for turn in turns.items] == [msg.content]
        async with backend.acquire() as conn:
            retain_jobs = await conn.fetchval(
                "SELECT count(*) FROM async_operations WHERE bank_id=$1 AND operation_type='retain'",
                bank.bank_id,
            )
        assert retain_jobs == 1


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_save_keeps_turns_if_retain_returns_without_a_receipt(memory, request_context, monkeypatch):
    monkeypatch.setattr(memory.sessions, "_queue", AsyncMock())
    submit = AsyncMock(return_value={})
    monkeypatch.setattr(memory, "submit_async_retain", submit)
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    async with temp_bank(memory, request_context) as bank:
        msg = SessionMessage(id="a", role="user", content="Alice leads the Orion project.")
        await bank.append_turn("s1", [msg], SessionOptions(document=True, thoughts=False, drop_saved_turns=True))
        sync = {"bank_id": bank.bank_id, "session_id": "s1"}
        for _ in range(2):
            with pytest.raises(RuntimeError, match="no durable receipt"):
                await memory.sessions.run_sync(sync)
        assert submit.await_count == 2
        assert {call.kwargs["operation_id"] for call in submit.await_args_list} == {
            (await bank.save_plan("s1"))["operation_id"]
        }
        summary = await memory.sessions.get(bank.bank_id, "s1", request_context=request_context)
        assert summary.saved_turn_count == 0
        assert (await bank.save_plan("s1"))["to_seq"] == 1
        turns = await memory.sessions.read_turns(bank.bank_id, "s1", request_context=request_context)
        assert [turn.content for turn in turns.items] == [msg.content]
