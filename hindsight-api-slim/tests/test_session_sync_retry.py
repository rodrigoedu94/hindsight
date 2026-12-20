"""Session delivery after a committed append loses its sync submission."""

from unittest.mock import AsyncMock

import pytest

from hindsight_api.config import clear_config_cache
from hindsight_api.engine.sessions.service import SYNC_TASK
from hindsight_api.engine.task_backend import WorkerTaskBackend
from hindsight_api.worker.exceptions import DeferOperation
from tests.test_sessions import _bank, _column, _env, _record_retains, _req, _turns


@pytest.fixture(autouse=True)
def _session_config(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_ENABLE_SESSIONS", "true")
    monkeypatch.setenv("HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "10")
    _env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "600000")
    yield
    clear_config_cache()


async def _pending(memory, bank):
    async with (await memory._get_backend()).acquire() as conn:
        return await conn.fetchval(
            "SELECT count(*) FROM async_operations WHERE bank_id = $1 AND operation_type = $2 AND status = 'pending'",
            bank,
            SYNC_TASK,
        )


@pytest.mark.asyncio
async def test_enqueue_failure_after_commit_is_retryable(api_client, memory, request_context, monkeypatch):
    bank = _bank()
    await memory.ensure_bank_profile(bank_id=bank, request_context=request_context)
    url = f"/v1/default/banks/{bank}/sessions/s1"
    batch = {"messages": [{"id": "a", "role": "user", "content": "hello"}], "session": {"document": True}}
    with monkeypatch.context() as m:
        m.setattr(memory, "_submit_async_operation", AsyncMock(side_effect=ConnectionError("queue offline")))
        response = await api_client.post(url, json=batch)
    assert response.status_code == 500
    assert "same message IDs" in response.json()["detail"]
    assert await _turns(memory, bank, "s1", request_context) == [("user", "hello")]
    assert await _pending(memory, bank) == 0
    submitted = _record_retains(memory, monkeypatch)
    for _ in range(2):
        assert (await api_client.post(url, json=batch)).status_code == 200
    assert len(submitted) == 1
    assert await _column(memory, bank, "s1", "saved_seq") == 1


@pytest.mark.asyncio
async def test_duplicate_requeues_one_idle_save_without_recounting_the_turn(memory, request_context, monkeypatch):
    bank, service = _bank(), memory.sessions
    await memory.ensure_bank_profile(bank_id=bank, request_context=request_context)
    monkeypatch.setattr(memory, "_task_backend", WorkerTaskBackend())
    batch = _req({"id": "a", "role": "user", "text": "hello"}, {"kind": "turn_end"}, document=True, thoughts=False)
    with monkeypatch.context() as m:
        # A previous server could acknowledge the turn without ever persisting the sync.
        m.setattr(service, "_queue_sync", AsyncMock())
        await service.append(bank, "s1", batch, request_context=request_context)
    before = await service.get(bank, "s1", request_context=request_context)
    assert await _pending(memory, bank) == 0
    for _ in range(2):
        await service.append(bank, "s1", batch, request_context=request_context)
    assert await _pending(memory, bank) == 1
    after = await service.get(bank, "s1", request_context=request_context)
    assert after.last_event_at == before.last_event_at
    assert (after.message_count, after.turn_count, after.turns_since_save) == (1, 1, 1)
    task = {"bank_id": bank, "session_id": "s1"}
    submitted = _record_retains(memory, monkeypatch)
    with pytest.raises(DeferOperation):
        await service.run_sync(task)
    assert not submitted
    _env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "0")
    await service.run_sync(task)
    await service.run_sync(task)
    assert len(submitted) == 1
    assert await _column(memory, bank, "s1", "saved_seq") == 1


@pytest.mark.asyncio
async def test_duplicate_without_document_or_thoughts_never_queues(memory, request_context, monkeypatch):
    bank = _bank()
    queue = AsyncMock()
    monkeypatch.setattr(memory.sessions, "_queue_sync", queue)
    batch = _req({"id": "a", "role": "user", "text": "hello"}, document=False, thoughts=False)
    for _ in range(2):
        await memory.sessions.append(bank, "s1", batch, request_context=request_context)
    queue.assert_not_awaited()
    assert await _turns(memory, bank, "s1", request_context) == [("user", "hello")]
