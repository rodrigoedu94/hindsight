"""Shared model handshakes must release their loop-local HTTP client."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine import shared_models


@pytest.mark.parametrize("pid", [1, 2])
async def test_handshake_closes_on_success_and_stale_port(tmp_path, monkeypatch, pid):
    monkeypatch.setenv(shared_models.STATE_DIR_ENV, str(tmp_path))
    (tmp_path / "example.json").write_text('{"key":"example","pid":1,"port":12345}')
    handshake = AsyncMock()
    handshake.info.return_value = SimpleNamespace(key="example", pid=pid, dimension=64)
    connection = AsyncMock()
    clients = iter([handshake, connection])
    monkeypatch.setattr(shared_models, "_ServerConnection", lambda *args, **kwargs: next(clients))
    result = await shared_models._connect("example", 2)
    assert result is (connection if pid == 1 else None)
    handshake.close.assert_awaited_once()
    connection.close.assert_not_awaited()


async def test_reconnect_keeps_active_request_alive(monkeypatch):
    import asyncio

    old, new = AsyncMock(), AsyncMock()
    spec = shared_models.SharedModelSpec(
        kind="embeddings", model_name="test", force_cpu=True, trust_remote_code=False, max_concurrent=2
    )
    handle = shared_models._SharedHandle(spec, AsyncMock(), start_timeout=1, request_timeout=1)
    handle.connection = old
    monkeypatch.setattr(shared_models, "attach", AsyncMock(return_value=new))
    started, finish = asyncio.Event(), asyncio.Event()

    async def slow(connection):
        started.set()
        await finish.wait()
        connection.close.assert_not_awaited()
        return "done"

    async def reconnect(connection):
        if connection is old:
            raise TimeoutError
        return "retried"

    pending = asyncio.create_task(handle.run(slow, AsyncMock()))
    await started.wait()
    try:
        assert await handle.run(reconnect, AsyncMock()) == "retried"
    finally:
        finish.set()
        await pending
    old.close.assert_awaited_once()
    new.close.assert_not_awaited()
