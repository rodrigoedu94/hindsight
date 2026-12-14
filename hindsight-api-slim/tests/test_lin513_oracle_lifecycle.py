"""Regression tests for LIN-513 Oracle 26ai lifecycle, sizing, and prewarm fixes."""

from __future__ import annotations

import asyncio
import gc
import logging
import types
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from hindsight_api._oracle_config import OracleRerankerConfig
from hindsight_api.engine import oracle_indb
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.oracle_indb import (
    OracleInDbClient,
    OracleInDbCrossEncoder,
    OracleInDbEmbeddings,
    OraclePoolSpec,
    close_pools_for_loop,
)
from hindsight_api.tracing import get_span_recorder


def _make_dummy_engine(embeddings: Any, *, cross_encoder: Any = None) -> MemoryEngine:
    return MemoryEngine(
        db_url="postgresql://localhost/hindsight_test",
        memory_llm_provider="none",
        embeddings=embeddings,
        cross_encoder=cross_encoder,
        skip_llm_verification=True,
    )


def _bounded_mock_pool(max_size: int) -> types.SimpleNamespace:
    sem = asyncio.Semaphore(max_size)
    free: list[Mock] = []
    for idx in range(max_size):
        cur = Mock(execute=AsyncMock(), fetchone=AsyncMock(return_value=(0.5,)), close=Mock())
        conn = Mock(spec=["call_timeout", "close", "cursor", "id"], call_timeout=0, close=AsyncMock(), id=idx)
        conn.cursor = Mock(return_value=cur)
        free.append(conn)
    pool = types.SimpleNamespace(max=max_size, _free=free, closed=False)

    async def acquire() -> Mock:
        await sem.acquire()
        return free.pop(0)

    async def release(conn: Mock) -> None:
        free.append(conn)
        sem.release()

    async def close(*, force: bool = False) -> None:
        pool.closed = True

    pool.acquire = acquire
    pool.release = release
    pool.drop = release
    pool.close = close
    return pool


@pytest.mark.asyncio
async def test_pool_cache_isolates_distinct_client_sizing_without_deadlock() -> None:
    """LIN-513 #1: clients sharing (url, pool_key) with different sizing must get distinct pools."""
    loop = asyncio.get_running_loop()
    await close_pools_for_loop(loop)
    created: list[tuple[int, int, types.SimpleNamespace]] = []

    def fake_create_pool_async(**kwargs: Any) -> types.SimpleNamespace:
        pool = _bounded_mock_pool(max_size=int(kwargs["max"]))
        created.append((int(kwargs["min"]), int(kwargs["max"]), pool))
        return pool

    fake_oracledb = Mock(create_pool_async=fake_create_pool_async)
    dsn = "oracle://u:p@localhost:1521/FREEPDB1"

    small_client = OracleInDbClient(
        dsn,
        max_concurrent=1,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_1", min_sessions=1),
    )
    large_client = OracleInDbClient(
        dsn,
        max_concurrent=4,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_1", min_sessions=2),
    )
    same_as_large = OracleInDbClient(
        dsn,
        max_concurrent=4,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_1", min_sessions=2),
    )

    with patch("hindsight_api.engine.oracle_indb._import_oracledb", return_value=fake_oracledb):
        pool_small = await small_client._get_pool()
        pool_large = await large_client._get_pool()
        pool_large_again = await same_as_large._get_pool()

        assert pool_small is not pool_large
        assert pool_large is pool_large_again
        assert [(c[0], c[1]) for c in created] == [(1, 1), (2, 4)]

        async with small_client.acquire(), large_client.acquire(), large_client.acquire():
            warmed = await asyncio.wait_for(
                large_client.prewarm_sessions(2, "SELECT 1 FROM DUAL", {}, timeout=0.5),
                timeout=1.0,
            )
        assert warmed == 2
    await close_pools_for_loop(loop)


@pytest.mark.asyncio
async def test_prewarm_sessions_zero_disables_prewarming_while_default_auto_warms(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """LIN-513 #2: explicit prewarm_sessions=0 must warm 0 extra sessions; default/auto warms up to 2."""
    dsn = "oracle://u:p@localhost:1521/FREEPDB1"
    ce_disabled = OracleInDbCrossEncoder(
        database_url=dsn, model_name="HS_RERANK_1", max_concurrent=4, prewarm_sessions=0
    )
    assert ce_disabled._target_prewarm_sessions() == 0
    assert ce_disabled._client is not None
    assert ce_disabled._client.min_sessions == 1

    with (
        caplog.at_level(logging.INFO),
        patch.object(ce_disabled._client, "verify_mining_model", AsyncMock()),
        patch.object(ce_disabled._client, "fetch_single", AsyncMock(return_value=0.5)),
        patch.object(ce_disabled._client, "prewarm_sessions", AsyncMock()) as prewarm_mock,
    ):
        await ce_disabled.initialize()
        prewarm_mock.assert_not_awaited()
    assert "warmed_sessions=0" in caplog.text

    ce_default = OracleInDbCrossEncoder(database_url=dsn, model_name="HS_RERANK_1", max_concurrent=4)
    assert ce_default._target_prewarm_sessions() == 2
    ce_negative = OracleInDbCrossEncoder(
        database_url=dsn, model_name="HS_RERANK_1", max_concurrent=4, prewarm_sessions=-1
    )
    assert ce_negative._target_prewarm_sessions() == 2


def test_prewarm_config_env_parsing_zero_vs_default_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    """LIN-513 #2: env var 0 disables prewarm while unset defaults to auto sentinel (< 0)."""
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_ORACLE_PREWARM_SESSIONS", "0")
    disabled_cfg = OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")
    assert disabled_cfg.prewarm_sessions == 0

    monkeypatch.delenv("HINDSIGHT_API_RERANKER_ORACLE_PREWARM_SESSIONS", raising=False)
    default_cfg = OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")
    assert default_cfg.prewarm_sessions < 0


@pytest.mark.asyncio
async def test_memory_engine_finalizer_closes_providers_on_gc_when_ref_hits_zero() -> None:
    """LIN-513 #4: GC'd MemoryEngine without close() must still close providers when refcount reaches zero."""
    loop = asyncio.get_running_loop()
    await close_pools_for_loop(loop)
    created: list[types.SimpleNamespace] = []

    def fake_create_pool_async(**kwargs: Any) -> types.SimpleNamespace:
        pool = _bounded_mock_pool(max_size=int(kwargs["max"]))
        created.append(pool)
        return pool

    dsn = "oracle://u:p@localhost:1521/FREEPDB1"
    emb = OracleInDbEmbeddings(database_url=dsn, model_name="HS_EMBED_GC")
    ce = OracleInDbCrossEncoder(database_url=dsn, model_name="HS_RERANK_GC")
    with patch(
        "hindsight_api.engine.oracle_indb._import_oracledb",
        return_value=Mock(create_pool_async=fake_create_pool_async),
    ):
        assert emb._client is not None and ce._client is not None
        await emb._client._get_pool()
        await ce._client._get_pool()

    def make_engine() -> MemoryEngine:
        return MemoryEngine(
            db_url="postgresql://localhost/hindsight_test",
            memory_llm_provider="none",
            embeddings=emb,
            cross_encoder=ce,
            skip_llm_verification=True,
        )

    engine1 = make_engine()
    engine2 = make_engine()

    del engine1
    gc.collect()
    await asyncio.sleep(0)
    assert created[0].closed is False and created[1].closed is False

    del engine2
    gc.collect()
    await asyncio.sleep(0)
    assert created[0].closed is True and created[1].closed is True
    assert loop not in oracle_indb._loop_pools


def test_memory_engine_finalizer_closes_providers_outside_event_loop() -> None:
    """LIN-513 #4: GC'd MemoryEngine outside any running loop still closes async providers via finalizer."""
    closed_flags: list[str] = []

    class _DummyAsyncProvider:
        async def aclose(self) -> None:
            closed_flags.append("closed")

    provider = _DummyAsyncProvider()
    engine = MemoryEngine(
        db_url="postgresql://localhost/hindsight_test",
        memory_llm_provider="none",
        embeddings=provider,  # type: ignore[arg-type]
        skip_llm_verification=True,
    )
    recorder = engine._llm_recorder
    assert recorder in get_span_recorder()._recorders

    del engine
    gc.collect()
    assert closed_flags == ["closed"]
    assert recorder not in get_span_recorder()._recorders


@pytest.mark.asyncio
async def test_finalizer_skips_close_if_provider_reacquired_before_task_runs() -> None:
    """LIN-513 adversarial #1: re-acquiring a provider before the scheduled finalizer task runs keeps it open."""
    provider = Mock(spec=["aclose"], aclose=AsyncMock())
    e1 = _make_dummy_engine(provider)
    del e1
    gc.collect()
    e2 = _make_dummy_engine(provider)
    await asyncio.sleep(0)
    assert e2.embeddings is provider
    assert provider.aclose.await_count == 0
    await e2.close()
    assert provider.aclose.await_count == 1


@pytest.mark.asyncio
async def test_replacing_provider_closes_previous_unreferenced_provider() -> None:
    """LIN-513 adversarial #2: replacing engine.embeddings closes the previous provider when refcount hits zero."""
    old_provider = Mock(spec=["aclose"], aclose=AsyncMock())
    new_provider = Mock(spec=["aclose"], aclose=AsyncMock())
    engine = MemoryEngine(
        db_url="postgresql://localhost/hindsight_test",
        memory_llm_provider="none",
        embeddings=old_provider,
        skip_llm_verification=True,
    )
    engine.embeddings = new_provider
    engine._ensure_model_providers_registered()
    await asyncio.sleep(0)
    assert old_provider.aclose.await_count == 1
    assert new_provider.aclose.await_count == 0

    await engine.close()
    assert new_provider.aclose.await_count == 1


def test_finalizer_closes_oracle_pool_after_owner_loop_closed() -> None:
    """LIN-513 adversarial #3: GC after asyncio.run() closes owner loop still closes and removes its Oracle pool."""
    pool = Mock(close=AsyncMock())

    async def build_in_ephemeral_loop() -> types.SimpleNamespace:
        emb = OracleInDbEmbeddings(database_url="oracle://u:p@localhost:1521/FREEPDB1", model_name="HS_EMBED_CLOSED")
        with patch.object(oracle_indb, "_import_oracledb") as mock_oracle:
            mock_oracle.return_value.create_pool_async.return_value = pool
            assert emb._client is not None
            await emb._client._get_pool()
        engine = MemoryEngine(
            db_url="postgresql://localhost/hindsight_test",
            memory_llm_provider="none",
            embeddings=emb,
            skip_llm_verification=True,
        )
        return types.SimpleNamespace(loop=asyncio.get_running_loop(), engine=engine)

    state = asyncio.run(build_in_ephemeral_loop())
    owner_loop = state.loop
    assert owner_loop.is_closed()
    del state
    gc.collect()
    assert pool.close.await_count == 1
    assert owner_loop not in oracle_indb._loop_pools


def test_finalizer_works_with_model_call_extension_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """LIN-513 Kilo warning: real load_extension(MODEL_CALL) sets _ext_ctx without pinning MemoryEngine."""
    import sys

    from hindsight_api.extensions.model_call import ModelCall, ModelCallExtension

    class _DummyModelCallExt(ModelCallExtension):
        def record(self, call: ModelCall) -> None:
            pass

    mod_name = "_lin513_dummy_model_call_ext"
    dummy_mod = types.ModuleType(mod_name)
    dummy_mod._DummyModelCallExt = _DummyModelCallExt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod_name, dummy_mod)
    monkeypatch.setenv("HINDSIGHT_API_MODEL_CALL_EXTENSION", f"{mod_name}:_DummyModelCallExt")

    provider = Mock(spec=["aclose"], aclose=AsyncMock())
    engine = MemoryEngine(
        db_url="postgresql://localhost/hindsight_test",
        memory_llm_provider="none",
        embeddings=provider,
        skip_llm_verification=True,
    )
    mc_rec = engine._model_call_recorder
    assert mc_rec is not None and mc_rec in get_span_recorder()._recorders
    assert engine._model_call_extension is not None
    assert engine._model_call_extension.context.get_memory_engine() is engine
    ext_ctx = engine._ext_ctx

    del engine
    gc.collect()
    assert provider.aclose.await_count == 1
    assert mc_rec not in get_span_recorder()._recorders
    with pytest.raises(RuntimeError, match="Memory engine not configured"):
        ext_ctx.get_memory_engine()


@pytest.mark.asyncio
@pytest.mark.parametrize("close_second_explicitly", [False, True])
async def test_reacquired_provider_closes_once_regardless_of_gc_or_explicit_close(
    close_second_explicitly: bool,
) -> None:
    """LIN-513 adversarial: stale GC task from e1 never double-closes after e2 GC or e2.close()."""
    provider = Mock(spec=["aclose"], aclose=AsyncMock())
    e1 = _make_dummy_engine(provider)
    del e1
    gc.collect()
    e2 = _make_dummy_engine(provider)
    if close_second_explicitly:
        await e2.close()
    else:
        del e2
        gc.collect()
    await asyncio.sleep(0)
    assert provider.aclose.await_count == 1


@pytest.mark.asyncio
async def test_finalizer_closes_oracle_pool_created_on_other_running_loop() -> None:
    """LIN-513 adversarial: pool acquired on another thread's active loop is closed when engine is GC'd."""
    import threading

    pool_closed = threading.Event()

    async def close_pool(*, force: bool = False) -> None:
        pool_closed.set()

    pool = Mock(close=AsyncMock(side_effect=close_pool))
    ready = threading.Event()
    other_loop_holder: list[asyncio.AbstractEventLoop] = []

    def run_other_loop() -> None:
        lp = asyncio.new_event_loop()
        other_loop_holder.append(lp)
        ready.set()
        lp.run_forever()
        lp.close()

    thread = threading.Thread(target=run_other_loop, daemon=True)
    thread.start()
    ready.wait(timeout=2.0)
    other_loop = other_loop_holder[0]
    try:
        emb = OracleInDbEmbeddings(
            database_url="oracle://u:p@localhost:1521/FREEPDB1", model_name="HS_EMBED_OTHER_LOOP"
        )
        with patch.object(oracle_indb, "_import_oracledb") as mock_oracle:
            mock_oracle.return_value.create_pool_async.return_value = pool
            assert emb._client is not None
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(emb._client._get_pool(), other_loop))

        engine = MemoryEngine(
            db_url="postgresql://localhost/hindsight_test",
            memory_llm_provider="none",
            embeddings=emb,
            skip_llm_verification=True,
        )
        del engine
        gc.collect()
        await asyncio.wait_for(asyncio.to_thread(pool_closed.wait, 2.0), timeout=3.0)
        await asyncio.sleep(0)
        assert pool.close.await_count == 1
        assert other_loop not in oracle_indb._loop_pools
    finally:
        other_loop.call_soon_threadsafe(other_loop.stop)
        thread.join(timeout=2.0)


@pytest.mark.asyncio
async def test_no_pending_tokens_retained_for_non_closable_or_cancelled_targets() -> None:
    """LIN-513 Kilo+Codex: non-closable providers and cancelled tasks must not leak pending-close tokens."""
    from hindsight_api.engine import _provider_lifecycle as pl

    pl._pending_close_tokens.clear()

    class _NoCloseProvider:
        pass

    for _ in range(10):
        eng = _make_dummy_engine(_NoCloseProvider())
        await eng.close()
        del eng
    gc.collect()
    assert len(pl._pending_close_tokens) == 0

    provider = Mock(spec=["aclose"], aclose=AsyncMock())
    eng2 = _make_dummy_engine(provider)
    del eng2
    gc.collect()
    pending = list(pl._pending_close_tasks)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    await asyncio.sleep(0)
    assert len(pl._pending_close_tokens) == 0


@pytest.mark.asyncio
async def test_cross_loop_pool_close_falls_back_on_timeout_without_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LIN-513 Kilo: _close_pool_on_owner_loop falls back to force-close when remote loop times out."""
    import concurrent.futures

    from hindsight_api.engine import _provider_lifecycle as pl

    monkeypatch.setattr(pl, "_CROSS_LOOP_CLOSE_TIMEOUT", 0.02)
    fake_loop = Mock()
    fake_loop.is_running.return_value = True
    fake_loop.is_closed.return_value = False
    stale_pool = Mock(close=AsyncMock())

    hung_fut: concurrent.futures.Future[Any] = concurrent.futures.Future()

    def fake_submit(coro: Any, _loop: Any) -> concurrent.futures.Future[Any]:
        coro.close()
        return hung_fut

    with patch.object(pl.asyncio, "run_coroutine_threadsafe", side_effect=fake_submit):
        await asyncio.wait_for(pl._close_pool_on_owner_loop(fake_loop, stale_pool, force=False), timeout=1.0)
    assert hung_fut.cancelled()
    stale_pool.close.assert_awaited_once_with(force=True)


@pytest.mark.asyncio
async def test_cross_loop_pool_close_does_not_double_close_when_blocked_owner_unblocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LIN-513 Codex: unblocking owner loop after timeout must not issue a duplicate pool.close()."""
    import threading

    from hindsight_api.engine import _provider_lifecycle as pl

    monkeypatch.setattr(pl, "_CROSS_LOOP_CLOSE_TIMEOUT", 0.05)

    owner_loop = asyncio.new_event_loop()
    owner_started = threading.Event()
    release_owner = threading.Event()
    calls: list[bool] = []
    stale_pool = Mock()

    async def _record_close(*, force: bool = False) -> None:
        calls.append(force)

    stale_pool.close = AsyncMock(side_effect=_record_close)

    def _run_owner() -> None:
        asyncio.set_event_loop(owner_loop)
        owner_loop.run_forever()

    thread = threading.Thread(target=_run_owner, daemon=True)
    thread.start()
    try:
        owner_loop.call_soon_threadsafe(lambda: (owner_started.set(), release_owner.wait(timeout=3.0)))
        assert owner_started.wait(timeout=2.0)

        await asyncio.wait_for(pl._close_pool_on_owner_loop(owner_loop, stale_pool, force=False), timeout=2.0)
        assert calls == [True]

        release_owner.set()
        # Drain owner loop so the previously scheduled callback executes before assertions.
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(asyncio.sleep(0), owner_loop))
        assert calls == [True]
    finally:
        release_owner.set()
        owner_loop.call_soon_threadsafe(owner_loop.stop)
        thread.join(timeout=2.0)
        owner_loop.close()


@pytest.mark.asyncio
async def test_cancelled_explicit_close_resumes_remaining_providers_and_clears_tokens() -> None:
    """LIN-513 Codex: cancelling close() mid-way lets retry or GC close remaining providers cleanly."""
    from hindsight_api.engine import _provider_lifecycle as pl

    pl._pending_close_tokens.clear()

    entered_first = asyncio.Event()
    release_first = asyncio.Event()

    async def _slow_first() -> None:
        entered_first.set()
        await release_first.wait()

    p1 = Mock(spec=["aclose"], aclose=AsyncMock(side_effect=_slow_first))
    p2 = Mock(spec=["aclose"], aclose=AsyncMock())
    eng = _make_dummy_engine(p1, cross_encoder=p2)
    task = asyncio.create_task(eng.close())
    await asyncio.wait_for(entered_first.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert p1.aclose.await_count == 1
    assert p2.aclose.await_count == 0

    await eng.close()
    assert p1.aclose.await_count == 1
    assert p2.aclose.await_count == 1
    assert len(pl._pending_close_tokens) == 0

    # Variant B: GC after cancelled close() (without retry) also closes p4 and clears tokens.
    p3_entered = asyncio.Event()

    async def _slow_second() -> None:
        p3_entered.set()
        await release_first.wait()

    p3 = Mock(spec=["aclose"], aclose=AsyncMock(side_effect=_slow_second))
    p4 = Mock(spec=["aclose"], aclose=AsyncMock())

    async def _cancel_close_and_drop() -> None:
        eng2 = _make_dummy_engine(p3, cross_encoder=p4)
        task2 = asyncio.create_task(eng2.close())
        await asyncio.wait_for(p3_entered.wait(), timeout=2.0)
        task2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task2

    await _cancel_close_and_drop()
    # Flush event loop ready callbacks referencing the cancelled task frame before GC.
    await asyncio.sleep(0)
    gc.collect()
    await asyncio.sleep(0)
    assert p3.aclose.await_count == 1
    assert p4.aclose.await_count == 1
    assert len(pl._pending_close_tokens) == 0
