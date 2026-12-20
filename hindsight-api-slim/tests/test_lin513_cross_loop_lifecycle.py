"""Cross-loop, cancellation, and token-cleanup regression tests for LIN-513 provider lifecycle."""

from __future__ import annotations

import asyncio
import gc
import threading
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from hindsight_api.engine import _provider_lifecycle as pl
from hindsight_api.engine import oracle_indb
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.oracle_indb import OracleInDbEmbeddings


def _make_engine(embeddings: Any, *, cross_encoder: Any = None) -> MemoryEngine:
    return MemoryEngine(
        db_url="postgresql://localhost/hindsight_test",
        memory_llm_provider="none",
        embeddings=embeddings,
        cross_encoder=cross_encoder,
        skip_llm_verification=True,
    )


def _run_loop_until_stopped(loop: asyncio.AbstractEventLoop, ready: threading.Event | None = None) -> None:
    asyncio.set_event_loop(loop)
    if ready is not None:
        ready.set()
    try:
        loop.run_forever()
    finally:
        pending = asyncio.all_tasks(loop)
        if pending:
            for task in pending:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()


def _start_loop_thread(loop: asyncio.AbstractEventLoop, ready: threading.Event | None = None) -> threading.Thread:
    thread = threading.Thread(target=_run_loop_until_stopped, args=(loop, ready), daemon=True)
    thread.start()
    return thread


def _shutdown_stopped_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    if loop.is_running():
        loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2.0)


@pytest.mark.asyncio
async def test_finalizer_closes_oracle_pool_created_on_other_running_loop() -> None:
    """LIN-513 adversarial: pool acquired on another thread's active loop is closed when engine is GC'd."""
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

        engine = _make_engine(emb)
        del engine
        gc.collect()
        await asyncio.wait_for(asyncio.to_thread(pool_closed.wait, 2.0), timeout=3.0)
        await asyncio.sleep(0)
        assert pool.close.await_count == 1
        assert other_loop not in oracle_indb._loop_pools
    finally:
        _shutdown_stopped_loop(other_loop, thread)


@pytest.mark.asyncio
async def test_no_pending_tokens_retained_for_non_closable_or_cancelled_targets() -> None:
    """LIN-513 Kilo+Codex: non-closable providers and cancelled tasks must not leak pending-close tokens."""
    pl._pending_close_tokens.clear()

    class _NoCloseProvider:
        pass

    for _ in range(10):
        eng = _make_engine(_NoCloseProvider())
        await eng.close()
        del eng
    gc.collect()
    assert len(pl._pending_close_tokens) == 0

    provider = Mock(spec=["aclose"], aclose=AsyncMock())
    eng2 = _make_engine(provider)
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
    monkeypatch.setattr(pl, "_CROSS_LOOP_CLOSE_TIMEOUT", 0.05)

    owner_loop = asyncio.new_event_loop()
    owner_started = threading.Event()
    release_owner = threading.Event()
    calls: list[bool] = []

    async def _record_close(*, force: bool = False) -> None:
        calls.append(force)

    stale_pool = Mock(close=AsyncMock(side_effect=_record_close))
    thread = _start_loop_thread(owner_loop)
    try:
        owner_loop.call_soon_threadsafe(lambda: (owner_started.set(), release_owner.wait(timeout=3.0)))
        assert owner_started.wait(timeout=2.0)

        await asyncio.wait_for(pl._close_pool_on_owner_loop(owner_loop, stale_pool, force=False), timeout=2.0)
        assert calls == [True]

        release_owner.set()
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(asyncio.sleep(0), owner_loop))
        assert calls == [True]
    finally:
        release_owner.set()
        _shutdown_stopped_loop(owner_loop, thread)


@pytest.mark.asyncio
async def test_cancelled_explicit_close_resumes_remaining_providers_and_clears_tokens() -> None:
    """LIN-513 Codex: cancelling close() mid-way lets retry or GC complete all providers cleanly."""
    pl._pending_close_tokens.clear()

    entered_first = asyncio.Event()
    release_first = asyncio.Event()

    async def _slow_first() -> None:
        entered_first.set()
        await release_first.wait()

    p1 = Mock(spec=["aclose"], aclose=AsyncMock(side_effect=_slow_first))
    p2 = Mock(spec=["aclose"], aclose=AsyncMock())
    eng = _make_engine(p1, cross_encoder=p2)
    task = asyncio.create_task(eng.close())
    await asyncio.wait_for(entered_first.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert p1.aclose.await_count == 1
    assert p2.aclose.await_count == 0

    release_first.set()
    await eng.close()
    assert p1.aclose.await_count == 2
    assert p2.aclose.await_count == 1
    assert len(pl._pending_close_tokens) == 0

    p3_entered = asyncio.Event()
    p3_release = asyncio.Event()

    async def _slow_second() -> None:
        p3_entered.set()
        await p3_release.wait()

    p3 = Mock(spec=["aclose"], aclose=AsyncMock(side_effect=_slow_second))
    p4 = Mock(spec=["aclose"], aclose=AsyncMock())

    async def _cancel_close_and_drop() -> None:
        eng2 = _make_engine(p3, cross_encoder=p4)
        task2 = asyncio.create_task(eng2.close())
        await asyncio.wait_for(p3_entered.wait(), timeout=2.0)
        task2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task2

    await _cancel_close_and_drop()
    p3_release.set()
    await asyncio.sleep(0)
    gc.collect()
    await asyncio.sleep(0)
    assert p3.aclose.await_count == 2
    assert p4.aclose.await_count == 1
    assert len(pl._pending_close_tokens) == 0


@pytest.mark.asyncio
async def test_cancelled_oracle_pool_close_recovers_on_retry_and_reacquire_waits_for_inflight_close() -> None:
    """LIN-513 Codex+Kilo: cancelled Oracle pool close retries cleanly; reacquire waits for in-flight close."""
    pl._pending_close_tokens.clear()
    loop = asyncio.get_running_loop()
    emb = OracleInDbEmbeddings(database_url="oracle://u:p@localhost:1521/FREEPDB1", model_name="HS_EMBED_RETRY")

    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    first_completed = False

    async def _close_pool1(*, force: bool = False) -> None:
        nonlocal first_completed
        first_entered.set()
        await release_first.wait()
        first_completed = True

    pool1 = Mock(close=AsyncMock(side_effect=_close_pool1))
    pool2 = Mock(close=AsyncMock())

    with patch.object(oracle_indb, "_import_oracledb") as mock_odb:
        mock_odb.return_value.create_pool_async.return_value = pool1
        assert emb._client is not None
        await emb._client._get_pool()

    eng1 = _make_engine(emb)
    t1 = asyncio.create_task(eng1.close())
    await asyncio.wait_for(first_entered.wait(), timeout=2.0)
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1
    assert not first_completed
    assert pool1.close.await_count == 1
    assert len(emb._client._pending_close_pools) == 1

    release_first.set()
    await eng1.close()
    assert first_completed
    assert pool1.close.await_count == 2
    assert len(emb._client._pending_close_pools) == 0
    assert len(pl._pending_close_tokens) == 0

    first_entered.clear()
    release_first.clear()
    with patch.object(oracle_indb, "_import_oracledb") as mock_odb:
        mock_odb.return_value.create_pool_async.return_value = pool1
        await emb._client._get_pool()

    pool1.close.reset_mock()
    eng2 = _make_engine(emb)
    close_task1 = asyncio.create_task(eng2.close())
    await asyncio.wait_for(first_entered.wait(), timeout=2.0)

    with patch.object(oracle_indb, "_import_oracledb") as mock_odb:
        mock_odb.return_value.create_pool_async.return_value = pool2
        await emb._client._get_pool()

    eng3 = _make_engine(emb)
    close_task2 = asyncio.create_task(eng3.close())
    await asyncio.sleep(0)
    assert pool2.close.await_count == 0

    release_first.set()
    await asyncio.gather(close_task1, close_task2)
    assert pool1.close.await_count == 1
    assert pool2.close.await_count == 1
    assert emb._client._pool_cache_key not in oracle_indb._loop_pools.get(loop, {})
    assert len(pl._pending_close_tokens) == 0


@pytest.mark.asyncio
async def test_slow_active_owner_pool_close_not_cancelled_and_stopped_owner_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LIN-513 Codex+Kilo: active slow close on live owner finishes uncancelled; stopped owner force-closes."""
    monkeypatch.setattr(pl, "_CROSS_LOOP_CLOSE_TIMEOUT", 0.05)

    owner_loop = asyncio.new_event_loop()
    pool_calls: list[bool] = []
    pool_cancelled = False
    pool_done = threading.Event()

    async def _slow_close(*, force: bool = False) -> None:
        nonlocal pool_cancelled
        pool_calls.append(force)
        try:
            await asyncio.sleep(0.15)
        except asyncio.CancelledError:
            pool_cancelled = True
            raise
        finally:
            pool_done.set()

    slow_pool = Mock(close=AsyncMock(side_effect=_slow_close))
    thread = _start_loop_thread(owner_loop)
    try:
        await asyncio.wait_for(pl._close_pool_on_owner_loop(owner_loop, slow_pool, force=False), timeout=1.0)
        assert await asyncio.to_thread(pool_done.wait, 2.0)
        assert not pool_cancelled
        assert pool_calls == [False]
    finally:
        _shutdown_stopped_loop(owner_loop, thread)

    stopped_loop = asyncio.new_event_loop()
    entered_mid = threading.Event()
    stopped_calls: list[bool] = []

    async def _close_then_stop(*, force: bool = False) -> None:
        stopped_calls.append(force)
        if not force:
            entered_mid.set()
            stopped_loop.call_soon(stopped_loop.stop)
            await asyncio.sleep(10.0)

    mid_pool = Mock(close=AsyncMock(side_effect=_close_then_stop))
    t2 = _start_loop_thread(stopped_loop)
    try:
        await asyncio.wait_for(pl._close_pool_on_owner_loop(stopped_loop, mid_pool, force=False), timeout=2.0)
        assert entered_mid.is_set()
        assert stopped_calls == [False, True]
    finally:
        _shutdown_stopped_loop(stopped_loop, t2)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_on_owner", [False, True])
async def test_cancel_and_retry_deduplicates_pool_close(
    monkeypatch: pytest.MonkeyPatch,
    retry_on_owner: bool,
) -> None:
    """LIN-513 Codex: retrying a cancelled cross-loop close (remotely or on owner_loop) closes once."""
    monkeypatch.setattr(pl, "_CROSS_LOOP_CLOSE_TIMEOUT", 1.0)
    pl._pending_close_tokens.clear()

    owner_loop = asyncio.new_event_loop()
    entered = threading.Event()
    calls: list[bool] = []
    completed: list[bool] = []
    thread = _start_loop_thread(owner_loop)
    try:
        release = await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0, asyncio.Event()), owner_loop)
        )

        async def _slow_close(*, force: bool = False) -> None:
            calls.append(force)
            entered.set()
            await release.wait()
            completed.append(force)

        pool = Mock(close=AsyncMock(side_effect=_slow_close))
        emb = OracleInDbEmbeddings(database_url="oracle://u:p@localhost:1521/FREEPDB1", model_name="HS_RETRY_XLOOP")
        with patch.object(oracle_indb, "_import_oracledb") as mock_odb:
            mock_odb.return_value.create_pool_async.return_value = pool
            assert emb._client is not None
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(emb._client._get_pool(), owner_loop))

        eng = _make_engine(emb)
        t1 = asyncio.create_task(eng.close())
        assert await asyncio.to_thread(entered.wait, 2.0)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

        if retry_on_owner:

            async def _retry_here() -> None:
                task = asyncio.create_task(eng.close())
                await asyncio.sleep(0.02)
                release.set()
                await task
                await eng.close()

            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_retry_here(), owner_loop))
        else:
            retry_task = asyncio.create_task(eng.close())
            await asyncio.sleep(0.02)
            owner_loop.call_soon_threadsafe(release.set)
            await asyncio.wait_for(retry_task, timeout=2.0)

        assert calls == [False]
        assert completed == [False]
        assert len(pl._pending_close_tokens) == 0
    finally:
        _shutdown_stopped_loop(owner_loop, thread)


def _start_plain_loop_thread(loop: asyncio.AbstractEventLoop) -> threading.Thread:
    ready = threading.Event()

    def _run() -> None:
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert ready.wait(timeout=2.0)
    return thread


def _drain_plain_loop_sync(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    if loop.is_running():
        loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2.0)
    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
    for task in pending:
        task.cancel()
    if pending:

        async def _drain() -> None:
            await asyncio.gather(*pending, return_exceptions=True)

        loop.run_until_complete(_drain())
    loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_before_timeout", [False, True])
async def test_plain_stop_arms_watchdog_and_force_closes(
    monkeypatch: pytest.MonkeyPatch,
    cancel_before_timeout: bool,
) -> None:
    """LIN-513 Codex+Kilo: timeout return or pre-timeout cancel arms watchdog for plain loop.stop()."""
    monkeypatch.setattr(pl, "_CROSS_LOOP_CLOSE_TIMEOUT", 5.0 if cancel_before_timeout else 0.05)
    pl._pending_close_tokens.clear()

    owner_loop = asyncio.new_event_loop()
    calls: list[bool] = []
    completed: list[bool] = []
    entered = threading.Event()
    force_done = threading.Event()

    async def _slow_or_force_close(*, force: bool = False) -> None:
        calls.append(force)
        if not force:
            entered.set()
            await asyncio.sleep(10.0)
        completed.append(force)
        force_done.set()

    pool = Mock(close=AsyncMock(side_effect=_slow_or_force_close))
    thread = _start_plain_loop_thread(owner_loop)
    try:
        emb = OracleInDbEmbeddings(database_url="oracle://u:p@localhost:1521/FREEPDB1", model_name="HS_STOP_WD")
        with patch.object(oracle_indb, "_import_oracledb") as mock_odb:
            mock_odb.return_value.create_pool_async.return_value = pool
            assert emb._client is not None
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(emb._client._get_pool(), owner_loop))

        eng = _make_engine(emb)
        if cancel_before_timeout:
            t1 = asyncio.create_task(eng.close())
            assert await asyncio.to_thread(entered.wait, 2.0)
            t1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t1
        else:
            await asyncio.wait_for(eng.close(), timeout=2.0)

        assert entered.is_set()
        assert calls == [False]
        assert completed == []

        owner_loop.call_soon_threadsafe(owner_loop.stop)
        thread.join(timeout=2.0)
        assert await asyncio.to_thread(force_done.wait, 2.0)
        if cancel_before_timeout:
            await eng.close()
        assert calls == [False, True]
        assert completed == [True]
        assert len(pl._pending_close_tokens) == 0
    finally:
        await asyncio.to_thread(_drain_plain_loop_sync, owner_loop, thread)


@pytest.mark.asyncio
async def test_concurrent_close_calls_recover_after_first_cancelled() -> None:
    """LIN-513 Codex: second concurrent eng.close() waits and finishes close after first cancels."""
    pl._pending_close_tokens.clear()
    emb = OracleInDbEmbeddings(database_url="oracle://u:p@localhost:1521/FREEPDB1", model_name="HS_CONCURRENT_CLOSE")
    entered = asyncio.Event()
    release = asyncio.Event()
    completed: list[bool] = []

    async def _close_pool(*, force: bool = False) -> None:
        entered.set()
        await release.wait()
        completed.append(force)

    pool = Mock(close=AsyncMock(side_effect=_close_pool))
    with patch.object(oracle_indb, "_import_oracledb") as mock_odb:
        mock_odb.return_value.create_pool_async.return_value = pool
        assert emb._client is not None
        await emb._client._get_pool()

    eng = _make_engine(emb)
    t1 = asyncio.create_task(eng.close())
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    t2 = asyncio.create_task(eng.close())
    await asyncio.sleep(0)

    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1

    release.set()
    await asyncio.wait_for(t2, timeout=2.0)
    assert completed == [False]
    assert len(emb._client._pending_close_pools) == 0
    assert len(pl._pending_close_tokens) == 0


@pytest.mark.asyncio
async def test_retry_during_blocked_fallback_deduplicates_force_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LIN-513 Codex: retrying while an in-flight fallback force-close is running deduplicates it."""
    monkeypatch.setattr(pl, "_CROSS_LOOP_CLOSE_TIMEOUT", 1.0)
    pl._pending_close_tokens.clear()

    owner_b = asyncio.new_event_loop()
    entered_b = threading.Event()
    fb_entered = threading.Event()
    fb_release = threading.Event()
    calls_b: list[bool] = []
    completed_b: list[bool] = []

    async def _close_or_fallback_b(*, force: bool = False) -> None:
        calls_b.append(force)
        if not force:
            entered_b.set()
            await asyncio.sleep(10.0)
        else:
            fb_entered.set()
            await asyncio.to_thread(fb_release.wait, 2.0)
        completed_b.append(force)

    pool_b = Mock(close=AsyncMock(side_effect=_close_or_fallback_b))
    thread_b = _start_loop_thread(owner_b)
    try:
        emb_b = OracleInDbEmbeddings(database_url="oracle://u:p@localhost:1521/FREEPDB1", model_name="HS_RETRY_FB")
        with patch.object(oracle_indb, "_import_oracledb") as mock_odb:
            mock_odb.return_value.create_pool_async.return_value = pool_b
            assert emb_b._client is not None
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(emb_b._client._get_pool(), owner_b))

        eng_b = _make_engine(emb_b)
        t_cancel_b = asyncio.create_task(eng_b.close())
        assert await asyncio.to_thread(entered_b.wait, 2.0)
        t_cancel_b.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_cancel_b

        _shutdown_stopped_loop(owner_b, thread_b)
        assert await asyncio.to_thread(fb_entered.wait, 2.0)

        retry_task_b = asyncio.create_task(eng_b.close())
        await asyncio.sleep(0.02)
        fb_release.set()
        await asyncio.wait_for(retry_task_b, timeout=2.0)
        assert calls_b == [False, True]
        assert completed_b == [True]
        assert len(pl._pending_close_tokens) == 0
    finally:
        fb_release.set()
        _shutdown_stopped_loop(owner_b, thread_b)


@pytest.mark.asyncio
@pytest.mark.parametrize("same_loop", [False, True])
async def test_owner_loop_close_failure_escalates_and_retains_pending_on_total_failure(
    caplog: pytest.LogCaptureFixture,
    same_loop: bool,
) -> None:
    """LIN-513 Kilo: owner/same-loop close failure logs, escalates to force-close, and retains pending on failure."""
    pl._pending_close_tokens.clear()
    other_loop = asyncio.new_event_loop()
    thread = _start_loop_thread(other_loop)
    calls: list[bool] = []
    fail_force = True

    async def _failing_close(*, force: bool = False) -> None:
        calls.append(force)
        if not force or fail_force:
            raise RuntimeError(f"boom force={force}")

    pool = Mock(close=AsyncMock(side_effect=_failing_close))
    healthy_pool = Mock(close=AsyncMock())
    try:
        emb = OracleInDbEmbeddings(database_url="oracle://u:p@localhost:1521/FREEPDB1", model_name="HS_FAIL_ESCALATE")
        with patch.object(oracle_indb, "_import_oracledb") as mock_odb:
            mock_odb.return_value.create_pool_async.return_value = pool
            assert emb._client is not None
            if same_loop:
                await emb._client._get_pool()
                mock_odb.return_value.create_pool_async.return_value = healthy_pool
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(emb._client._get_pool(), other_loop))
            else:
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(emb._client._get_pool(), other_loop))

        eng = _make_engine(emb)
        with caplog.at_level("WARNING"):
            await eng.close()
        assert calls == [False, True]
        assert len(emb._client._pending_close_pools) == 1
        assert "boom force=False" in caplog.text
        if same_loop:
            healthy_pool.close.assert_awaited_once_with(force=False)

        fail_force = False
        await emb._client.aclose()
        assert calls == [False, True, False, True]
        assert len(emb._client._pending_close_pools) == 0
    finally:
        _shutdown_stopped_loop(other_loop, thread)


@pytest.mark.asyncio
async def test_concurrent_timeout_fallbacks_on_blocked_owner_deduplicate_force_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LIN-513 Codex: two concurrent closes on a blocked owner loop run fallback force=True once."""
    monkeypatch.setattr(pl, "_CROSS_LOOP_CLOSE_TIMEOUT", 0.05)

    owner_loop = asyncio.new_event_loop()
    owner_blocked = threading.Event()
    release_owner = threading.Event()
    fb_entered = asyncio.Event()
    fb_release = asyncio.Event()
    calls: list[bool] = []

    async def _close_pool(*, force: bool = False) -> None:
        calls.append(force)
        if force:
            fb_entered.set()
            await fb_release.wait()

    pool = Mock(close=AsyncMock(side_effect=_close_pool))
    client = Mock(_pool_close_handles={})
    thread = _start_loop_thread(owner_loop)
    try:
        owner_loop.call_soon_threadsafe(lambda: (owner_blocked.set(), release_owner.wait(timeout=3.0)))
        assert await asyncio.to_thread(owner_blocked.wait, 2.0)

        t1 = asyncio.create_task(pl._close_pool_on_owner_loop(owner_loop, pool, force=False, client=client))
        t2 = asyncio.create_task(pl._close_pool_on_owner_loop(owner_loop, pool, force=False, client=client))
        await asyncio.wait_for(fb_entered.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        assert calls == [True]

        fb_release.set()
        results = await asyncio.gather(t1, t2)
        assert results == [True, True]
        assert calls == [True]
    finally:
        release_owner.set()
        fb_release.set()
        _shutdown_stopped_loop(owner_loop, thread)
