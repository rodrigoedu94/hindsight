"""Unit tests for Wave-3 Oracle 26ai ONNX in-DB provider optimizations.

All tests run without requiring a live Oracle database or ``oracledb`` installed.
"""

from __future__ import annotations

import array
import asyncio
import sys
import threading
import types
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from hindsight_api._oracle_config import OracleRerankerConfig
from hindsight_api.config import HindsightConfig
from hindsight_api.engine import oracle_indb
from hindsight_api.engine._oracle_indb_perf import (
    QueryEmbeddingCache,
    dedupe_pairs,
    extract_query_focused_window,
    partition_balanced_batches,
)
from hindsight_api.engine.oracle_indb import (
    ORACLE_RERANK_MAX_BYTES,
    OracleInDbClient,
    OracleInDbCrossEncoder,
    OracleInDbEmbeddings,
    OraclePoolSpec,
    close_pools_for_loop,
    create_oracle_embeddings,
    truncate_utf8_bytes,
)


def _bounded_mock_pool(max_size: int) -> types.SimpleNamespace:
    """Create a semaphore-backed async pool that deadlocks if > *max_size* connections are held."""
    sem = asyncio.Semaphore(max_size)
    conns: list[Mock] = []
    for idx in range(max_size):
        cur = Mock(execute=AsyncMock(), fetchone=AsyncMock(return_value=(0.5,)), close=Mock())
        conn = Mock(spec=["call_timeout", "close", "cursor", "id"], call_timeout=0, close=AsyncMock(), id=idx)
        conn.cursor = Mock(return_value=cur)
        conns.append(conn)
    free = list(conns)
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


def _prewarm_conns(
    *, first_execute_side_effect: Any = None, second_execute_side_effect: Any = None
) -> tuple[Mock, Mock, Any]:
    c1, c2 = (
        Mock(
            spec=["call_timeout", "close", "cursor"],
            call_timeout=t,
            close=AsyncMock(),
            cursor=Mock(
                return_value=Mock(
                    execute=AsyncMock(side_effect=eff), fetchone=AsyncMock(return_value=(1.0,)), close=Mock()
                )
            ),
        )
        for t, eff in ((11, first_execute_side_effect), (22, second_execute_side_effect))
    )
    return c1, c2, iter([c1, c2])


async def _setup_oracle_providers(
    loop: asyncio.AbstractEventLoop,
    models: list[tuple[str, str]],
) -> tuple[list[types.SimpleNamespace], list[tuple[OracleInDbEmbeddings, OracleInDbCrossEncoder]], Any]:
    from hindsight_api.engine.memory_engine import MemoryEngine

    await close_pools_for_loop(loop)
    created: list[types.SimpleNamespace] = []

    def fake_create_pool_async(**kwargs: Any) -> types.SimpleNamespace:
        p = _bounded_mock_pool(max_size=int(kwargs["max"]))
        created.append(p)
        return p

    fake_oracledb = Mock(create_pool_async=fake_create_pool_async)
    dsn = "oracle://u:p@localhost:1521/FREEPDB1"
    pairs = [
        (OracleInDbEmbeddings(database_url=dsn, model_name=e), OracleInDbCrossEncoder(database_url=dsn, model_name=r))
        for e, r in models
    ]
    with patch("hindsight_api.engine.oracle_indb._import_oracledb", return_value=fake_oracledb):
        for emb, ce in pairs:
            assert emb._client is not None and ce._client is not None
            await emb._client._get_pool()
            await ce._client._get_pool()

    def make_engine(emb: OracleInDbEmbeddings, ce: OracleInDbCrossEncoder) -> Any:
        return MemoryEngine(
            db_url="postgresql://localhost/hindsight_test",
            memory_llm_provider="none",
            embeddings=emb,
            cross_encoder=ce,
            skip_llm_verification=True,
        )

    return created, pairs, make_engine


def test_per_model_pool_isolation_and_always_free_defaults() -> None:
    """Embed and rerank providers acquire separate pools with Always Free-safe defaults."""
    created_pools: list[tuple[dict[str, object], object]] = []

    def fake_create_pool_async(**kwargs: object) -> object:
        pool = types.SimpleNamespace(max=kwargs["max"], close=AsyncMock())
        created_pools.append((dict(kwargs), pool))
        return pool

    fake_oracledb = Mock(create_pool_async=fake_create_pool_async)
    dsn = "oracle://u:p@localhost:1521/FREEPDB1"

    emb = OracleInDbEmbeddings(database_url=dsn, model_name="HS_EMBED_1")
    ce = OracleInDbCrossEncoder(database_url=dsn, model_name="HS_RERANK_1", max_concurrent=4)
    ce_other = OracleInDbCrossEncoder(database_url=dsn, model_name="HS_RERANK_QINT8", max_concurrent=4)

    async def _run() -> tuple[object, object, object, object]:
        loop = asyncio.get_running_loop()
        oracle_indb._loop_pools.pop(loop, None)
        with patch("hindsight_api.engine.oracle_indb._import_oracledb", return_value=fake_oracledb):
            assert emb._client is not None and ce._client is not None and ce_other._client is not None
            p_emb_1 = await emb._client._get_pool()
            p_emb_2 = await emb._client._get_pool()
            p_rerank = await ce._client._get_pool()
            p_rerank_other = await ce_other._client._get_pool()
            await close_pools_for_loop(loop)
            return p_emb_1, p_emb_2, p_rerank, p_rerank_other

    p_emb_1, p_emb_2, p_rerank, p_rerank_other = asyncio.run(_run())
    assert p_emb_1 is p_emb_2
    assert p_emb_1 is not p_rerank
    assert p_rerank is not p_rerank_other
    assert len(created_pools) == 3
    assert (created_pools[0][0]["min"], created_pools[0][0]["max"]) == (1, 2)
    assert (created_pools[1][0]["min"], created_pools[1][0]["max"]) == (2, 4)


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

        # Large client can hold 2 concurrent sessions (while small holds its 1) without blocking.
        async with small_client.acquire(), large_client.acquire(), large_client.acquire():
            warmed = await asyncio.wait_for(
                large_client.prewarm_sessions(2, "SELECT 1 FROM DUAL", {}, timeout=0.5),
                timeout=1.0,
            )
        assert warmed == 2
    await close_pools_for_loop(loop)


@pytest.mark.asyncio
async def test_prewarm_sessions_zero_disables_prewarming_while_default_auto_warms() -> None:
    """LIN-513 #2: explicit prewarm_sessions=0 must warm 0 extra sessions; default/auto warms up to 2."""
    dsn = "oracle://u:p@localhost:1521/FREEPDB1"
    ce_disabled = OracleInDbCrossEncoder(database_url=dsn, model_name="HS_RERANK_1", max_concurrent=4, prewarm_sessions=0)
    assert ce_disabled._target_prewarm_sessions() == 0
    assert ce_disabled._client is not None
    assert ce_disabled._client.min_sessions == 1

    with (
        patch.object(ce_disabled._client, "verify_mining_model", AsyncMock()),
        patch.object(ce_disabled._client, "fetch_single", AsyncMock(return_value=0.5)),
        patch.object(ce_disabled._client, "prewarm_sessions", AsyncMock()) as prewarm_mock,
    ):
        await ce_disabled.initialize()
        prewarm_mock.assert_not_awaited()

    ce_default = OracleInDbCrossEncoder(database_url=dsn, model_name="HS_RERANK_1", max_concurrent=4)
    assert ce_default._target_prewarm_sessions() == 2
    ce_negative = OracleInDbCrossEncoder(
        database_url=dsn, model_name="HS_RERANK_1", max_concurrent=4, prewarm_sessions=-1
    )
    assert ce_negative._target_prewarm_sessions() == 2


@pytest.mark.asyncio
async def test_prewarm_concurrent_calls_and_pool_max_cap_never_deadlock() -> None:
    """Finding #1: concurrent prewarms serialize per pool and cap to pool.max."""
    pool = _bounded_mock_pool(max_size=2)
    client_a = OracleInDbClient(
        "oracle://u:p@localhost:1521/FREEPDB1",
        max_concurrent=4,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_1", min_sessions=2),
    )
    client_b = OracleInDbClient(
        "oracle://u:p@localhost:1521/FREEPDB1",
        max_concurrent=4,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_1", min_sessions=2),
    )

    with (
        patch.object(client_a, "_get_pool", AsyncMock(return_value=pool)),
        patch.object(client_b, "_get_pool", AsyncMock(return_value=pool)),
    ):
        warmed_a, warmed_b = await asyncio.wait_for(
            asyncio.gather(
                client_a.prewarm_sessions(4, "SELECT 1 FROM DUAL", {}, timeout=1.0),
                client_b.prewarm_sessions(4, "SELECT 1 FROM DUAL", {}, timeout=1.0),
            ),
            timeout=2.0,
        )

    assert warmed_a == 2
    assert warmed_b == 2
    assert len(pool._free) == 2


@pytest.mark.asyncio
async def test_prewarm_acquire_timeout_releases_already_acquired_connections() -> None:
    """Finding #1: acquire timeout in prewarm aborts cleanly and releases partial acquires."""
    c1 = Mock(spec=["call_timeout", "close", "cursor"], call_timeout=7, close=AsyncMock())
    acquire_calls = 0

    async def acquire() -> Mock:
        nonlocal acquire_calls
        acquire_calls += 1
        if acquire_calls == 1:
            return c1
        await asyncio.sleep(10)
        return c1

    pool = Mock(max=4, acquire=AsyncMock(side_effect=acquire), release=AsyncMock(), drop=AsyncMock())
    client = OracleInDbClient(
        "oracle://u:p@localhost:1521/FREEPDB1",
        max_concurrent=2,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_TIMEOUT", min_sessions=2),
    )

    with patch.object(client, "_get_pool", AsyncMock(return_value=pool)):
        with pytest.raises(TimeoutError):
            await client.prewarm_sessions(2, "SELECT 1 FROM DUAL", {}, timeout=0.05)

    pool.release.assert_awaited_once_with(c1)
    assert c1.call_timeout == 7


@pytest.mark.asyncio
async def test_prewarm_waits_for_slow_probe_before_releasing_connection() -> None:
    """Finding #2: an error in one probe must not release a sibling connection still mid-query."""
    slow_finished = False
    released_while_busy = False

    async def slow_execute(*_args: object) -> None:
        nonlocal slow_finished
        await asyncio.sleep(0.05)
        slow_finished = True

    c_bad, c_slow, it = _prewarm_conns(
        first_execute_side_effect=RuntimeError("ORA-40216"),
        second_execute_side_effect=slow_execute,
    )

    async def checked_release(conn: Mock) -> None:
        nonlocal released_while_busy
        if conn is c_slow and not slow_finished:
            released_while_busy = True

    pool = Mock(
        max=2,
        acquire=AsyncMock(side_effect=lambda: next(it)),
        release=AsyncMock(side_effect=checked_release),
        drop=AsyncMock(),
    )
    client = OracleInDbClient(
        "oracle://u:p@localhost:1521/FREEPDB1",
        max_concurrent=2,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_ERR", min_sessions=2),
    )

    with patch.object(client, "_get_pool", AsyncMock(return_value=pool)):
        with pytest.raises(RuntimeError, match="ORA-40216"):
            await client.prewarm_sessions(2, "SELECT 1 FROM DUAL", {}, timeout=2.0)

    assert slow_finished is True and released_while_busy is False
    assert pool.release.await_count == 2 and (c_bad.call_timeout, c_slow.call_timeout) == (11, 22)


@pytest.mark.asyncio
async def test_prewarm_release_failure_drops_failed_conn_releases_rest_and_raises() -> None:
    """First pool.release failure must drop the bad conn, release remaining conns, and propagate error."""
    c1, c2, it = _prewarm_conns()
    released_conns: list[Mock] = []

    async def flaky_release(conn: Mock) -> None:
        released_conns.append(conn)
        if conn is c1:
            raise RuntimeError("transient release error")

    pool = Mock(
        max=2,
        acquire=AsyncMock(side_effect=lambda: next(it)),
        release=AsyncMock(side_effect=flaky_release),
        drop=AsyncMock(),
    )
    client = OracleInDbClient(
        "oracle://u:p@localhost:1521/FREEPDB1",
        max_concurrent=2,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_REL_FAIL", min_sessions=2),
    )
    with patch.object(client, "_get_pool", AsyncMock(return_value=pool)):
        with pytest.raises(RuntimeError, match="transient release error"):
            await client.prewarm_sessions(2, "SELECT 1 FROM DUAL", {}, timeout=2.0)

    pool.drop.assert_awaited_once_with(c1)
    assert pool.release.await_count == 2 and released_conns == [c1, c2]
    assert (c1.call_timeout, c2.call_timeout) == (11, 22)


@pytest.mark.asyncio
async def test_prewarm_cancel_during_first_release_processes_all_conns_and_propagates_cancel() -> None:
    """task.cancel() during 1st release must drop c1, release c2 (2/2 processed), and propagate CancelledError."""
    c1, c2, it = _prewarm_conns()
    first_release_started = asyncio.Event()
    processed: list[tuple[str, Mock]] = []

    async def blocking_release(conn: Mock) -> None:
        processed.append(("release", conn))
        if conn is c1:
            first_release_started.set()
            await asyncio.sleep(10)

    async def track_drop(conn: Mock) -> None:
        processed.append(("drop", conn))

    pool = Mock(
        max=2,
        acquire=AsyncMock(side_effect=lambda: next(it)),
        release=AsyncMock(side_effect=blocking_release),
        drop=AsyncMock(side_effect=track_drop),
    )
    client = OracleInDbClient(
        "oracle://u:p@localhost:1521/FREEPDB1",
        max_concurrent=2,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_CANCEL_REL", min_sessions=2),
    )
    with patch.object(client, "_get_pool", AsyncMock(return_value=pool)):
        task = asyncio.create_task(client.prewarm_sessions(2, "SELECT 1 FROM DUAL", {}, timeout=2.0))
        await first_release_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    pool.drop.assert_awaited_once_with(c1)
    assert pool.release.await_count == 2
    assert processed == [("release", c1), ("drop", c1), ("release", c2)]
    assert (c1.call_timeout, c2.call_timeout) == (11, 22)


@pytest.mark.asyncio
async def test_explicit_pool_shutdown_per_loop_and_provider_aclose() -> None:
    """Finding #3: aclose() and close_pools_for_loop() close pools and clear registry entries."""
    loop = asyncio.get_running_loop()
    created, [(emb, _ce)], _ = await _setup_oracle_providers(loop, [("HS_EMBED_1", "HS_RERANK_1")])
    assert len(oracle_indb._loop_pools[loop]) == 2

    await emb.aclose()
    assert created[0].closed is True and created[1].closed is False
    assert len(oracle_indb._loop_pools[loop]) == 1

    assert await close_pools_for_loop(loop) == 1
    assert created[1].closed is True
    assert loop not in oracle_indb._loop_pools
    assert loop not in oracle_indb._pool_init_locks
    assert loop not in oracle_indb._pool_prewarm_locks


@pytest.mark.asyncio
async def test_memory_engine_close_closes_oracle_onnx_pools_without_oracledb() -> None:
    """MemoryEngine.close() must close both Oracle ONNX pools without requiring oracledb imported."""
    loop = asyncio.get_running_loop()
    created, [(emb, ce)], make_engine = await _setup_oracle_providers(loop, [("HS_EMBED_1", "HS_RERANK_1")])
    engine = make_engine(emb, ce)
    with patch.dict(sys.modules, {"oracledb": None}):
        await engine.close()

    assert created[0].closed is True and created[1].closed is True
    assert loop not in oracle_indb._loop_pools


@pytest.mark.asyncio
async def test_memory_engine_close_shared_providers_keeps_second_engine_operational() -> None:
    """Closing engine 1 (even twice) must keep shared providers open until engine 2 closes."""
    loop = asyncio.get_running_loop()
    created, [(emb, ce)], make_engine = await _setup_oracle_providers(loop, [("HS_EMBED_SHARED", "HS_RERANK_SHARED")])
    emb._initialized, emb._dimension, ce._initialized = True, 3, True
    engine1, engine2 = make_engine(emb, ce), make_engine(emb, ce)

    await engine1.close()
    await engine1.close()
    assert created[0].closed is False and created[1].closed is False
    assert emb._initialized is True and ce._initialized is True
    assert emb._client is not None and ce._client is not None
    with (
        patch.object(emb._client, "fetch_single", AsyncMock(return_value=array.array("f", [0.1, 0.2, 0.3]))),
        patch.object(ce._client, "fetch_single", AsyncMock(return_value=0.9)),
    ):
        assert await engine2.embeddings.encode_query(["shared"]) == [
            [pytest.approx(0.1), pytest.approx(0.2), pytest.approx(0.3)]
        ]
        assert await engine2._cross_encoder_reranker.cross_encoder.predict([("q", "d")]) == [0.9]
    await engine2.close()
    assert created[0].closed is True and created[1].closed is True
    assert emb._initialized is False and ce._initialized is False and loop not in oracle_indb._loop_pools


@pytest.mark.asyncio
async def test_memory_engine_close_distinct_oracle_providers_preserves_other_engine_pools() -> None:
    """Closing engine 1 must close only engine 1's pools and leave engine 2's pools on the same loop intact."""
    loop = asyncio.get_running_loop()
    created, [(emb1, ce1), (emb2, ce2)], make_engine = await _setup_oracle_providers(
        loop, [("HS_EMBED_E1", "HS_RERANK_E1"), ("HS_EMBED_E2", "HS_RERANK_E2")]
    )
    emb2._initialized, emb2._dimension, ce2._initialized = True, 3, True
    engine1, engine2 = make_engine(emb1, ce1), make_engine(emb2, ce2)

    await engine1.close()
    assert created[0].closed is True and created[1].closed is True
    assert created[2].closed is False and created[3].closed is False
    assert len(oracle_indb._loop_pools[loop]) == 2 and emb2._initialized is True and ce2._initialized is True
    assert emb2._client is not None and ce2._client is not None
    with (
        patch.object(emb2._client, "fetch_single", AsyncMock(return_value=array.array("f", [0.4, 0.5, 0.6]))),
        patch.object(ce2._client, "fetch_single", AsyncMock(return_value=0.75)),
    ):
        assert await engine2.embeddings.encode_query(["still alive"]) == [
            [pytest.approx(0.4), pytest.approx(0.5), pytest.approx(0.6)]
        ]
        assert await engine2._cross_encoder_reranker.cross_encoder.predict([("q", "d")]) == [0.75]
    await engine2.close()
    assert created[2].closed is True and created[3].closed is True and loop not in oracle_indb._loop_pools


@pytest.mark.asyncio
async def test_memory_engine_finalizer_closes_providers_on_gc_when_ref_hits_zero() -> None:
    """LIN-513 #4: GC'd MemoryEngine without close() must still close providers when refcount reaches zero."""
    import gc

    loop = asyncio.get_running_loop()
    created, [(emb, ce)], make_engine = await _setup_oracle_providers(loop, [("HS_EMBED_GC", "HS_RERANK_GC")])
    engine1 = make_engine(emb, ce)
    engine2 = make_engine(emb, ce)

    # Collecting engine1 leaves refcount=1, so engine2's pools stay open.
    del engine1
    gc.collect()
    await asyncio.sleep(0)
    assert created[0].closed is False and created[1].closed is False

    # Collecting engine2 drops refcount to 0, so finalizer must schedule aclose() and close pools.
    del engine2
    gc.collect()
    await asyncio.sleep(0)
    assert created[0].closed is True and created[1].closed is True
    assert loop not in oracle_indb._loop_pools


@pytest.mark.asyncio
async def test_query_embedding_cache_exact_whitespace_and_namespace_isolation() -> None:
    """Finding #4: cache keys preserve exact whitespace (no .strip()) and isolate by model namespace."""
    now = [100.0]
    cache = QueryEmbeddingCache(max_size=4, ttl_seconds=10.0, namespace="HS_EMBED_1", clock=lambda: now[0])
    calls: list[list[str]] = []

    async def compute(missing: list[str]) -> list[list[float]]:
        calls.append(list(missing))
        return [[float(len(t)), float(sum(ord(c) for c in t))] for t in missing]

    v_bare = await cache.get_or_compute(["lei"], compute)
    v_padded = await cache.get_or_compute([" lei "], compute)
    assert v_bare != v_padded
    assert len(calls) == 2

    v_bare_2 = await cache.get_or_compute(["lei"], compute)
    assert v_bare_2 == v_bare
    assert len(calls) == 2

    v_bare_2[0][0] = -999.0
    v_bare_3 = await cache.get_or_compute(["lei"], compute)
    assert v_bare_3[0][0] != -999.0

    now[0] += 11.0
    await cache.get_or_compute(["lei"], compute)
    assert len(calls) == 3

    cache_b = QueryEmbeddingCache(max_size=4, ttl_seconds=10.0, namespace="HS_EMBED_2", clock=lambda: now[0])
    assert cache._cache_key("lei") != cache_b._cache_key("lei")


def test_query_embedding_cache_thread_safe_under_concurrent_evictions() -> None:
    """Finding #4: concurrent threads sharing one QueryEmbeddingCache never raise KeyError."""
    cache = QueryEmbeddingCache(max_size=8, ttl_seconds=60.0, namespace="HS_EMBED_1")
    errors: list[BaseException] = []

    def worker(worker_id: int) -> None:
        async def _run() -> None:
            async def compute(missing: list[str]) -> list[list[float]]:
                return [[float(len(t))] for t in missing]

            for step in range(40):
                key = f"q-{(worker_id * 7 + step) % 20}"
                res = await cache.get_or_compute([key], compute)
                assert res == [[float(len(key))]]

        try:
            asyncio.run(_run())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []


@pytest.mark.asyncio
async def test_query_embedding_cache_singleflight_and_leader_cancellation() -> None:
    cache = QueryEmbeddingCache(max_size=64, ttl_seconds=60.0)
    gate = asyncio.Event()
    call_count = 0

    async def compute_coalesced(missing: list[str]) -> list[list[float]]:
        nonlocal call_count
        call_count += 1
        await gate.wait()
        return [[0.25, 0.75] for _ in missing]

    tasks = [asyncio.create_task(cache.get_or_compute(["same query"], compute_coalesced)) for _ in range(8)]
    await asyncio.sleep(0)
    gate.set()
    results = await asyncio.gather(*tasks)
    assert call_count == 1
    assert all(res == [[0.25, 0.75]] for res in results)

    started = asyncio.Event()
    cancel_calls = 0

    async def compute_cancel(missing: list[str]) -> list[list[float]]:
        nonlocal cancel_calls
        cancel_calls += 1
        if cancel_calls == 1:
            started.set()
            await asyncio.sleep(10)
        return [[1.0, 2.0] for _ in missing]

    leader = asyncio.create_task(cache.get_or_compute(["shared query"], compute_cancel))
    await started.wait()
    follower = asyncio.create_task(cache.get_or_compute(["shared query"], compute_cancel))
    await asyncio.sleep(0)
    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader
    assert await follower == [[1.0, 2.0]]
    assert cancel_calls == 2


@pytest.mark.asyncio
async def test_oracle_embeddings_caches_exact_queries_only_not_documents() -> None:
    emb = OracleInDbEmbeddings(
        database_url="oracle://u:p@localhost:1521/FREEPDB1",
        model_name="HS_EMBED_1",
        query_cache_size=32,
        query_cache_ttl=300.0,
    )
    emb._client = AsyncMock()
    emb._client.fetch_single = AsyncMock(return_value=array.array("f", [0.1, 0.2, 0.3]))
    emb._initialized = True

    q1 = await emb.encode_query(["oracle 26ai"])
    q2 = await emb.encode_query(["oracle 26ai"])
    assert q1 == q2
    assert emb._client.fetch_single.await_count == 1

    await emb.encode_query([" oracle 26ai "])
    assert emb._client.fetch_single.await_count == 2

    await emb.encode_documents(["oracle 26ai"])
    await emb.encode_documents(["oracle 26ai"])
    assert emb._client.fetch_single.await_count == 4


def test_extract_query_focused_window_preserves_date_and_term_under_utf8_byte_budget() -> None:
    """Finding #7: UTF-8 multibyte text keeps [Date: ...] and centered match inside 4000 bytes."""
    date_header = "[Date: October 15, 2026 (2026-10-15)] "
    preamble = "ação perícia laudo técnico documentação jurídica " * 55
    needle = "STJ REsp 2.082.632/DF responsabilidade civil dano moral"
    tail = " 😀 observação complementar pós-auditoria " * 60
    doc = f"{date_header}{preamble}{needle}{tail}"
    assert len(doc.encode("utf-8")) > ORACLE_RERANK_MAX_BYTES

    window = extract_query_focused_window(
        "responsabilidade civil dano moral STJ",
        doc,
        max_chars=4000,
        max_bytes=ORACLE_RERANK_MAX_BYTES,
    )
    assert len(window.encode("utf-8")) <= ORACLE_RERANK_MAX_BYTES
    assert window.startswith(date_header)
    assert "responsabilidade civil" in window
    assert "STJ" in window
    assert truncate_utf8_bytes(window, ORACLE_RERANK_MAX_BYTES) == window

    ce = OracleInDbCrossEncoder(database_url="oracle://u:p@localhost:1521/FREEPDB1", max_chars=4000)
    _, clipped_d = ce._clip_pair("responsabilidade civil dano moral STJ", doc)
    assert clipped_d.startswith(date_header)
    assert "responsabilidade civil" in clipped_d
    assert len(clipped_d.encode("utf-8")) <= ORACLE_RERANK_MAX_BYTES
    assert extract_query_focused_window("unrelated", "doc1 long text", max_chars=10) == "doc1 long "

    date_64 = "[Date: October 15, 2026 (2026-10-15)] "
    w64 = extract_query_focused_window(
        "alpha beta", f"{date_64}{'filler ' * 12}alpha 😀😀😀 beta{' tail' * 12}", max_chars=64, max_bytes=80
    )
    assert w64.startswith(date_64)
    assert ("alpha" in w64, "beta" in w64) == (True, True)
    assert len(w64) <= 64
    assert len(w64.encode("utf-8")) <= 80

    short_date = "[Date: 2026-10-15] "
    w_bytes = extract_query_focused_window(
        "alpha beta",
        f"{short_date}alpha {'😀' * 10} beta {'filler ' * 12}alpha 😀 beta{' tail' * 8}",
        max_chars=64,
        max_bytes=64,
    )
    assert w_bytes.startswith(short_date)
    assert ("alpha" in w_bytes, "beta" in w_bytes) == (True, True)
    assert len(w_bytes) <= 64
    assert len(w_bytes.encode("utf-8")) <= 64


def test_partition_balanced_batches_and_dedupe_pairs() -> None:
    batches_80 = partition_balanced_batches(list(range(80)), batch_size=32, max_concurrent=4)
    assert [len(b) for b in batches_80] == [20, 20, 20, 20]
    assert [x for b in batches_80 for x in b] == list(range(80))

    batches_40 = partition_balanced_batches(list(range(40)), batch_size=32, max_concurrent=4)
    assert [len(b) for b in batches_40] == [10, 10, 10, 10]

    batches_3 = partition_balanced_batches(["a", "b", "c"], batch_size=2, max_concurrent=4)
    assert batches_3 == [["a", "b"], ["c"]]

    unique, index_map = dedupe_pairs([("q", "a"), ("q", "b"), ("q", "a"), ("q", "c"), ("q", "b")])
    assert unique == [("q", "a"), ("q", "b"), ("q", "c")]
    assert index_map == [0, 1, 0, 2, 1]


@pytest.mark.asyncio
async def test_oracle_cross_encoder_dedupes_pairs_and_uses_varchar2_json_table() -> None:
    ce = OracleInDbCrossEncoder(
        database_url="oracle://u:p@localhost:1521/FREEPDB1",
        model_name="HS_RERANK_1",
        batch_size=32,
        max_concurrent=4,
        max_chars=1000,
    )
    ce._client = AsyncMock()
    ce._client.fetch_json_table_batch = AsyncMock(return_value=[3.5, -1.2])
    ce._initialized = True

    scores = await ce.predict([("q", "doc A"), ("q", "doc B"), ("q", "doc A"), ("q", "doc B")])
    assert scores == [3.5, -1.2, 3.5, -1.2]
    ce._client.fetch_json_table_batch.assert_awaited_once()
    sql = ce._client.fetch_json_table_batch.call_args.args[0]
    payload = ce._client.fetch_json_table_batch.call_args.args[1]
    assert "VARCHAR2(4000)" in sql
    assert "CLOB" not in sql
    assert len(payload) == 2


def test_wave3_oracle_config_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", "oracle://u:p@localhost:1521/FREEPDB1")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_ORACLE_QUERY_CACHE_SIZE", "256")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_ORACLE_QUERY_CACHE_TTL", "120.5")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_ORACLE_QUERY_FOCUS_WINDOW", "false")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_ORACLE_PREWARM_SESSIONS", "2")

    cfg = HindsightConfig.from_env()
    assert cfg.embeddings_oracle_query_cache_size == 256
    assert cfg.embeddings_oracle_query_cache_ttl == pytest.approx(120.5)

    emb = create_oracle_embeddings(cfg)
    assert emb._query_cache.max_size == 256
    assert emb._query_cache.ttl_seconds == pytest.approx(120.5)

    rerank_cfg = OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")
    assert rerank_cfg.query_focus_window is False
    assert rerank_cfg.prewarm_sessions == 2

    monkeypatch.setenv("HINDSIGHT_API_RERANKER_ORACLE_PREWARM_SESSIONS", "0")
    disabled_cfg = OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")
    assert disabled_cfg.prewarm_sessions == 0

    monkeypatch.delenv("HINDSIGHT_API_RERANKER_ORACLE_PREWARM_SESSIONS")
    default_cfg = OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")
    assert default_cfg.prewarm_sessions < 0
