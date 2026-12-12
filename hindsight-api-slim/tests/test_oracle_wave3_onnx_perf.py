"""Unit tests for Wave-3 Oracle 26ai ONNX in-DB performance optimizations.

All tests run without requiring a live Oracle database or ``oracledb`` installed.
"""

from __future__ import annotations

import array
import asyncio
import importlib.util
from pathlib import Path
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
    OracleInDbClient,
    OracleInDbCrossEncoder,
    OracleInDbEmbeddings,
    OraclePoolSpec,
    create_oracle_embeddings,
)


def test_per_model_pool_isolation_prevents_pga_eviction() -> None:
    """Embed and rerank providers must acquire separate pools even with identical DSN."""
    created_pools: list[tuple[dict[str, object], object]] = []

    def fake_create_pool_async(**kwargs: object) -> object:
        pool = object()
        created_pools.append((dict(kwargs), pool))
        return pool

    fake_oracledb = Mock(create_pool_async=fake_create_pool_async)
    dsn = "oracle://u:p@localhost:1521/FREEPDB1"

    emb = OracleInDbEmbeddings(database_url=dsn, model_name="HS_EMBED_1", max_concurrent=2)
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
            return p_emb_1, p_emb_2, p_rerank, p_rerank_other

    p_emb_1, p_emb_2, p_rerank, p_rerank_other = asyncio.run(_run())
    assert p_emb_1 is p_emb_2
    assert p_emb_1 is not p_rerank
    assert p_rerank is not p_rerank_other
    assert len(created_pools) == 3
    assert created_pools[0][0]["min"] == 1
    assert created_pools[0][0]["max"] == 2
    assert created_pools[1][0]["min"] == 4
    assert created_pools[1][0]["max"] == 4


@pytest.mark.asyncio
async def test_prewarm_sessions_warms_distinct_connections_concurrently() -> None:
    conns = []
    for idx in range(3):
        cur = Mock(execute=AsyncMock(), fetchone=AsyncMock(return_value=(0.5,)), close=Mock())
        conn = Mock(spec=["call_timeout", "close", "cursor", "id"], call_timeout=0, close=AsyncMock(), id=idx)
        conn.cursor = Mock(return_value=cur)
        conns.append(conn)

    it = iter(conns)
    pool = Mock(
        acquire=AsyncMock(side_effect=lambda: next(it)),
        release=AsyncMock(),
        drop=AsyncMock(),
    )
    client = OracleInDbClient(
        "oracle://u:p@localhost:1521/FREEPDB1",
        max_concurrent=3,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_1", min_sessions=3),
    )

    with patch.object(client, "_get_pool", AsyncMock(return_value=pool)):
        warmed = await client.prewarm_sessions(3, "SELECT 1 FROM DUAL", {}, timeout=5.0)

    assert warmed == 3
    assert pool.acquire.await_count == 3
    assert pool.release.await_count == 3
    for conn in conns:
        conn.cursor.return_value.execute.assert_awaited_once_with("SELECT 1 FROM DUAL", {})
        assert conn.call_timeout == 0


@pytest.mark.asyncio
async def test_prewarm_sessions_releases_all_connections_on_probe_error() -> None:
    good_cur = Mock(execute=AsyncMock(), fetchone=AsyncMock(return_value=(1.0,)), close=Mock())
    bad_cur = Mock(execute=AsyncMock(side_effect=RuntimeError("ORA-40216")), fetchone=AsyncMock(), close=Mock())
    c1 = Mock(
        spec=["call_timeout", "close", "cursor"], call_timeout=10, close=AsyncMock(), cursor=Mock(return_value=good_cur)
    )
    c2 = Mock(
        spec=["call_timeout", "close", "cursor"], call_timeout=20, close=AsyncMock(), cursor=Mock(return_value=bad_cur)
    )
    it = iter([c1, c2])
    pool = Mock(acquire=AsyncMock(side_effect=lambda: next(it)), release=AsyncMock(), drop=AsyncMock())
    client = OracleInDbClient(
        "oracle://u:p@localhost:1521/FREEPDB1",
        max_concurrent=2,
        pool_spec=OraclePoolSpec(pool_key="rerank:HS_RERANK_1", min_sessions=2),
    )

    with patch.object(client, "_get_pool", AsyncMock(return_value=pool)):
        with pytest.raises(RuntimeError, match="ORA-40216"):
            await client.prewarm_sessions(2, "SELECT 1 FROM DUAL", {}, timeout=2.0)

    assert pool.release.await_count == 2
    assert c1.call_timeout == 10
    assert c2.call_timeout == 20


@pytest.mark.asyncio
async def test_query_embedding_cache_lru_ttl_and_case_sensitivity() -> None:
    now = [100.0]
    cache = QueryEmbeddingCache(max_size=2, ttl_seconds=10.0, clock=lambda: now[0])
    calls: list[list[str]] = []

    async def compute(missing: list[str]) -> list[list[float]]:
        calls.append(list(missing))
        return [[float(len(t)), float(sum(ord(c) for c in t))] for t in missing]

    v1 = await cache.get_or_compute(["  STJ REsp  "], compute)
    v2 = await cache.get_or_compute(["STJ REsp"], compute)
    assert v1 == v2
    assert len(calls) == 1

    # Defensive copy: mutating caller output must not poison cached value.
    v1[0][0] = -999.0
    v3 = await cache.get_or_compute(["STJ REsp"], compute)
    assert v3[0][0] != -999.0

    # Case-sensitive keys stay distinct for BPE tokenizers.
    v_lower = await cache.get_or_compute(["stj resp"], compute)
    assert v_lower != v3
    assert len(calls) == 2

    # LRU eviction with max_size=2: adding a 3rd key evicts the oldest ("STJ REsp").
    await cache.get_or_compute(["third query"], compute)
    assert len(calls) == 3
    await cache.get_or_compute(["STJ REsp"], compute)
    assert len(calls) == 4

    # TTL expiration triggers recompute.
    now[0] += 11.0
    await cache.get_or_compute(["STJ REsp"], compute)
    assert len(calls) == 5


@pytest.mark.asyncio
async def test_query_embedding_cache_singleflight_coalesces_concurrent_requests() -> None:
    cache = QueryEmbeddingCache(max_size=64, ttl_seconds=60.0)
    gate = asyncio.Event()
    call_count = 0

    async def compute(missing: list[str]) -> list[list[float]]:
        nonlocal call_count
        call_count += 1
        await gate.wait()
        return [[0.25, 0.75] for _ in missing]

    tasks = [asyncio.create_task(cache.get_or_compute(["same query"], compute)) for _ in range(8)]
    await asyncio.sleep(0)
    gate.set()
    results = await asyncio.gather(*tasks)

    assert call_count == 1
    assert all(res == [[0.25, 0.75]] for res in results)


@pytest.mark.asyncio
async def test_query_embedding_cache_leader_cancellation_lets_follower_recompute() -> None:
    cache = QueryEmbeddingCache(max_size=64, ttl_seconds=60.0)
    started = asyncio.Event()
    calls = 0

    async def compute(missing: list[str]) -> list[list[float]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await asyncio.sleep(10)
        return [[1.0, 2.0] for _ in missing]

    leader = asyncio.create_task(cache.get_or_compute(["shared query"], compute))
    await started.wait()
    follower = asyncio.create_task(cache.get_or_compute(["shared query"], compute))
    await asyncio.sleep(0)

    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader

    follower_result = await follower
    assert follower_result == [[1.0, 2.0]]
    assert calls == 2


@pytest.mark.asyncio
async def test_oracle_embeddings_caches_queries_only_not_documents() -> None:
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
    q2 = await emb.encode_query(["  oracle 26ai  "])
    assert q1 == q2
    assert emb._client.fetch_single.await_count == 1

    # encode_documents bypasses query cache so retain never pollutes query LRU.
    await emb.encode_documents(["oracle 26ai"])
    await emb.encode_documents(["oracle 26ai"])
    assert emb._client.fetch_single.await_count == 3


def test_extract_query_focused_window_preserves_date_and_centers_buried_hit() -> None:
    date_header = "[Date: October 15, 2026 (2026-10-15)] "
    preamble = "general session notes without relevant tokens " * 20
    needle = "STJ REsp 2.082.632/DF fixed responsabilidade civil and dano moral criteria"
    tail = " trailing boilerplate words" * 20
    doc = f"{date_header}{preamble}{needle}{tail}"

    window = extract_query_focused_window("responsabilidade civil dano moral STJ", doc, max_chars=220)
    assert len(window) <= 220
    assert window.startswith(date_header)
    assert "responsabilidade civil" in window
    assert "dano moral" in window

    # When no query terms match, falls back to exact prefix truncation for compatibility.
    fallback = extract_query_focused_window("unrelated", "doc1 long text", max_chars=10)
    assert fallback == "doc1 long "


def test_partition_balanced_batches_and_dedupe_pairs() -> None:
    batches_80 = partition_balanced_batches(list(range(80)), batch_size=32, max_concurrent=4)
    assert [len(b) for b in batches_80] == [20, 20, 20, 20]
    assert [x for b in batches_80 for x in b] == list(range(80))

    batches_40 = partition_balanced_batches(list(range(40)), batch_size=32, max_concurrent=4)
    assert [len(b) for b in batches_40] == [10, 10, 10, 10]

    # Small batches preserve batch_size slicing.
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


def test_build_oracle_onnx_models_script_helpers(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "build_oracle_onnx_models.py"
    spec = importlib.util.spec_from_file_location("build_oracle_onnx_models", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text(
        '{"model":{"vocab":{"a":0,"b":1},"merges":["a b","a\\nb"]},"added_tokens":[{"content":"<bos>","id":2}]}',
        encoding="utf-8",
    )
    attrs = mod.load_spm_tokenizer_attrs(tok_file)
    assert attrs["model_name"] == "Llama"
    assert "<0x0A>" in attrs["merges"]
    assert attrs["added_token"] == "<bos>=2"
    assert '"embedding"' in mod.oracle_load_metadata("embed")
    assert '"regression"' in mod.oracle_load_metadata("rerank")
    parsed = mod.parse_args(["--kind", "rerank", "--output", str(tmp_path / "out.onnx")])
    assert parsed.precision == "qint8"
    assert parsed.max_seq_len == 512
    assert parsed.no_shared_tokenizer is False
