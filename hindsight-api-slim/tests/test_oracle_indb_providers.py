"""Unit tests for Oracle 26ai in-database ONNX embeddings and reranker providers."""

from __future__ import annotations

import array
import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

from hindsight_api.config import HindsightConfig
from hindsight_api.engine import oracle_indb
from hindsight_api.engine.cross_encoder import MultiCrossEncoder, OracleInDbCrossEncoder, create_cross_encoder_from_env
from hindsight_api.engine.embeddings import (
    OracleInDbEmbeddings,
    RemoteTEIEmbeddings,
    SplitEmbeddings,
    create_embeddings_from_env,
)
from hindsight_api.engine.oracle_indb import (
    ORACLE_EMBED_MAX_BYTES,
    ORACLE_RERANK_MAX_BYTES,
    truncate_utf8_bytes,
    validate_oracle_model_name,
)


def test_truncate_utf8_bytes_preserves_multibyte_boundaries():
    assert truncate_utf8_bytes("", 10) == ""
    assert truncate_utf8_bytes("abc", 0) == ""
    assert truncate_utf8_bytes("ação", 10) == "ação"
    assert truncate_utf8_bytes("ááá", 5) == "áá"
    assert truncate_utf8_bytes("€€", 5) == "€"
    assert truncate_utf8_bytes("😀😀", 7) == "😀"


@pytest.mark.asyncio
async def test_oracle_reranker_caps_multibyte_documents_within_4000_bytes():
    ce = OracleInDbCrossEncoder(database_url="oracle://u:p@localhost:1521/FREEPDB1", batch_size=2, max_chars=4000)
    ce._client = AsyncMock()
    ce._client.fetch_json_table_batch = AsyncMock(return_value=[0.9, 0.1])
    ce._initialized = True

    accented = "á" * 4000
    scores = await ce.predict([("perícia", accented), ("perícia", "curto")])

    assert scores == [0.9, 0.1]
    sent = ce._client.fetch_json_table_batch.call_args.args[1]
    assert len(sent[0]["d"].encode("utf-8")) <= ORACLE_RERANK_MAX_BYTES
    assert sent[0]["d"] == "á" * 2000


@pytest.mark.asyncio
async def test_oracle_embeddings_caps_single_and_batch_texts_within_32000_bytes():
    emb = OracleInDbEmbeddings(database_url="oracle://u:p@localhost:1521/FREEPDB1", batch_size=2)
    emb._client = AsyncMock()
    emb._client.fetch_single = AsyncMock(return_value=array.array("f", [0.1, 0.2]))
    emb._client.fetch_json_table_batch = AsyncMock(
        return_value=[array.array("f", [0.3, 0.4]), array.array("f", [0.5, 0.6])]
    )
    emb._initialized = True

    huge = "á" * 20000
    out_single = await emb.encode([huge])
    out_batch = await emb.encode([huge, "ok"])

    assert len(out_single) == 1
    assert len(out_batch) == 2
    sent_single = emb._client.fetch_single.call_args.args[1]["txt"]
    sent_batch = emb._client.fetch_json_table_batch.call_args.args[1]
    assert len(sent_single.encode("utf-8")) <= ORACLE_EMBED_MAX_BYTES
    assert len(sent_batch[0].encode("utf-8")) <= ORACLE_EMBED_MAX_BYTES
    assert sent_batch[1] == "ok"


def test_validate_oracle_model_name():
    assert validate_oracle_model_name("hs_embed_1") == "HS_EMBED_1"
    assert validate_oracle_model_name("  HS_RERANK_1 ") == "HS_RERANK_1"
    for bad in ("", "1bad", "hs-embed-1", "HS_EMBED_1; DROP TABLE", "a b"):
        with pytest.raises(ValueError):
            validate_oracle_model_name(bad)


def test_factories_select_oracle_providers(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", "oracle://u:p@localhost:1521/FREEPDB1")
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "HS26_ONNX")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "oracle")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_ORACLE_MODEL", "HS_EMBED_1")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_PROVIDER", "oracle")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_ORACLE_MODEL", "HS_RERANK_1")

    cfg = HindsightConfig.from_env()
    with patch("hindsight_api.config.get_config", return_value=cfg):
        emb = create_embeddings_from_env()
        ce = create_cross_encoder_from_env()

    assert isinstance(emb, OracleInDbEmbeddings)
    assert emb.provider_name == "oracle"
    assert emb.model_name == "HS_EMBED_1"
    assert isinstance(ce, OracleInDbCrossEncoder)
    assert ce.provider_name == "oracle"
    assert ce.model_name == "HS_RERANK_1"
    assert ce.retry_policy is not None


def test_reranker_loads_oracle_only_when_selected():
    probe = """
import sys
from dataclasses import replace
from hindsight_api.config import HindsightConfig
from hindsight_api.engine.cross_encoder import create_cross_encoder

member = HindsightConfig.from_env().reranker_chain()[0]
assert create_cross_encoder(replace(member, provider="rrf")).provider_name == "rrf"
try:
    create_cross_encoder(replace(member, provider="unknown"))
except ValueError as exc:
    assert "Unknown reranker provider: unknown" in str(exc) and "'oracle'" in str(exc)
else:
    raise AssertionError("unknown reranker accepted")
assert "hindsight_api.engine.oracle_indb" not in sys.modules
assert create_cross_encoder(replace(member, provider="OrAcLe")).provider_name == "oracle"
assert "hindsight_api.engine.oracle_indb" in sys.modules
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("HINDSIGHT_API_")}
    subprocess.run([sys.executable, "-c", probe], env=env, check=True, timeout=60)


@pytest.mark.asyncio
async def test_indexed_oracle_reranker_can_take_over_and_fail_over_to_rrf(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_PROVIDER", "tei")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_TEI_URL", "http://tei")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_1_PROVIDER", "oracle")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_1_ORACLE_MODEL", "HS_BACKUP")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_1_MAX_TOKENS_PER_CANDIDATE", "96")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_2_PROVIDER", "rrf")
    monkeypatch.delenv("HINDSIGHT_API_RERANKER_3_PROVIDER", raising=False)
    with patch("hindsight_api.config.get_config", return_value=HindsightConfig.from_env()):
        chain = create_cross_encoder_from_env()
    assert isinstance(chain, MultiCrossEncoder)
    primary, oracle, _ = chain._members
    assert isinstance(oracle, OracleInDbCrossEncoder)
    assert oracle.model_name == "HS_BACKUP"
    assert oracle.max_tokens_per_candidate == 96
    assert oracle.retry_policy is not None
    monkeypatch.setattr(primary, "initialize", AsyncMock(side_effect=ConnectionError("TEI unavailable")))
    monkeypatch.setattr(oracle, "initialize", AsyncMock())
    monkeypatch.setattr(oracle, "predict", AsyncMock(side_effect=[[0.9, 0.1], ConnectionError("Oracle unavailable")]))
    pairs = [("q", "a"), ("q", "b")]
    assert await chain.predict(pairs) == [0.9, 0.1]
    assert chain.provider_name == "oracle"
    assert await chain.predict(pairs) == [0.5, 0.5]
    assert chain.provider_name == "rrf"


def test_only_selecting_oracle_loads_oracle_indb():
    probe = """
import sys
from dataclasses import replace
from hindsight_api.config import HindsightConfig
from hindsight_api.engine.embeddings import _create_embeddings

config = replace(HindsightConfig.from_env(), embeddings_provider="tei", embeddings_tei_url="http://tei")
assert _create_embeddings(config).provider_name == "tei"
assert "hindsight_api.engine.oracle_indb" not in sys.modules
oracle = replace(config, embeddings_provider="oracle", embeddings_oracle_database_url="oracle://u:p@localhost:1521/FREEPDB1")
assert _create_embeddings(oracle).provider_name == "oracle"
assert "hindsight_api.engine.oracle_indb" in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe], check=True, timeout=60)


def test_unknown_provider_still_lists_oracle():
    config = replace(
        HindsightConfig.from_env(), embeddings_provider="unknown", query_embeddings=None, passage_embeddings=None
    )
    with patch("hindsight_api.config.get_config", return_value=config):
        with pytest.raises(ValueError, match="Unknown embeddings provider: unknown.*'oracle'"):
            create_embeddings_from_env()


def test_oracle_query_provider_keeps_its_prefixes_with_a_tei_passage_provider():
    config = replace(HindsightConfig.from_env(), embeddings_provider="tei", embeddings_tei_url="http://tei")
    query = replace(
        config,
        embeddings_provider="OrAcLe",
        embeddings_oracle_database_url="oracle://u:p@localhost:1521/FREEPDB1",
        embeddings_query_prefix="query: ",
        embeddings_passage_prefix="passage: ",
    )
    with patch(
        "hindsight_api.config.get_config", return_value=replace(config, query_embeddings=query, passage_embeddings=None)
    ):
        split = create_embeddings_from_env()
    assert isinstance(split, SplitEmbeddings)
    assert isinstance(split.query, OracleInDbEmbeddings)
    assert split.query.query_prefix == "query: "
    assert split.query.passage_prefix == "passage: "
    assert isinstance(split.passage, RemoteTEIEmbeddings)


@pytest.mark.asyncio
async def test_oracle_indb_embeddings_batch_and_single():
    emb = OracleInDbEmbeddings(
        database_url="oracle://u:p@localhost:1521/FREEPDB1", model_name="HS_EMBED_1", batch_size=2
    )
    emb._client = AsyncMock()
    emb._client.verify_mining_model = AsyncMock(return_value=None)
    emb._client.fetch_single = AsyncMock(return_value=array.array("f", [0.1, 0.2, 0.3]))
    emb._client.fetch_json_table_batch = AsyncMock(
        return_value=[array.array("f", [0.4, 0.5, 0.6]), array.array("f", [0.7, 0.8, 0.9])]
    )

    await emb.initialize()
    assert emb.dimension == 3

    out1 = await emb.encode(["hello"])
    assert len(out1) == 1 and pytest.approx(out1[0]) == [0.1, 0.2, 0.3]

    out3 = await emb.encode(["a", "b", "c"])
    assert len(out3) == 3
    assert pytest.approx(out3[0]) == [0.4, 0.5, 0.6]
    assert pytest.approx(out3[2]) == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_oracle_indb_cross_encoder_batch_and_single():
    ce = OracleInDbCrossEncoder(
        database_url="oracle://u:p@localhost:1521/FREEPDB1",
        model_name="HS_RERANK_1",
        batch_size=2,
        max_chars=10,
    )
    ce._client = AsyncMock()
    ce._client.verify_mining_model = AsyncMock(return_value=None)
    ce._client.fetch_single = AsyncMock(return_value=1.25)
    ce._client.fetch_json_table_batch = AsyncMock(return_value=[2.5, -3.5])

    await ce.initialize()
    scores = await ce.predict([("query", "doc1 long text"), ("query", "doc2"), ("query", "doc3")])
    assert scores == [2.5, -3.5, 1.25]
    # Verify max_chars truncation applied to JSON_TABLE payload
    sent_items = ce._client.fetch_json_table_batch.call_args.args[1]
    assert sent_items[0]["d"] == "doc1 long "


@pytest.fixture
def indb_pool(monkeypatch: pytest.MonkeyPatch) -> Mock:
    conn = Mock(spec=["call_timeout", "close", "cursor"], call_timeout=100, close=AsyncMock())
    pool = Mock(acquire=AsyncMock(return_value=conn), release=AsyncMock(), drop=AsyncMock())
    monkeypatch.setattr(oracle_indb, "_import_oracledb", Mock())
    monkeypatch.setattr(oracle_indb.OracleInDbClient, "_get_pool", AsyncMock(return_value=pool))
    return pool


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.asyncio
async def test_oracle_reranker_times_out_waiting_for_pool(batch_size: int, indb_pool: Mock) -> None:
    async def acquire() -> None:
        await asyncio.sleep(10)
        pytest.fail("reranker did not time out while waiting for the pool")

    indb_pool.acquire.side_effect = acquire
    ce = OracleInDbCrossEncoder(database_url="test-dsn", timeout=0.05)

    with pytest.raises(TimeoutError):
        await ce._score_batch([("query", "document")] * batch_size)

    indb_pool.acquire.assert_awaited_once()
    indb_pool.release.assert_not_awaited()
    indb_pool.drop.assert_not_awaited()


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.asyncio
async def test_oracle_reranker_applies_driver_timeout_and_restores_it(batch_size: int, indb_pool: Mock) -> None:
    driver_error = RuntimeError("DPY-4024: call timeout exceeded")
    conn = indb_pool.acquire.return_value

    async def execute(*_args: object) -> None:
        assert conn.call_timeout == 1250
        raise driver_error

    cursor = conn.cursor.return_value
    cursor.execute = AsyncMock(side_effect=execute)
    cursor.close.side_effect = RuntimeError("cursor close failed")
    ce = OracleInDbCrossEncoder(database_url="test-dsn", timeout=1.25)

    with pytest.raises(RuntimeError, match="DPY-4024") as exc:
        await ce._score_batch([("query", "document")] * batch_size)

    assert exc.value is driver_error
    assert conn.call_timeout == 100
    indb_pool.release.assert_awaited_once_with(conn)
    indb_pool.drop.assert_not_awaited()


@pytest.mark.asyncio
async def test_oracle_indb_reports_cursor_close_error_after_success(indb_pool: Mock) -> None:
    conn = indb_pool.acquire.return_value
    cursor = conn.cursor.return_value
    cursor.execute = AsyncMock()
    cursor.fetchone = AsyncMock(return_value=(1.25,))
    cursor.close.side_effect = RuntimeError("cursor close failed")
    client = oracle_indb.OracleInDbClient("test-dsn")

    with pytest.raises(RuntimeError, match="cursor close failed"):
        await client.fetch_single("SELECT 1.25 FROM DUAL", {})

    indb_pool.release.assert_awaited_once_with(conn)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.asyncio
async def test_oracle_reranker_drops_connection_on_cancel(batch_size: int, indb_pool: Mock) -> None:
    conn = indb_pool.acquire.return_value
    cursor = conn.cursor.return_value
    cursor.execute = AsyncMock(side_effect=asyncio.CancelledError)
    cursor.close.side_effect = RuntimeError("connection interrupted")
    ce = OracleInDbCrossEncoder(database_url="test-dsn", timeout=1.25)

    with pytest.raises(asyncio.CancelledError):
        await ce._score_batch([("query", "document")] * batch_size)

    indb_pool.drop.assert_awaited_once_with(conn)
    indb_pool.release.assert_not_awaited()


@pytest.mark.asyncio
async def test_oracle_indb_closes_connection_if_drop_fails(indb_pool: Mock) -> None:
    conn = indb_pool.acquire.return_value
    indb_pool.drop.side_effect = RuntimeError("drop failed")
    conn.close.side_effect = RuntimeError("close failed")
    client = oracle_indb.OracleInDbClient("test-dsn")

    with pytest.raises(asyncio.CancelledError):
        async with client.acquire():
            raise asyncio.CancelledError

    indb_pool.drop.assert_awaited_once_with(conn)
    conn.close.assert_awaited_once_with()
    indb_pool.release.assert_not_awaited()


def _exceeds_bind_limit(payload: object) -> bool:
    return isinstance(payload, str) and len(payload.encode("utf-8")) > 32000


class _JsonTableCursor:
    """Stands in for Oracle 26ai: only a native JSON bind survives a payload over 32,000 bytes."""

    def __init__(self) -> None:
        self._input_types: dict[str, object] = {}
        self._rows: list[tuple[int, float]] = []

    def setinputsizes(self, **types: object) -> None:
        self._input_types = types

    async def execute(self, _sql: str, params: dict[str, Any]) -> None:
        payload = params["payload"]
        native_json = self._input_types.get("payload") == "DB_TYPE_JSON"
        if not native_json and _exceeds_bind_limit(payload):
            raise RuntimeError("ORA-01460: unimplemented or unreasonable conversion requested")
        items = payload if native_json else json.loads(str(payload))
        self._rows = [(idx, float(item["d"].split()[0])) for idx, item in enumerate(items, 1)]

    async def fetchall(self) -> list[tuple[int, float]]:
        return self._rows

    def close(self) -> None:
        pass


@pytest.mark.parametrize("filler", ["x", "ç"])
@pytest.mark.asyncio
async def test_oracle_reranker_scores_batches_over_32kb_in_order(
    filler: str, indb_pool: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = Mock(DB_TYPE_JSON="DB_TYPE_JSON", DB_TYPE_CLOB="DB_TYPE_CLOB")
    monkeypatch.setattr(oracle_indb, "_import_oracledb", Mock(return_value=driver))
    indb_pool.acquire.return_value.cursor = Mock(side_effect=_JsonTableCursor)
    ce = OracleInDbCrossEncoder(database_url="test-dsn", batch_size=32)
    ce._initialized = True
    expected = [float((i * 37) % 101) for i in range(40)]

    scores = await ce.predict([("query", f"{score} {filler * 1200}") for score in expected])

    assert scores == expected


def test_array_embedding_conversion():
    arr = array.array("f", [0.25, -0.5, 0.75])
    np_vec = np.asarray(arr, dtype=np.float32)
    assert np_vec.dtype == np.float32
    assert pytest.approx(np_vec.tolist()) == [0.25, -0.5, 0.75]
