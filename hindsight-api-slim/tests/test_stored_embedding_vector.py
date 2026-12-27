"""Recall dedup reads stored embeddings back from either backend (Notion: Caderno de Memórias em AI §4).

Postgres returns pgvector text; Oracle's rewriter drops ``embedding::text`` and python-oracledb hands
the VECTOR column back as an ``array.array``. Parsing the latter as text raised, so dedup's cosine
pre-filter was silently off on Oracle.
"""

import array
import asyncio
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from hindsight_api.engine import memory_engine
from hindsight_api.engine.db import oracle
from hindsight_api.engine.db.oracle import OracleConnection
from hindsight_api.engine.db.result import DictResultRow
from hindsight_api.engine.memories import get_memories
from hindsight_api.engine.memories.base import StoredUnitEmbedding, iter_stored_embeddings
from hindsight_api.engine.memory_engine import _stored_embedding_vector
from hindsight_api.engine.retain.orchestrator import _run_final_semantic_ann
from hindsight_api.engine.search.decision_reranker import DecisionModelReranker, DecisionRerankOptions

EXPECTED = np.array([0.25, -0.5, 1.0], dtype=np.float32)


@pytest.mark.parametrize(
    "stored",
    [
        "[0.25,-0.5,1]",
        " [0.25, -0.5, 1.0] ",
        array.array("f", [0.25, -0.5, 1.0]),
        array.array("d", [0.25, -0.5, 1.0]),
        [0.25, -0.5, 1.0],
        np.array([0.25, -0.5, 1.0], dtype=np.float64),
    ],
    ids=["pgvector-text", "pgvector-text-spaced", "oracle-float32", "oracle-float64", "list", "numpy"],
)
def test_stored_embedding_vector_reads_every_backend_shape(stored):
    vector = _stored_embedding_vector(stored)
    assert vector.dtype == np.float32
    np.testing.assert_allclose(vector, EXPECTED)


@dataclass
class OracleRows:
    backend: MagicMock
    unit_ids: list[str]


def _oracle_rows(monkeypatch, *vectors) -> OracleRows:
    # The row conversion runs in the adapter. Only its optional driver is a test double.
    monkeypatch.setattr(oracle, "_import_oracledb", MagicMock())
    ids = [uuid.uuid4() for _ in vectors]
    driver = MagicMock(call_timeout=0)
    cursor = driver.cursor.return_value

    async def execute(query, params):
        cursor.description = [("ID",)]
        rows = [(key.bytes,) for key in ids]
        if "embedding" in query.lower():
            cursor.description += [("EMBEDDING",), ("FACT_TYPE",)]
            rows = [(key.bytes, value, "world") for key, value in zip(ids, vectors, strict=True)]
        cursor.fetchall = AsyncMock(return_value=rows)

    cursor.execute = AsyncMock(side_effect=execute)
    backend = MagicMock(_wraps_backend=True)
    backend.acquire.return_value.__aenter__.return_value = OracleConnection(driver)
    return OracleRows(backend=backend, unit_ids=[str(key) for key in ids])


@pytest.fixture
def oracle_vectors(monkeypatch) -> OracleRows:
    return _oracle_rows(monkeypatch, array.array("f", EXPECTED), None)


@pytest.mark.asyncio
async def test_oracle_embedding_rows_keep_text_keys_native_vectors_and_nulls(oracle_vectors: OracleRows):
    async with oracle_vectors.backend.acquire() as conn:
        rows = await get_memories().unit_embeddings(
            conn=conn, fq_table=str, bank_id="bank-1", unit_ids=oracle_vectors.unit_ids
        )
    assert [row.unit_id for row in rows] == oracle_vectors.unit_ids
    assert rows[0].fact_type == "world"
    assert isinstance(rows[0].embedding, array.array)
    np.testing.assert_allclose(rows[0].embedding, EXPECTED)
    assert rows[1].embedding is None


@pytest.mark.asyncio
async def test_recall_finds_only_the_alike_pair_in_reranked_oracle_rows(monkeypatch):
    near = array.array("f", [1, 0])
    rows = _oracle_rows(monkeypatch, near, array.array("f", [0, 1]), near, None)
    engine = MagicMock()
    engine._get_backend = AsyncMock(return_value=rows.backend)
    vectors = asyncio.create_task(memory_engine.MemoryEngine._candidate_embeddings(engine, "bank-1", rows.unit_ids))
    options = DecisionRerankOptions(ids=rows.unit_ids, embeddings=vectors)

    pairs = await DecisionModelReranker._alike(options, [1, 2, 3, 0], [1.0, 0.9, 0.8, 0.7])

    assert pairs == {frozenset((1, 3))}


@pytest.mark.asyncio
async def test_candidate_embeddings_returns_vectors_for_oracle_rows(oracle_vectors: OracleRows):
    unit_ids = oracle_vectors.unit_ids
    engine = MagicMock()
    engine._get_backend = AsyncMock(return_value=oracle_vectors.backend)

    vectors = await memory_engine.MemoryEngine._candidate_embeddings(engine, "bank-1", unit_ids)

    assert vectors is not None and set(vectors) == {unit_ids[0]}
    np.testing.assert_allclose(vectors[unit_ids[0]], EXPECTED)


@dataclass
class _ExtensionRow:
    """Record returned by stores that predate StoredUnitEmbedding."""

    id: uuid.UUID | str
    embedding: array.array | str
    fact_type: str = "world"


def test_read_only_extension_row_keeps_the_native_vector() -> None:
    source = _ExtensionRow(uuid.uuid4(), array.array("f", EXPECTED))
    record: Mapping[str, object] = MappingProxyType(vars(source))
    (row,) = iter_stored_embeddings([record])
    assert row.unit_id == str(source.id)
    assert row.embedding is source.embedding
    assert row.fact_type == source.fact_type


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True], ids=["pgvector", "oracle"])
@pytest.mark.parametrize("driver_row", [False, True], ids=["mapping", "driver"])
async def test_extension_rows_support_recall_and_final_links(
    monkeypatch: pytest.MonkeyPatch, oracle_vectors: OracleRows, native: bool, driver_row: bool
) -> None:
    seed, empty = oracle_vectors.unit_ids
    vector = array.array("f", EXPECTED) if native else "[0.25,-0.5,1]"
    record = asdict(_ExtensionRow(uuid.UUID(seed) if native else seed, vector))
    rows = [StoredUnitEmbedding(empty, None, "experience"), DictResultRow(record) if driver_row else record]
    store = get_memories()
    load = AsyncMock(return_value=rows)
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(store, "unit_embeddings", load)
    monkeypatch.setattr(store, "compute_semantic_links_ann", search)
    engine = MagicMock()
    engine._get_backend = AsyncMock(return_value=oracle_vectors.backend)

    vectors = await memory_engine.MemoryEngine._candidate_embeddings(engine, "bank-1", oracle_vectors.unit_ids)
    assert vectors is not None and set(vectors) == {seed}
    np.testing.assert_allclose(vectors[seed], EXPECTED)

    await _run_final_semantic_ann(
        oracle_vectors.backend, "bank-1", oracle_vectors.unit_ids, threshold=0.8, log_buffer=[]
    )
    search.assert_awaited_once()
    assert load.await_count == 2
    assert all(call.kwargs["bank_id"] == "bank-1" for call in load.await_args_list)
    assert search.await_args.kwargs["unit_ids"] == [seed]
    assert search.await_args.kwargs["fact_types"] == ["world"]
    assert search.await_args.kwargs["embeddings"] == [vector]


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True], ids=["streaming", "facts-committed"])
async def test_final_semantic_search_receives_the_stored_oracle_vector(monkeypatch, oracle_vectors: OracleRows, resume):
    backend = oracle_vectors.backend
    unit_ids = oracle_vectors.unit_ids
    seeds = unit_ids
    if resume:
        async with backend.acquire() as conn:
            seeds = await get_memories().document_unit_ids(
                conn=conn, fq_table=str, bank_id="bank-1", document_id="doc-1"
            )
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(get_memories(), "compute_semantic_links_ann", search)
    await _run_final_semantic_ann(backend, "bank-1", seeds, threshold=0.8, log_buffer=[])

    search.assert_awaited_once()
    assert seeds == unit_ids
    assert search.await_args.kwargs["unit_ids"] == [unit_ids[0]]
    (vector,) = search.await_args.kwargs["embeddings"]
    np.testing.assert_allclose(vector, EXPECTED)


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 1, 20, 21])
async def test_final_semantic_pass_keeps_the_best_other_units(monkeypatch, oracle_vectors: OracleRows, count):
    seed = oracle_vectors.unit_ids[0]
    neighbors = [(seed, str(uuid.uuid4()), "semantic", 0.81 + i / 200, None) for i in range(count)]
    # The probe may omit its own seed, or include it at any position.
    hits = neighbors if count == 21 else [*neighbors, (seed, seed, "semantic", 1.0, None)]
    search = AsyncMock(side_effect=lambda **kwargs: hits[: kwargs["top_k"]])
    insert = AsyncMock()
    monkeypatch.setattr(get_memories(), "compute_semantic_links_ann", search)
    monkeypatch.setattr(get_memories(), "insert_links", insert)

    logs = []
    await _run_final_semantic_ann(oracle_vectors.backend, "bank-1", [seed], threshold=0.8, log_buffer=logs)

    expected = neighbors[-20:]
    if expected:
        insert.assert_awaited_once()
        assert sorted(insert.await_args.kwargs["links"]) == sorted(expected)
    else:
        insert.assert_not_awaited()
    assert logs[-1] == f"[streaming] Final ANN: {len(expected)} total semantic links"
