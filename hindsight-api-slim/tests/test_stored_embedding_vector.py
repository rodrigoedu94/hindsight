"""Recall dedup reads stored embeddings back from either backend (Notion: Caderno de Memórias em AI §4).

Postgres returns pgvector text; Oracle's rewriter drops ``embedding::text`` and python-oracledb hands
the VECTOR column back as an ``array.array``. Parsing the latter as text raised, so dedup's cosine
pre-filter was silently off on Oracle.
"""

import array
import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from hindsight_api.engine import memory_engine
from hindsight_api.engine.db import oracle
from hindsight_api.engine.db.oracle import OracleConnection
from hindsight_api.engine.memories import get_memories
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


def _oracle_rows(monkeypatch, *vectors):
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
    return backend, [str(key) for key in ids]


@pytest.fixture
def oracle_vectors(monkeypatch):
    return _oracle_rows(monkeypatch, array.array("f", EXPECTED), None)


@pytest.mark.asyncio
async def test_recall_finds_only_the_alike_pair_in_reranked_oracle_rows(monkeypatch):
    near = array.array("f", [1, 0])
    backend, ids = _oracle_rows(monkeypatch, near, array.array("f", [0, 1]), near, None)
    engine = MagicMock()
    engine._get_backend = AsyncMock(return_value=backend)
    vectors = asyncio.create_task(memory_engine.MemoryEngine._candidate_embeddings(engine, "bank-1", ids))
    options = DecisionRerankOptions(ids=ids, embeddings=vectors)

    pairs = await DecisionModelReranker._alike(options, [1, 2, 3, 0], [1.0, 0.9, 0.8, 0.7])

    assert pairs == {frozenset((1, 3))}


@pytest.mark.asyncio
async def test_candidate_embeddings_returns_vectors_for_oracle_rows(oracle_vectors):
    backend, unit_ids = oracle_vectors
    engine = MagicMock()
    engine._get_backend = AsyncMock(return_value=backend)

    vectors = await memory_engine.MemoryEngine._candidate_embeddings(engine, "bank-1", unit_ids)

    assert vectors is not None and set(vectors) == {unit_ids[0]}
    np.testing.assert_allclose(vectors[unit_ids[0]], EXPECTED)


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True], ids=["streaming", "facts-committed"])
async def test_final_semantic_search_receives_the_stored_oracle_vector(monkeypatch, oracle_vectors, resume):
    backend, unit_ids = oracle_vectors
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
async def test_final_semantic_pass_keeps_the_best_other_units(monkeypatch, oracle_vectors, count):
    backend, (seed, _) = oracle_vectors
    neighbors = [(seed, str(uuid.uuid4()), "semantic", 0.81 + i / 200, None) for i in range(count)]
    # The probe may omit its own seed, or include it at any position.
    hits = neighbors if count == 21 else [*neighbors, (seed, seed, "semantic", 1.0, None)]
    search = AsyncMock(side_effect=lambda **kwargs: hits[: kwargs["top_k"]])
    insert = AsyncMock()
    monkeypatch.setattr(get_memories(), "compute_semantic_links_ann", search)
    monkeypatch.setattr(get_memories(), "insert_links", insert)

    logs = []
    await _run_final_semantic_ann(backend, "bank-1", [seed], threshold=0.8, log_buffer=logs)

    expected = neighbors[-20:]
    if expected:
        insert.assert_awaited_once()
        assert sorted(insert.await_args.kwargs["links"]) == sorted(expected)
    else:
        insert.assert_not_awaited()
    assert logs[-1] == f"[streaming] Final ANN: {len(expected)} total semantic links"
