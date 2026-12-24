"""Reproduction of the three gaps described in issue #5412, against a real Oracle database.

Every test states the behaviour a deployment needs, so a failure on the official code is the
reproduction and a pass means the claim does not hold for that database.

    uv run pytest tests/test_oracle_vector_5412_repro.py -n0

The admin user only creates and drops disposable schemas.
"""

import array
import importlib
import os
import random
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from urllib.parse import urlparse as urlparse

import numpy as np
import pytest

from hindsight_api import MemoryEngine, RequestContext
from hindsight_api.config import clear_config_cache
from hindsight_api.engine.cross_encoder import RRFPassthroughCrossEncoder
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleBackend, _oracle_connect_params, _rewrite_pg_to_oracle
from hindsight_api.engine.embeddings import Embeddings
from hindsight_api.engine.retain.orchestrator import _run_final_semantic_ann
from hindsight_api.engine.retain.types import embedding_to_pgvector, pack_embedding
from hindsight_api.engine.sql.oracle import OracleDialect
from hindsight_api.engine.task_backend import SyncTaskBackend
from tests import test_oracle_http_integration as http_tests
from tests import test_oracle_integration as engine_tests
from tests.test_oracle_embedding_dimension import _check_model_vectors, _migrated_schema
from tests.test_oracle_http_integration import api_client as api_client

oracledb = pytest.importorskip("oracledb")

ADMIN_DSN = os.getenv("ORACLE_ADMIN_DSN", "")
SCHEMA_DIMENSION = 384
OTHER_DIMENSION = 768
TOP_K = 20

pytestmark = [
    pytest.mark.oracle,
    pytest.mark.memory_backend_incompatible,
    pytest.mark.skipif(not ADMIN_DSN, reason="ORACLE_ADMIN_DSN not set"),
]


@contextmanager
def _connect(url: str):
    conn = oracledb.connect(**_oracle_connect_params(url))
    try:
        yield conn
    finally:
        conn.close()


def _disposable_schema():
    return _migrated_schema(ADMIN_DSN)


@pytest.fixture(autouse=True)
def _oracle_config(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    clear_config_cache()
    yield
    clear_config_cache()


@pytest.fixture(scope="module")
def shared_url():
    with _disposable_schema() as url:
        yield url


@pytest.fixture
def schema_url():
    with _disposable_schema() as url:
        yield url


@asynccontextmanager
async def _backend(url: str):
    backend = OracleBackend()
    await backend.initialize(url, min_size=1, max_size=2)
    try:
        yield backend
    finally:
        await backend.shutdown()


@pytest.fixture
async def backend(shared_url):
    async with _backend(shared_url) as backend:
        yield backend


def _vector(rng: random.Random, dimension: int) -> list[float]:
    """Unit length, as embedding models return: str() takes about 22 bytes per dimension."""
    raw = [rng.gauss(0.0, 1.0) for _ in range(dimension)]
    norm = sum(x * x for x in raw) ** 0.5
    return [x / norm for x in raw]


# --- 1. Embedding binds -------------------------------------------------------------------------
# The engine passes embeddings as text. Single statements get str() of a list of floats, about 22 bytes
# per dimension; retain, the only executemany, gets embedding_to_pgvector(), about 14.


@pytest.fixture(params=[384, 1536, 3072])
def scratch(request, shared_url):
    name = f"T_{uuid.uuid4().hex[:8].upper()}"
    with _connect(shared_url) as db:
        db.cursor().execute(f"CREATE TABLE {name} (id NUMBER PRIMARY KEY, embedding VECTOR({request.param}, FLOAT32))")
        yield name, request.param
        db.cursor().execute(f"DROP TABLE {name} PURGE")


def _stored(shared_url: str, table: str) -> dict[int, np.ndarray]:
    with _connect(shared_url) as db:
        cursor = db.cursor()
        cursor.execute(f"SELECT id, embedding FROM {table}")
        return {row[0]: np.array(row[1], dtype=np.float32) for row in cursor}


@pytest.mark.parametrize("statement", ["insert", "update", "merge"])
async def test_embedding_is_written(backend, scratch, shared_url, statement):
    table, dimension = scratch
    rng = random.Random(1)
    first = _vector(rng, dimension)
    # The commit comes with the release of the connection.
    async with backend.acquire() as conn:
        if statement == "insert":
            await conn.execute(f"INSERT INTO {table} (id, embedding) VALUES ($1, $2)", 1, str(first))
        elif statement == "update":
            await conn.execute(f"INSERT INTO {table} (id) VALUES ($1)", 1)
            await conn.execute(f"UPDATE {table} SET embedding = $1 WHERE id = $2", str(first), 1)
        else:
            # The upsert the engine writes; the adapter turns ON CONFLICT into MERGE.
            await conn.execute(
                f"INSERT INTO {table} (id, embedding) VALUES ($1, $2) "
                "ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding",
                1,
                str(first),
            )
    stored = _stored(shared_url, table)
    np.testing.assert_array_equal(stored[1], np.array(first, dtype=np.float32))


@pytest.mark.parametrize("dimension", [384, 1536, 2560, 3072])
async def test_retain_batch_is_written(schema_url, dimension):
    """OracleOps.insert_facts_batch is how retain stores facts, with the literal retain sends."""
    with _connect(schema_url) as db:
        # What an operator does by hand today for a model that is not 384-dimensional.
        cursor = db.cursor()
        cursor.execute("DROP INDEX idx_mu_embedding_hnsw")
        cursor.execute("ALTER TABLE memory_units DROP COLUMN embedding")
        cursor.execute(f"ALTER TABLE memory_units ADD (embedding VECTOR({dimension}, FLOAT32))")
    vector, now = _vector(random.Random(4), dimension), datetime.now(timezone.utc)
    async with _backend(schema_url) as backend, backend.acquire() as conn:
        await OracleOps().insert_facts_batch(
            conn,
            bank_id="bank-0",
            fact_texts=["Alice works in Paris"],
            embeddings=[embedding_to_pgvector(pack_embedding(vector))],
            event_dates=[now],
            occurred_starts=[None],
            occurred_ends=[None],
            mentioned_ats=[now],
            contexts=["test"],
            fact_types=["world"],
            metadata_jsons=["{}"],
            chunk_ids=[None],
            document_ids=[None],
            tags_list=["[]"],
            observation_scopes_list=[None],
            text_signals_list=[None],
            attachment_ids_list=[None],
        )
    (stored,) = _stored(schema_url, "memory_units").values()
    np.testing.assert_array_equal(stored, np.array(vector, dtype=np.float32))


@pytest.mark.parametrize(
    "distance",
    [
        pytest.param("embedding <=> $1::vector", id="operator"),
        pytest.param("VECTOR_DISTANCE(embedding, $1, COSINE)", id="recall"),
        pytest.param("VECTOR_DISTANCE(embedding, TO_VECTOR($1), COSINE)", id="links"),
    ],
)
async def test_embedding_is_searched(backend, scratch, shared_url, distance):
    table, dimension = scratch
    rng = random.Random(2)
    vectors = {i: _vector(rng, dimension) for i in (1, 2, 3)}
    with _connect(shared_url) as db:
        db.cursor().executemany(
            f"INSERT INTO {table} VALUES (:1, :2)", [(i, array.array("f", v)) for i, v in vectors.items()]
        )
        db.commit()
    async with backend.acquire() as conn:
        rows = await conn.fetch(f"SELECT id FROM {table} ORDER BY {distance} LIMIT 1", str(vectors[2]))
    assert [row["id"] for row in rows] == [2]


# --- 2. Exactness of the row limit --------------------------------------------------------------
# memory_units has one global IVF index and every search filters by bank.

BANKS = 8
ROWS_PER_BANK = 2000


@pytest.fixture(scope="module", params=["index-from-migration", "index-rebuilt-on-data"])
def bank(request):
    """(url, bank vectors by id, query). The rebuilt index is what a populated deployment has."""
    with _disposable_schema() as url:
        rng = np.random.default_rng(7)
        vectors: dict[str, np.ndarray] = {}
        rows = []
        for n in range(BANKS * ROWS_PER_BANK):
            unit, vector = uuid.uuid4(), rng.uniform(-1.0, 1.0, SCHEMA_DIMENSION).astype(np.float32)
            name = f"bank-{n % BANKS}"
            if name == "bank-0":
                vectors[unit.hex] = vector
            rows.append((unit.bytes, name, f"fact {n}", array.array("f", vector), datetime.now(timezone.utc)))
        with _connect(url) as db:
            cursor = db.cursor()
            cursor.executemany(
                "INSERT INTO memory_units (id, bank_id, text, embedding, event_date, fact_type) "
                "VALUES (:1, :2, :3, :4, :5, 'world')",
                rows,
            )
            db.commit()
            if request.param == "index-rebuilt-on-data":
                baseline = importlib.import_module("hindsight_api.alembic.versions.o1a2b3c4d5e6_oracle_baseline")
                cursor.execute("DROP INDEX idx_mu_embedding_hnsw")
                cursor.execute(baseline._VECTOR_INDEX)
            cursor.callproc("DBMS_STATS.GATHER_TABLE_STATS", [None, "MEMORY_UNITS"])
        yield url, vectors, rng.uniform(-1.0, 1.0, SCHEMA_DIMENSION).astype(np.float32)


def _semantic_sql(shape: str) -> str:
    if shape == "rewritten-limit":
        # As in the temporal arm: PostgreSQL text, translated by the adapter.
        return (
            "SELECT id, 1 - (embedding <=> $1::vector) AS similarity FROM memory_units "
            "WHERE bank_id = $2 AND fact_type = 'world' AND embedding IS NOT NULL "
            f"ORDER BY embedding <=> $1::vector LIMIT {TOP_K}"
        )
    types = ["world"] if shape == "one-fact-type" else ["world", "experience"]
    arms = OracleDialect().build_semantic_arms(
        table="memory_units",
        cols="id, fact_type",
        fact_types=types,
        embedding_param="$1",
        bank_id_param="$2",
        fetch_limit=TOP_K,
        min_similarity=-1.0,
    )
    return "\nUNION ALL\n".join(arms)


def _plan(url: str, sql: str, query: np.ndarray) -> tuple[str, bool]:
    with _connect(url) as db:
        cursor = db.cursor()
        cursor.execute("EXPLAIN PLAN FOR " + sql, {"1": array.array("f", query), "2": "bank-0"})
        cursor.execute("SELECT plan_table_output FROM TABLE(DBMS_XPLAN.DISPLAY(NULL, NULL, 'BASIC'))")
        plan = "\n".join(row[0] for row in cursor)
    return plan, "VECTOR$" in plan or "VECTOR INDEX" in plan


def test_control_approx_reads_the_index(bank):
    """Without this the exactness test proves nothing: the index must be one the optimizer would use."""
    url, _, query = bank
    base = (
        "SELECT id FROM memory_units WHERE bank_id = :2 AND embedding IS NOT NULL "
        "ORDER BY VECTOR_DISTANCE(embedding, :1, COSINE) FETCH {} 20 ROWS ONLY"
    )
    used = {mode: _plan(url, base.format(mode), query)[1] for mode in ("APPROX FIRST", "FIRST", "EXACT FIRST")}
    print(f"REPRO index used by row limit: {used}")
    assert used["APPROX FIRST"]
    assert not used["EXACT FIRST"]


@pytest.mark.parametrize("shape", ["one-fact-type", "two-fact-types", "rewritten-limit"])
async def test_search_returns_the_true_top_k(bank, shape, record_property):
    url, vectors, query = bank
    ids = list(vectors)
    matrix = np.stack([vectors[i] for i in ids])
    similarity = (matrix @ query) / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))
    expected = {ids[i] for i in np.argsort(-similarity)[:TOP_K]}

    sql = _semantic_sql(shape)
    text = str([float(x) for x in query])
    backend = OracleBackend()
    await backend.initialize(url, min_size=1, max_size=1)
    try:
        async with backend.acquire() as connection:
            rows = await connection.fetch(sql, text, "bank-0")
    finally:
        await backend.shutdown()
    found = {uuid.UUID(str(row["id"])).hex for row in rows}

    plan, uses_index = _plan(url, _rewrite_pg_to_oracle(sql)[0], query)
    recall = len(found & expected) / TOP_K
    print(f"REPRO shape={shape} rows={len(rows)} recall@{TOP_K}={recall:.2f} vector_index={uses_index}")
    assert found == expected, f"recall@{TOP_K}={recall:.2f}, rows={len(rows)}, vector index used={uses_index}\n{plan}"


# --- 3. Embedding dimension at startup ----------------------------------------------------------


class _FakeEmbeddings(Embeddings):
    def __init__(self, dimension: int):
        self._dimension = dimension

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def dimension(self) -> int:
        return self._dimension

    async def initialize(self) -> None:
        pass

    async def encode(self, texts: list[str]) -> list[list[float]]:
        return [_vector(random.Random(text), self._dimension) for text in texts]


async def _boot(url: str, dimension: int, *, run_migrations: bool) -> MemoryEngine:
    engine = MemoryEngine(
        db_url=url,
        memory_llm_provider="mock",
        memory_llm_api_key="mock",
        memory_llm_model="mock",
        embeddings=_FakeEmbeddings(dimension),
        cross_encoder=RRFPassthroughCrossEncoder(),
        pool_min_size=1,
        pool_max_size=4,
        run_migrations=run_migrations,
        task_backend=SyncTaskBackend(),
        skip_llm_verification=True,
    )
    await engine.initialize()
    return engine


@pytest.fixture
async def oracle_memory(schema_url):
    engine = await _boot(schema_url, SCHEMA_DIMENSION, run_migrations=False)
    try:
        yield engine
    finally:
        await engine.close()


async def test_http_lifecycle_with_evidence(api_client):
    await http_tests.TestOracleEndToEnd().test_full_lifecycle(api_client)


async def test_budgeted_search_returns_unique_facts(oracle_memory, request_context):
    await engine_tests.TestSearchRetrieval().test_search_with_limit(oracle_memory, request_context)


async def test_final_pass_links_only_distinct_neighbors(oracle_memory, request_context):
    backend = await oracle_memory._get_backend()
    bank = f"links-{uuid.uuid4().hex}"
    keys = [str(uuid.uuid4()) for _ in range(3)]
    vectors = ([1.0, 0.0], [0.0, 1.0], [0.99, 0.01])
    await oracle_memory.ensure_bank_profile(bank_id=bank, request_context=request_context)
    async with backend.transaction() as conn:
        for key, vector in zip(keys, vectors, strict=True):
            await conn.execute(
                "INSERT INTO memory_units (id, bank_id, text, embedding, event_date, fact_type) "
                "VALUES ($1, $2, $3, $4::vector, CURRENT_TIMESTAMP, 'world')",
                uuid.UUID(key),
                bank,
                "synthetic neighbor",
                embedding_to_pgvector(vector + [0.0] * (SCHEMA_DIMENSION - 2)),
            )

    logs = []
    await _run_final_semantic_ann(backend, bank, keys, threshold=0.9, log_buffer=logs)
    async with backend.acquire() as conn:
        rows = await conn.fetch(
            "SELECT from_unit_id, to_unit_id FROM memory_links WHERE bank_id = $1 AND link_type = 'semantic'", bank
        )
    pairs = {(str(row["from_unit_id"]), str(row["to_unit_id"])) for row in rows}
    assert {(keys[0], keys[2]), (keys[2], keys[0])} <= pairs, logs
    assert len(pairs) == 2, "A committed seed counted itself or an unrelated unit as a neighbor"


async def test_model_vectors_without_automatic_migrations(schema_url):
    # Isolate driver binds from the official release's lack of dimension reconciliation.
    with _connect(schema_url) as db:
        cursor = db.cursor()
        cursor.execute("DROP INDEX idx_mu_embedding_hnsw")
        for table in ("memory_units", "mental_models"):
            cursor.execute(f"ALTER TABLE {table} DROP COLUMN embedding")
            cursor.execute(f"ALTER TABLE {table} ADD (embedding VECTOR(3072, FLOAT32))")
    await _check_model_vectors(schema_url, 3072)


def _column(url: str) -> str:
    with _connect(url) as db:
        cursor = db.cursor()
        cursor.execute(
            "SELECT vector_info FROM user_tab_columns WHERE table_name = 'MEMORY_UNITS' AND column_name = 'EMBEDDING'"
        )
        return cursor.fetchone()[0]


def _seed(url: str) -> None:
    with _connect(url) as db:
        db.cursor().execute("INSERT INTO banks (bank_id, name) VALUES ('bank-0', 'bank-0')")
        db.cursor().execute(
            "INSERT INTO memory_units (id, bank_id, text, embedding, event_date, fact_type) "
            "VALUES (:1, 'bank-0', 'Alice works in Paris', :2, SYSTIMESTAMP, 'world')",
            [uuid.uuid4().bytes, array.array("f", _vector(random.Random(3), SCHEMA_DIMENSION))],
        )
        db.commit()


async def test_boot_with_the_schema_dimension_still_works(schema_url):
    _seed(schema_url)
    engine = await _boot(schema_url, SCHEMA_DIMENSION, run_migrations=True)
    try:
        result = await engine.recall_async("bank-0", "Alice", request_context=RequestContext(), fact_type=["world"])
        assert [fact.text for fact in result.results] == ["Alice works in Paris"]
    finally:
        await engine.close()


async def test_boot_resizes_an_empty_schema_to_the_model(schema_url):
    engine = await _boot(schema_url, OTHER_DIMENSION, run_migrations=True)
    await engine.close()
    assert _column(schema_url).startswith(f"VECTOR({OTHER_DIMENSION},")


async def test_boot_refuses_a_model_that_does_not_match_stored_embeddings(schema_url):
    _seed(schema_url)
    engine = None
    try:
        with pytest.raises(RuntimeError, match="dimension"):
            engine = await _boot(schema_url, OTHER_DIMENSION, run_migrations=True)
    finally:
        if engine is not None:
            await engine.close()


async def test_recall_after_a_model_change_is_not_silent(schema_url):
    """#5412 says recall "degrades without an error". This records what really happens."""
    _seed(schema_url)
    engine = await _boot(schema_url, OTHER_DIMENSION, run_migrations=False)
    try:
        with pytest.raises(Exception) as raised:
            result = await engine.recall_async("bank-0", "Alice", request_context=RequestContext(), fact_type=["world"])
            print(f"REPRO recall returned {len(result.results)} result(s) without an error")
        # The engine wraps the database error, so its code is in the chain and not in the message.
        errors, error = [], raised.value
        while error is not None:
            errors.append(f"{type(error).__name__}: {error}")
            error = error.__cause__ or error.__context__
        chain = " <- ".join(errors)
        print(f"REPRO recall raised {chain[:600]}")
        assert "ORA-51808" in chain
    finally:
        await engine.close()
