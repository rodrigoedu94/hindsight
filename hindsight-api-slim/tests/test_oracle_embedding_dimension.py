"""The Oracle schema follows the embedding model, and vectors of any model size are stored (#5412).

Set ORACLE_TEST_DSN to the administrator of a disposable database, then run
    uv run pytest tests/test_oracle_embedding_dimension.py -n0
"""

import os
import re
import secrets
import sys
from array import array
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from urllib.parse import urlparse

import pytest

oracledb = pytest.importorskip("oracledb")

from hindsight_api import MemoryEngine, RequestContext
from hindsight_api.config import clear_config_cache
from hindsight_api.engine.cross_encoder import RRFPassthroughCrossEncoder
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import _oracle_connect_params
from hindsight_api.engine.embeddings import Embeddings
from hindsight_api.engine.retain.orchestrator import _run_final_semantic_ann
from hindsight_api.engine.retain.types import embedding_to_pgvector
from hindsight_api.engine.task_backend import SyncTaskBackend
from hindsight_api.migrations import ensure_embedding_dimension, run_migrations, run_migrations_for_schemas

pytestmark = [
    pytest.mark.oracle,
    pytest.mark.memory_backend_incompatible,
    pytest.mark.skipif(not os.getenv("ORACLE_TEST_DSN"), reason="ORACLE_TEST_DSN not set"),
]

INSERT = (
    "INSERT INTO memory_units (id, bank_id, text, embedding, event_date, fact_type) "
    "VALUES (SYS_GUID(), 'b', 't', :1, SYSTIMESTAMP, 'world')"
)


@pytest.fixture(autouse=True)
def _oracle_config(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    clear_config_cache()
    yield
    clear_config_cache()


@contextmanager
def _migrated_schema(admin_url: str) -> Iterator[str]:
    """Always remove the test owner, including when the grant or migration fails."""
    tablespace = os.getenv("ORACLE_TEST_TABLESPACE", "USERS")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_$#]*", tablespace):
        raise ValueError("ORACLE_TEST_TABLESPACE must be a simple identifier")
    owner, password = f"HS_{secrets.token_hex(5).upper()}", f"Hs9{secrets.token_hex(11)}"
    if os.getenv("GITHUB_ACTIONS") == "true":
        print(f"::add-mask::{password}", file=sys.__stdout__, flush=True)
    with oracledb.connect(**_oracle_connect_params(admin_url)) as admin:
        cursor = admin.cursor()
        cursor.execute(
            f'CREATE USER {owner} IDENTIFIED BY "{password}" '
            f"DEFAULT TABLESPACE {tablespace} QUOTA UNLIMITED ON {tablespace}"
        )
        try:
            cursor.execute(
                "GRANT CREATE SESSION, CREATE TABLE, CREATE SEQUENCE, CREATE VIEW, CREATE PROCEDURE, "
                f"CREATE TRIGGER, CREATE TYPE, CTXAPP TO {owner}"
            )
            parsed = urlparse(admin_url)
            url = parsed._replace(netloc=f"{owner}:{password}@{parsed.netloc.rpartition('@')[2]}").geturl()
            run_migrations(url)
            yield url
        finally:
            cursor.execute(f"DROP USER {owner} CASCADE")


@pytest.fixture
def schema_url():
    with _migrated_schema(os.environ["ORACLE_TEST_DSN"]) as url:
        yield url


def _run(url: str, *statements: str, binds: list | None = None) -> None:
    with oracledb.connect(**_oracle_connect_params(url)) as conn:
        for statement in statements:
            conn.cursor().execute(statement, binds or [])
        conn.commit()


def _state(url: str) -> tuple[dict[str, str], list[str]]:
    with oracledb.connect(**_oracle_connect_params(url)) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT table_name, vector_info FROM user_tab_columns WHERE column_name = 'EMBEDDING'")
        columns = {table: info.split(",")[0] for table, info in cursor}
        cursor.execute("SELECT index_name FROM user_indexes WHERE index_type = 'VECTOR' AND status = 'VALID'")
        return columns, [name for (name,) in cursor]


def _assert_resized(url: str, dimension: int) -> None:
    columns, indexes = _state(url)
    assert columns == {"MEMORY_UNITS": f"VECTOR({dimension}", "MENTAL_MODELS": f"VECTOR({dimension}"}
    assert indexes == ["IDX_MU_EMBEDDING_HNSW"]
    _run(url, INSERT, binds=[array("f", [0.5] * dimension)])


def test_empty_schema_is_resized_by_concurrent_processes(schema_url):
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda _: ensure_embedding_dimension(schema_url, 768), range(3)))
    _assert_resized(schema_url, 768)


@pytest.mark.parametrize("explicit_schema", [False, True])
def test_run_db_migration_command_resizes_the_columns(schema_url, explicit_schema):
    schema = urlparse(schema_url).username if explicit_schema else "public"
    run_migrations_for_schemas(schema_url, [schema], embedding_dimension=768)
    _assert_resized(schema_url, 768)


@pytest.mark.parametrize(
    "interrupted_after",
    [
        "ALTER TABLE memory_units ADD CONSTRAINT memory_units_embedding_resize CHECK (embedding IS NULL)",
        "ALTER TABLE memory_units ADD CONSTRAINT hs_resize_0123456789abcdefabcd CHECK (embedding IS NULL)",
        "ALTER TABLE memory_units DROP COLUMN embedding",
    ],
)
def test_interrupted_resize_is_finished_by_the_next_start(schema_url, interrupted_after):
    _run(schema_url, interrupted_after)
    ensure_embedding_dimension(schema_url, 768)
    _assert_resized(schema_url, 768)


@pytest.mark.parametrize("guard", ["memory_units_embedding_resize", "hs_resize_0123456789abcdefabcd"])
def test_reverting_the_model_after_a_guarded_resize_allows_writes(schema_url, guard):
    _run(schema_url, f"ALTER TABLE memory_units ADD CONSTRAINT {guard} CHECK (embedding IS NULL)")
    ensure_embedding_dimension(schema_url, 384)
    _assert_resized(schema_url, 384)


@pytest.mark.parametrize("index_created", [False, True])
@pytest.mark.parametrize("dimension", [768, 1536])
def test_interrupted_resize_after_add_uses_the_requested_model(schema_url, index_created, dimension):
    _run(
        schema_url,
        "ALTER TABLE memory_units DROP COLUMN embedding",
        "ALTER TABLE memory_units ADD (embedding VECTOR(768, FLOAT32) "
        "CONSTRAINT hs_reidx_0123456789abcdefabcd CHECK (embedding IS NULL))",
    )
    if index_created:
        from hindsight_api.alembic.versions.o1a2b3c4d5e6_oracle_baseline import _VECTOR_INDEX

        _run(schema_url, _VECTOR_INDEX)
    ensure_embedding_dimension(schema_url, dimension)
    ensure_embedding_dimension(schema_url, dimension)
    _assert_resized(schema_url, dimension)


def test_index_name_conflict_preserves_the_interrupted_state(schema_url):
    _run(
        schema_url,
        "ALTER TABLE memory_units DROP COLUMN embedding",
        "CREATE TABLE other_table (n NUMBER)",
        "CREATE INDEX idx_mu_embedding_hnsw ON other_table (n)",
    )
    before = _state(schema_url)
    with pytest.raises(RuntimeError, match="IDX_MU_EMBEDDING_HNSW.*OTHER_TABLE"):
        ensure_embedding_dimension(schema_url, 768)
    assert _state(schema_url) == before
    _run(schema_url, "DROP INDEX idx_mu_embedding_hnsw")
    ensure_embedding_dimension(schema_url, 768)
    _assert_resized(schema_url, 768)


def test_missing_index_alone_is_not_a_pending_resize(schema_url):
    _run(schema_url, "DROP INDEX idx_mu_embedding_hnsw")
    ensure_embedding_dimension(schema_url, 384)
    assert _state(schema_url)[1] == []
    _run(schema_url, INSERT, binds=[array("f", [0.5] * 384)])
    ensure_embedding_dimension(schema_url, 384)
    assert _state(schema_url)[1] == []


def test_custom_vector_index_survives_a_refused_resize(schema_url):
    _run(
        schema_url,
        "DROP INDEX idx_mu_embedding_hnsw",
        "CREATE VECTOR INDEX custom_vec ON memory_units(embedding) ORGANIZATION NEIGHBOR PARTITIONS DISTANCE COSINE",
    )
    before = _state(schema_url)
    with pytest.raises(RuntimeError, match="CUSTOM_VEC"):
        ensure_embedding_dimension(schema_url, 768)
    assert _state(schema_url) == before


def test_resize_preserves_an_unrelated_constraint_with_the_legacy_name(schema_url):
    _run(schema_url, "ALTER TABLE memory_units ADD CONSTRAINT memory_units_embedding_resize CHECK (text IS NOT NULL)")
    ensure_embedding_dimension(schema_url, 384)
    with oracledb.connect(**_oracle_connect_params(schema_url)) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM user_constraints WHERE constraint_name = 'MEMORY_UNITS_EMBEDDING_RESIZE'")
        assert cursor.fetchone() is not None
    _assert_resized(schema_url, 384)


def test_resize_requires_a_lockable_migration_revision(schema_url):
    _run(schema_url, "DELETE FROM alembic_version")
    before = _state(schema_url)
    with pytest.raises(RuntimeError, match="alembic_version"):
        ensure_embedding_dimension(schema_url, 768)
    assert _state(schema_url) == before


def test_stored_embeddings_of_another_dimension_stop_the_start(schema_url):
    _run(schema_url, INSERT, binds=[array("f", [0.5] * 384)])
    before = _state(schema_url)
    ensure_embedding_dimension(schema_url, 384)
    with pytest.raises(RuntimeError, match="Cannot change embedding dimension from 384 to 768"):
        ensure_embedding_dimension(schema_url, 768)
    assert _state(schema_url) == before


def test_flexible_column_is_checked_against_its_rows(schema_url):
    _run(
        schema_url,
        "ALTER TABLE memory_units DROP COLUMN embedding",
        "ALTER TABLE memory_units ADD (embedding VECTOR(*, FLOAT32))",
    )
    _run(schema_url, INSERT, binds=[array("f", [0.5] * 384)])
    ensure_embedding_dimension(schema_url, 384)
    assert _state(schema_url)[0]["MEMORY_UNITS"] == "VECTOR(*"
    with pytest.raises(RuntimeError, match="from 384 to 768"):
        ensure_embedding_dimension(schema_url, 768)


async def test_embedding_longer_than_a_text_bind_is_stored_and_read_back(schema_url):
    ensure_embedding_dimension(schema_url, 3072)
    vector = array("f", [(i + 1) / 7e4 for i in range(3072)])
    literal = embedding_to_pgvector(vector)
    assert len(literal) > 32767
    now = datetime.now(timezone.utc)
    async with _vector_engine(schema_url, 3072) as engine:
        backend = await engine._get_backend()
        async with backend.acquire() as conn:
            unit_ids = await OracleOps().insert_facts_batch(
                conn,
                bank_id="b",
                fact_texts=["t"] * 2,
                embeddings=[literal] * 2,
                event_dates=[now] * 2,
                occurred_starts=[None] * 2,
                occurred_ends=[None] * 2,
                mentioned_ats=[now] * 2,
                contexts=["c"] * 2,
                fact_types=["world"] * 2,
                metadata_jsons=["{}"] * 2,
                chunk_ids=[None] * 2,
                document_ids=[None] * 2,
                tags_list=["[]"] * 2,
                observation_scopes_list=[None] * 2,
                text_signals_list=[None] * 2,
                attachment_ids_list=[None] * 2,
            )
        # Retain's last step links the alike facts, and recall's dedup compares them.
        await _run_final_semantic_ann(backend, "b", unit_ids, threshold=0.9, log_buffer=[])
        async with backend.acquire() as conn:
            links = await conn.fetch("SELECT from_unit_id, to_unit_id FROM memory_links WHERE link_type = 'semantic'")
        found = await engine._candidate_embeddings("b", unit_ids)
    assert found is not None and {k: v.tolist() for k, v in found.items()} == dict.fromkeys(unit_ids, vector.tolist())
    first, second = unit_ids
    assert {(first, second), (second, first)} <= {(str(r["from_unit_id"]), str(r["to_unit_id"])) for r in links}


class _LongEmbeddings(Embeddings):
    provider_name = "test"

    def __init__(self, dimension: int):
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    async def initialize(self) -> None:
        pass

    async def encode(self, texts: list[str]) -> list[list[float]]:
        vector = [(i + 1) * 1.12345678912345e-8 for i in range(self.dimension)]
        # An edit flips the direction, so a stale embedding scores poorly even on a keyword match.
        return [[-v for v in vector] if "updated" in text else vector for text in texts]


@asynccontextmanager
async def _vector_engine(url: str, dimension: int) -> AsyncIterator[MemoryEngine]:
    embeddings = _LongEmbeddings(dimension)
    assert len(str((await embeddings.encode(["probe"]))[0])) > 32767
    engine = MemoryEngine(
        db_url=url,
        memory_llm_provider="mock",
        memory_llm_api_key="",
        memory_llm_model="mock",
        embeddings=embeddings,
        cross_encoder=RRFPassthroughCrossEncoder(),
        pool_min_size=1,
        pool_max_size=4,
        run_migrations=False,
        task_backend=SyncTaskBackend(),
        skip_llm_verification=True,
    )
    try:
        await engine.initialize()
        yield engine
    finally:
        await engine.close()


async def _check_model_vectors(url: str, dimension: int) -> None:
    context = RequestContext()
    async with _vector_engine(url, dimension) as engine:
        model = await engine.create_mental_model(
            "team", "Team", "Who writes the code?", "Alice builds the backend.", request_context=context
        )

        async def check_search(query: str) -> None:
            results = await engine.search_mental_models("team", query, request_context=context)
            assert [row["id"] for row in results] == [model["id"]]
            assert results[0]["scores"]["semantic"] > 0.99

        await check_search("quasar")
        await engine.update_mental_model(
            "team", model["id"], content="Bob updated the backend.", request_context=context
        )
        await check_search("updated quasar")
        await engine.retain_async(bank_id="team", content="Alice writes Python code.", request_context=context)
        refreshed = await engine.refresh_mental_model("team", model["id"], request_context=context)
        assert refreshed and refreshed["last_refreshed_at"]
        await check_search("quasar")


async def test_long_mental_model_vectors_follow_create_edit_and_refresh(schema_url):
    ensure_embedding_dimension(schema_url, 3072)
    await _check_model_vectors(schema_url, 3072)
