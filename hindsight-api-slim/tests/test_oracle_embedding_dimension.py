"""The Oracle schema follows the embedding model, and vectors of any model size are stored (#5412).

    ORACLE_TEST_DSN=oracle://system:oracle@localhost:1521/FREEPDB1 \
    uv run pytest tests/test_oracle_embedding_dimension.py -n0
"""

import os
import secrets
from array import array
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import urlparse

import pytest

oracledb = pytest.importorskip("oracledb")

from hindsight_api import MemoryEngine
from hindsight_api.config import clear_config_cache
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleBackend, _oracle_connect_params
from hindsight_api.engine.retain.orchestrator import _run_final_semantic_ann
from hindsight_api.engine.retain.types import embedding_to_pgvector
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


@pytest.fixture
def schema_url():
    """A migrated schema of its own: these tests replace its columns."""
    admin_url = os.environ["ORACLE_TEST_DSN"]
    tablespace = os.getenv("ORACLE_TEST_TABLESPACE", "USERS")
    owner, password = f"HS_{secrets.token_hex(5).upper()}", f"Hs9{secrets.token_hex(11)}"
    with oracledb.connect(**_oracle_connect_params(admin_url)) as admin:
        cursor = admin.cursor()
        cursor.execute(
            f'CREATE USER {owner} IDENTIFIED BY "{password}" '
            f"DEFAULT TABLESPACE {tablespace} QUOTA UNLIMITED ON {tablespace}"
        )
        cursor.execute(
            "GRANT CREATE SESSION, CREATE TABLE, CREATE SEQUENCE, CREATE VIEW, CREATE PROCEDURE, "
            f"CREATE TRIGGER, CREATE TYPE, CTXAPP TO {owner}"
        )
        parsed = urlparse(admin_url)
        url = parsed._replace(netloc=f"{owner}:{password}@{parsed.netloc.rpartition('@')[2]}").geturl()
        try:
            run_migrations(url)
            yield url
        finally:
            cursor.execute(f"DROP USER {owner} CASCADE")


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
        "ALTER TABLE memory_units DROP COLUMN embedding",
    ],
)
def test_interrupted_resize_is_finished_by_the_next_start(schema_url, interrupted_after):
    _run(schema_url, interrupted_after)
    ensure_embedding_dimension(schema_url, 768)
    _assert_resized(schema_url, 768)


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
    backend = OracleBackend()
    await backend.initialize(schema_url, min_size=1, max_size=1)
    try:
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
        engine = SimpleNamespace(_get_backend=AsyncMock(return_value=backend))
        found = await MemoryEngine._candidate_embeddings(engine, "b", unit_ids)
    finally:
        await backend.shutdown()
    assert found is not None and {k: v.tolist() for k, v in found.items()} == dict.fromkeys(unit_ids, vector.tolist())
    first, second = unit_ids
    assert {(first, second), (second, first)} <= {(str(r["from_unit_id"]), str(r["to_unit_id"])) for r in links}
