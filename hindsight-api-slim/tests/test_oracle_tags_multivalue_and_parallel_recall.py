"""Unit tests for tags indexing (#7408 / Oracle MULTIVALUE) and Oracle parallel single-pass recall."""

from __future__ import annotations

import asyncio
import importlib.util
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from hindsight_api.engine.db._oracle_helpers import OracleScalarVarchar, expand_tag_array_predicates
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleConnection, OracleLiteralStr, _rewrite_pg_to_oracle_cached
from hindsight_api.engine.memories.ora.counts import observation_scope_counts
from hindsight_api.engine.memories.ora.recall import (
    OracleParallelRecallRequest,
    OracleTemporalPoolSpec,
    build_oracle_temporal_pool_sql,
    retrieve_recall_arms_parallel_ora,
)
from hindsight_api.engine.memories.pg.recall import retrieve_temporal_combined_sql
from hindsight_api.engine.memories.postgres import PostgresMemories
from hindsight_api.engine.sql.oracle import OracleDialect

_MIGRATION_PATH = (
    Path(__file__).resolve().parent.parent
    / "hindsight_api"
    / "alembic"
    / "versions"
    / "d8e9f0a1b2c3_add_tags_indexes_documents_and_oracle_multivalue.py"
)


def _load_tags_migration():
    spec = importlib.util.spec_from_file_location("tags_multivalue_migration", _MIGRATION_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tags_migration_pg_upgrade_and_downgrade_use_autocommit_concurrently() -> None:
    """Upstream #7408: PostgreSQL creates/drops idx_documents_tags CONCURRENTLY inside autocommit_block."""
    mod = _load_tags_migration()
    executed: list[str] = []
    in_autocommit: list[bool] = []
    active_autocommit = False

    class _FakeContext:
        def autocommit_block(self):
            @contextmanager
            def _cm():
                nonlocal active_autocommit
                active_autocommit = True
                try:
                    yield
                finally:
                    active_autocommit = False

            return _cm()

    def _record_execute(sql: str) -> None:
        executed.append(sql)
        in_autocommit.append(active_autocommit)

    fake_bind = SimpleNamespace(execute=lambda *_a, **_kw: SimpleNamespace(scalar=lambda: False))
    fake_cfg = SimpleNamespace(get_main_option=lambda _k: "tenant_a")
    with (
        patch.object(mod, "context", SimpleNamespace(config=fake_cfg)),
        patch.object(
            mod,
            "op",
            SimpleNamespace(get_bind=lambda: fake_bind, get_context=lambda: _FakeContext(), execute=_record_execute),
        ),
    ):
        mod._pg_upgrade()
        mod._pg_downgrade()

    assert in_autocommit == [True, True]
    assert (
        'CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_documents_tags ON "tenant_a".documents USING gin (tags)'
        in executed[0]
    )
    assert 'DROP INDEX CONCURRENTLY IF EXISTS "tenant_a".idx_documents_tags' in executed[1]


def test_tags_migration_pg_upgrade_drops_leftover_invalid_index() -> None:
    """Interrupted CONCURRENTLY build leaving an INVALID index is dropped before recreate."""
    mod = _load_tags_migration()
    executed: list[str] = []
    bind_queries: list[tuple[str, dict[str, Any]]] = []

    class _FakeContext:
        def autocommit_block(self):
            @contextmanager
            def _cm():
                yield

            return _cm()

    class _FakeBind:
        def execute(self, stmt: Any, params: dict[str, Any]) -> Any:
            bind_queries.append((str(stmt), params))
            return SimpleNamespace(scalar=lambda: True)

    fake_cfg = SimpleNamespace(get_main_option=lambda _k: "tenant_a")
    with (
        patch.object(mod, "context", SimpleNamespace(config=fake_cfg)),
        patch.object(
            mod,
            "op",
            SimpleNamespace(get_bind=lambda: _FakeBind(), get_context=lambda: _FakeContext(), execute=executed.append),
        ),
    ):
        mod._pg_upgrade()

    assert "NOT i.indisvalid" in bind_queries[0][0]
    assert bind_queries[0][1] == {"index_name": "idx_documents_tags", "target_schema": "tenant_a"}
    assert executed == [
        'DROP INDEX CONCURRENTLY IF EXISTS "tenant_a".idx_documents_tags',
        'CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_documents_tags ON "tenant_a".documents USING gin (tags)',
    ]


def test_tags_migration_oracle_upgrade_and_downgrade_are_idempotent() -> None:
    """Oracle upgrade batches CLOB->JSON conversion, builds MULTIVALUE indexes ONLINE, and downgrades cleanly."""
    mod = _load_tags_migration()
    up_sql: list[str] = []
    down_sql: list[str] = []

    fake_ctx = SimpleNamespace(as_sql=False)
    for fn, sink in ((mod._oracle_upgrade, up_sql), (mod._oracle_downgrade, down_sql)):
        fake_op = SimpleNamespace(
            get_context=lambda: fake_ctx, get_bind=lambda s=sink: SimpleNamespace(exec_driver_sql=s.append)
        )
        with patch.object(mod, "op", fake_op):
            fn()

    assert len(up_sql) == 5
    for idx, table in enumerate(("documents", "memory_units", "invalidated_memory_units")):
        stmt = up_sql[idx]
        assert "all_tab_columns" in stmt.lower()
        assert "user_tab_columns" not in stmt.lower()
        assert "SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')" in stmt
        assert f"ALTER TABLE {table} RENAME COLUMN tags_j TO tags" in stmt
        assert f"ALTER TABLE {table} RENAME COLUMN tags_c TO tags" in stmt
        assert f"ALTER TABLE {table} ADD (tags_j JSON)" in stmt
        assert f"ALTER TABLE {table} MODIFY (tags_j DEFAULT JSON('[]'))" in stmt
        assert f"ALTER TABLE {table} MODIFY (tags_j NOT NULL)" in stmt
        assert "IF SQLCODE != -1430 THEN RAISE; END IF;" in stmt
        assert "SQLCODE = -2296" in stmt
        assert "BULK COLLECT INTO" in stmt
        assert "FORALL i IN 1 .. v_rids.COUNT" in stmt
        assert f"UPDATE {table} SET tags_j = " in stmt
        assert "WHERE ROWID = v_rids(i) AND tags_j IS NULL;" in stmt
        assert f"BEFORE INSERT OR UPDATE ON {table}" in stmt
        assert "IF INSERTING OR UPDATING('TAGS') THEN" in stmt
        assert "COMMIT;" in stmt
        assert "ROWNUM <= 5000" in stmt
        assert "FORMAT JSON" not in stmt
        assert (
            "CASE WHEN tags IS NOT NULL AND DBMS_LOB.GETLENGTH(tags) > 0 "
            "AND tags IS JSON THEN JSON(tags) ELSE JSON('[]') END"
        ) in stmt
        expected_order = "ORDER BY id, bank_id" if table == "documents" else "ORDER BY id"
        assert expected_order in stmt

    assert "CREATE MULTIVALUE INDEX idx_docs_tags_mv ON documents d (d.tags.string()) ONLINE" in up_sql[3]
    assert "SQLCODE = -8108" in up_sql[3]
    assert "CREATE MULTIVALUE INDEX idx_docs_tags_mv ON documents d (d.tags.string())'" in up_sql[3]
    assert "SQLCODE = -955" in up_sql[3]
    assert "CREATE MULTIVALUE INDEX idx_mu_tags_mv ON memory_units m (m.tags.string()) LOCAL ONLINE" in up_sql[4]
    assert "SQLCODE = -8108" in up_sql[4]
    assert "CREATE MULTIVALUE INDEX idx_mu_tags_mv ON memory_units m (m.tags.string()) LOCAL'" in up_sql[4]

    assert len(down_sql) == 5
    assert "DROP INDEX idx_mu_tags_mv" in down_sql[0]
    assert "DROP INDEX idx_docs_tags_mv" in down_sql[1]
    assert "IF SQLCODE != -1418 THEN RAISE; END IF;" in down_sql[0]
    for idx, table in enumerate(("documents", "memory_units", "invalidated_memory_units"), start=2):
        stmt = down_sql[idx]
        assert "all_tab_columns" in stmt.lower()
        assert "user_tab_columns" not in stmt.lower()
        assert "SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')" in stmt
        assert f"ALTER TABLE {table} ADD (tags_c CLOB)" in stmt
        assert f"ALTER TABLE {table} MODIFY (tags_c DEFAULT '[]')" in stmt
        assert f"ALTER TABLE {table} MODIFY (tags_c NOT NULL)" in stmt
        assert f"ALTER TABLE {table} RENAME COLUMN tags_c TO tags" in stmt
        assert f"ALTER TABLE {table} RENAME COLUMN tags_j TO tags" in stmt
        assert "BULK COLLECT INTO" in stmt
        assert "FORALL i IN 1 .. v_rids.COUNT" in stmt
        assert "COMMIT;" in stmt
        assert "COALESCE(JSON_SERIALIZE(tags RETURNING CLOB), TO_CLOB('[]'))" in stmt


def _translate_pg_sql(sql: str) -> str:
    return _rewrite_pg_to_oracle_cached(sql, True).query


def test_expand_tag_array_predicates_emits_multivalue_json_exists_and_prunes_binds() -> None:
    """Overlap (&&) and contains (@>) rewrite to MULTIVALUE-friendly JSON_EXISTS without dangling binds."""
    overlap_sql = _translate_pg_sql("SELECT id FROM memory_units WHERE bank_id = $1 AND tags && $2::varchar[]")
    q_any, p_any = expand_tag_array_predicates(overlap_sql, {"1": "b1", "2": '["alpha", "beta", "alpha"]'})
    assert 'JSON_EXISTS(tags, \'$[*]?(@.string() in ($t0, $t1))\' PASSING :tag0_0 AS "t0", :tag0_1 AS "t1")' in q_any
    assert "2" not in p_any
    assert p_any == {"1": "b1", "tag0_0": "alpha", "tag0_1": "beta"}

    contains_sql = _translate_pg_sql("SELECT id FROM documents WHERE bank_id = $1 AND tags @> $2::varchar[]")
    q_all, p_all = expand_tag_array_predicates(contains_sql, {"1": "b1", "2": '["alpha", "beta"]'})
    assert "JSON_EXISTS(tags, '$[*]?(@.string() == $t0)' PASSING :tag0_0 AS \"t0\")" in q_all
    assert "JSON_EXISTS(tags, '$[*]?(@.string() == $t0)' PASSING :tag0_1 AS \"t0\")" in q_all
    assert " AND " in q_all
    assert "2" not in p_all
    assert p_all == {"1": "b1", "tag0_0": "alpha", "tag0_1": "beta"}


def test_expand_tag_array_predicates_handles_empty_and_large_lists_and_empty_eq() -> None:
    """Empty arrays fold to 1=0 / 1=1; >64 tags keep JSON_TABLE; empty-array eq uses JSON_VALUE($.size())."""
    overlap_sql = _translate_pg_sql("SELECT id FROM documents WHERE tags && $1::varchar[]")
    q_empty_any, p_empty_any = expand_tag_array_predicates(overlap_sql, {"1": "[]"})
    assert "1=0" in q_empty_any
    assert p_empty_any == {}

    contains_sql = _translate_pg_sql("SELECT id FROM documents WHERE tags @> $1::varchar[]")
    q_empty_all, p_empty_all = expand_tag_array_predicates(contains_sql, {"1": "[]"})
    assert "1=1" in q_empty_all
    assert p_empty_all == {}

    big_tags = "[" + ", ".join(f'"t{i}"' for i in range(65)) + "]"
    q_big, p_big = expand_tag_array_predicates(overlap_sql, {"1": big_tags})
    assert "JSON_TABLE" in q_big
    assert "VARCHAR2(4000)" in q_big
    assert p_big == {"1": big_tags}

    empty_eq_sql = _translate_pg_sql("SELECT id FROM memory_units WHERE tags = '{}'::varchar[]")
    assert "JSON_VALUE(tags, '$.size()' RETURNING NUMBER) = 0" in empty_eq_sql
    assert "DBMS_LOB.GETLENGTH" not in empty_eq_sql

    non_empty_sql = _translate_pg_sql("SELECT id FROM memory_units WHERE tags != '{}'::varchar[]")
    assert "NVL(JSON_VALUE(tags, '$.size()' RETURNING NUMBER), 0) > 0" in non_empty_sql
    assert "DBMS_LOB.GETLENGTH" not in non_empty_sql

    parts = OracleOps().build_tag_listing_parts("memory_units")
    assert "NVL(JSON_VALUE(mu.tags, '$.size()' RETURNING NUMBER), 0) > 0" in parts.non_empty_check
    assert "DBMS_LOB.GETLENGTH" not in parts.non_empty_check


@pytest.mark.asyncio
async def test_oracle_prepare_statement_integrates_multivalue_tag_expansion() -> None:
    """OracleConnection._prepare_statement applies tag expansion and drops unused JSON array binds."""
    oracledb = pytest.importorskip("oracledb")
    conn = OracleConnection(MagicMock())
    cursor = MagicMock()
    translated = _translate_pg_sql("SELECT id FROM documents WHERE bank_id = $1 AND tags && $2::varchar[]")
    sql, params = await conn._prepare_statement(
        cursor,
        translated,
        ("bank-1", ["env:prod", "team:core"]),
        None,
    )
    assert "JSON_EXISTS(tags, '$[*]?(@.string() in ($t0, $t1))'" in sql
    assert "2" not in params
    assert isinstance(params["tag0_0"], OracleScalarVarchar)
    assert params["tag0_0"] == "env:prod"
    assert params["tag0_1"] == "team:core"
    cursor.setinputsizes.assert_called_once_with(
        tag0_0=oracledb.DB_TYPE_VARCHAR,
        tag0_1=oracledb.DB_TYPE_VARCHAR,
    )


@pytest.mark.asyncio
async def test_oracle_prepare_statement_binds_bracket_and_brace_tags_as_varchar_and_handles_long_tags() -> None:
    """Tags starting with '[' or '{' bind as VARCHAR2; 300B and 4001B tags preserve matches without truncation."""
    oracledb = pytest.importorskip("oracledb")
    conn = OracleConnection(MagicMock())
    cursor = MagicMock()
    overlap_sql = _translate_pg_sql("SELECT id FROM memory_units WHERE bank_id = $1 AND tags && $2::varchar[]")
    sql, params = await conn._prepare_statement(
        cursor,
        overlap_sql,
        ("bank-1", ["[team]", "{group}"]),
        None,
    )
    assert "JSON_EXISTS(tags, '$[*]?(@.string() in ($t0, $t1))'" in sql
    assert params["tag0_0"] == "[team]"
    assert params["tag0_1"] == "{group}"
    cursor.setinputsizes.assert_called_once_with(
        tag0_0=oracledb.DB_TYPE_VARCHAR,
        tag0_1=oracledb.DB_TYPE_VARCHAR,
    )

    contains_sql = _translate_pg_sql("SELECT id FROM documents WHERE bank_id = $1 AND tags @> $2::varchar[]")
    cursor_all = MagicMock()
    sql_all, params_all = await conn._prepare_statement(
        cursor_all,
        contains_sql,
        ("bank-1", ["{owner}"]),
        None,
    )
    assert "JSON_EXISTS(tags, '$[*]?(@.string() == $t0)'" in sql_all
    assert params_all["tag0_0"] == "{owner}"
    cursor_all.setinputsizes.assert_called_once_with(tag0_0=oracledb.DB_TYPE_VARCHAR)

    # Mixed 300B (<=4000B) + 4001B (>4000B) tags: 300B stays scalar VARCHAR2, 4001B uses CLOB DBMS_LOB.COMPARE.
    tag_300 = "m" * 300
    tag_4001 = "t" * 4001
    cursor_mixed = MagicMock()
    sql_mixed, params_mixed = await conn._prepare_statement(
        cursor_mixed,
        overlap_sql,
        ("bank-1", ["[team]", tag_300, tag_4001]),
        None,
    )
    assert "JSON_EXISTS(tags, '$[*]?(@.string() in ($t0, $t1))'" in sql_mixed
    assert "COLUMNS (val CLOB PATH '$')" in sql_mixed
    assert "DBMS_LOB.COMPARE(jto.val, TO_CLOB(:tag0_2)) = 0" in sql_mixed
    assert isinstance(params_mixed["tag0_0"], OracleScalarVarchar)
    assert isinstance(params_mixed["tag0_1"], OracleScalarVarchar)
    assert not isinstance(params_mixed["tag0_2"], OracleScalarVarchar)
    cursor_mixed.setinputsizes.assert_called_once_with(
        tag0_0=oracledb.DB_TYPE_VARCHAR,
        tag0_1=oracledb.DB_TYPE_VARCHAR,
        tag0_2=oracledb.DB_TYPE_CLOB,
    )

    cursor_mixed_all = MagicMock()
    sql_mixed_all, _params_mixed_all = await conn._prepare_statement(
        cursor_mixed_all,
        contains_sql,
        ("bank-1", [tag_300, tag_4001]),
        None,
    )
    assert "JSON_EXISTS(tags, '$[*]?(@.string() == $t0)' PASSING :tag0_0 AS \"t0\")" in sql_mixed_all
    assert "DBMS_LOB.COMPARE(jto.val, TO_CLOB(:tag0_1)) = 0" in sql_mixed_all
    cursor_mixed_all.setinputsizes.assert_called_once_with(
        tag0_0=oracledb.DB_TYPE_VARCHAR,
        tag0_1=oracledb.DB_TYPE_CLOB,
    )


@pytest.mark.asyncio
async def test_observation_scope_counts_serializes_native_json_tags() -> None:
    """observation_scope_counts uses JSON_SERIALIZE(tags RETURNING CLOB) so native JSON works."""
    captured: list[str] = []

    class _FakeConn:
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            captured.append(sql)
            return [{"tags": '["a","b"]', "cnt": 2}]

    res = await observation_scope_counts(conn=_FakeConn(), fq_table=lambda name: name, bank_id="bank-1")
    assert res["total"] == 1
    assert res["scopes"] == [{"tags": ["a", "b"], "count": 2}]
    assert "JSON_SERIALIZE(tags RETURNING CLOB)" in captured[0]


def test_oracle_dialect_build_bm25_arms_uses_single_pass_for_multiple_fact_types() -> None:
    """Multiple fact types collapse into one ROW_NUMBER() CONTAINS scan; single fact type stays direct."""
    dialect = OracleDialect()
    common = dict(
        table="memory_units",
        cols="id, fact_type",
        bank_id_param="$1",
        limit_param="$2",
        text_param="$3",
        tags_clause="",
        groups_clause="",
        text_search_extension="native",
        bm25_language="english",
        bm25_min_score=0.05,
        max_query_terms=32,
        extra_where="",
    )
    multi = dialect.build_bm25_arms(fact_types=["world", "experience", "observation"], **common)
    assert len(multi) == 1
    assert "ROW_NUMBER() OVER (PARTITION BY fact_type ORDER BY SCORE(10) DESC) AS rn_" in multi[0]
    assert "fact_type IN ('world', 'experience', 'observation')" in multi[0]
    assert "WHERE rn_ <= $2" in multi[0]

    single = dialect.build_bm25_arms(fact_types=["world"], **common)
    assert len(single) == 1
    assert "ROW_NUMBER()" not in single[0]
    assert "fact_type = 'world'" in single[0]


def test_build_oracle_temporal_pool_sql_single_pass_and_retrieve_temporal_dispatch() -> None:
    """build_oracle_temporal_pool_sql emits a single ROW_NUMBER() pass across all fact types."""
    sql = build_oracle_temporal_pool_sql(
        OracleTemporalPoolSpec(
            table="memory_units",
            pool_cols="id, fact_type",
            fact_types=["world", "experience"],
            pool_size=250,
        )
    )
    assert "ROW_NUMBER() OVER (" in sql
    assert "PARTITION BY fact_type" in sql
    assert "fact_type IN ('world', 'experience')" in sql
    assert "WHERE rn_ <= 250" in sql


@pytest.mark.asyncio
async def test_retrieve_temporal_combined_sql_uses_single_pass_and_literal_bank_on_oracle() -> None:
    """Oracle temporal entry-point query passes OracleLiteralStr(bank_id) and single-pass SQL."""
    fetched: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeOracleConn:
        backend_type = "oracle"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            fetched.append((sql, args))
            return []

    start = datetime(2026, 1, 1, tzinfo=UTC)
    end = datetime(2026, 1, 31, tzinfo=UTC)
    res = await retrieve_temporal_combined_sql(
        _FakeOracleConn(),
        "[0.1,0.2]",
        "bank-1",
        ["world", "experience"],
        start,
        end,
        budget=20,
    )
    assert res == {"world": [], "experience": []}
    assert len(fetched) == 1
    sql, args = fetched[0]
    assert "ROW_NUMBER() OVER (" in sql
    assert isinstance(args[1], OracleLiteralStr)
    assert str(args[1]) == "bank-1"


@pytest.mark.asyncio
async def test_retrieve_recall_arms_parallel_ora_dispatches_arms_and_handles_drg_fallback() -> None:
    """Oracle parallel recall runs semantic, BM25, and temporal concurrently and survives DRG errors."""
    now = datetime(2026, 6, 1, tzinfo=UTC)
    sem_row = {
        "id": "00000000-0000-0000-0000-000000000001",
        "text": "hello world",
        "context": "",
        "event_date": now,
        "occurred_start": now,
        "occurred_end": now,
        "mentioned_at": now,
        "fact_type": "world",
        "document_id": "d1",
        "chunk_id": "c1",
        "tags": [],
        "metadata": {},
        "proof_count": 1,
        "score": 0.91,
        "source": "semantic",
    }
    acquired_count = 0

    class _FakeConn:
        backend_type = "oracle"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            if "CONTAINS(" in sql:
                raise RuntimeError("DRG-10599: column is not indexed")
            if "VECTOR_DISTANCE" in sql and "'semantic' AS source" in sql:
                return [sem_row]
            return []

    class _FakePool:
        backend_type = "oracle"
        _wraps_backend = True

        @asynccontextmanager
        async def acquire(self):
            nonlocal acquired_count
            acquired_count += 1
            yield _FakeConn()

    req = OracleParallelRecallRequest(
        bank_id="bank-1",
        fact_types=["world", "experience"],
        query_embedding="[0.1,0.2]",
        query_text="hello world",
        limit=10,
        temporal_window=(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 12, 31, tzinfo=UTC)),
    )
    out = await retrieve_recall_arms_parallel_ora(_FakePool(), req)

    # One pooled connection per arm (semantic, BM25, temporal).
    assert acquired_count == 3
    assert len(out.semantic_bm25["world"].semantic) == 1
    assert out.semantic_bm25["world"].bm25 == []
    assert out.temporal_by_ft == {"world": [], "experience": []}


class _FailingSiblingTrackingPool:
    backend_type = "oracle"
    _wraps_backend = True

    def __init__(self) -> None:
        self.active_conns = 0
        self.cancelled_arms: list[str] = []
        self._bm25_started = asyncio.Event()
        self._temp_started = asyncio.Event()

    async def _sleep_arm(self, name: str, started: asyncio.Event) -> list[dict[str, Any]]:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled_arms.append(name)
            raise
        return []

    async def _handle_fetch(self, sql: str) -> list[dict[str, Any]]:
        if "VECTOR_DISTANCE" in sql and "'semantic' AS source" in sql:
            await asyncio.gather(self._bm25_started.wait(), self._temp_started.wait())
            raise RuntimeError("semantic arm failed")
        if "CONTAINS(" in sql:
            return await self._sleep_arm("bm25", self._bm25_started)
        if "occurred_start" in sql:
            return await self._sleep_arm("temporal", self._temp_started)
        return []

    @asynccontextmanager
    async def acquire(self):
        self.active_conns += 1
        pool = self

        class _Conn:
            backend_type = "oracle"

            async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
                return await pool._handle_fetch(sql)

        try:
            yield _Conn()
        finally:
            self.active_conns -= 1


@pytest.mark.asyncio
async def test_retrieve_recall_arms_parallel_ora_cancels_and_awaits_siblings_on_arm_failure() -> None:
    """If one parallel arm fails, sibling arms are cancelled and awaited so pooled connections release."""
    pool = _FailingSiblingTrackingPool()
    req = OracleParallelRecallRequest(
        bank_id="bank-1",
        fact_types=["world", "experience"],
        query_embedding="[0.1,0.2]",
        query_text="hello world",
        limit=10,
        temporal_window=(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 12, 31, tzinfo=UTC)),
    )
    with pytest.raises(RuntimeError, match="semantic arm failed"):
        await retrieve_recall_arms_parallel_ora(pool, req)

    assert sorted(pool.cancelled_arms) == ["bm25", "temporal"]
    assert pool.active_conns == 0


@pytest.mark.asyncio
async def test_postgres_memories_recall_unified_uses_parallel_oracle_dispatcher() -> None:
    """PostgresMemories.recall_unified delegates Oracle semantic+BM25+temporal to parallel dispatcher."""
    called_requests: list[OracleParallelRecallRequest] = []

    class _FakePool:
        backend_type = "oracle"

        @asynccontextmanager
        async def acquire(self):
            yield MagicMock(backend_type="oracle")

    async def _fake_parallel(_pool: Any, req: OracleParallelRecallRequest) -> Any:
        called_requests.append(req)
        from hindsight_api.engine.memories.ora.recall import OracleParallelRecallResult
        from hindsight_api.engine.memories.pg.recall import SemanticBm25Result

        return OracleParallelRecallResult(
            semantic_bm25={ft: SemanticBm25Result(semantic=[], bm25=[], graph_seeds=None) for ft in req.fact_types},
            temporal_by_ft={},
        )

    store = PostgresMemories({})
    with patch(
        "hindsight_api.engine.memories.ora.recall.retrieve_recall_arms_parallel_ora", side_effect=_fake_parallel
    ):
        res = await store.recall_unified(
            conn=_FakePool(),
            bank_id="bank-1",
            fact_types=["world", "experience"],
            query_embedding="[0.1,0.2]",
            query_text="alpha beta",
            limit=10,
            enable_graph=False,
        )

    assert len(called_requests) == 1
    assert called_requests[0].bank_id == "bank-1"
    assert called_requests[0].fact_types == ["world", "experience"]
    assert set(res.keys()) == {"world", "experience"}
