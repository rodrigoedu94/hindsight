"""Unit tests for Oracle AI Database 26ai Knowledge Banks CRUD, DDL, and vector config."""

from __future__ import annotations

import array
import importlib.util
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleBackend, OracleLiteralStr, _convert_arg
from hindsight_api.knowledge.store import (
    KnowledgeDocument,
    KnowledgePassage,
    PassageReplacement,
    PassageStage,
    PostgresKnowledgeStore,
    RoleVector,
    SearchFilters,
    StatusUpdate,
    load_knowledge_store,
)
from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore


def _load_migration_module(name: str = "e3c4d5e6f7a8_oracle_knowledge_banks"):
    path = Path(__file__).resolve().parents[1] / "hindsight_api" / "alembic" / "versions" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _grantee_queries(plsql: str) -> list[str]:
    queries = []
    for stmt in re.findall(r"OPEN l_rc FOR(.*?);", plsql, re.S):
        pieces = re.findall(r"'((?:[^']|'')*)'", stmt)
        queries.append("".join(pieces).replace("''", "'"))
    return queries


def _assert_grantees_scoped_to_current_schema(plsql: str, privilege: str) -> None:
    schema = "SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')"
    dba, fallback = _grantee_queries(plsql)
    assert dba.startswith(f"SELECT DISTINCT grantee FROM dba_tab_privs WHERE owner = {schema} ")
    assert fallback.startswith(f"SELECT DISTINCT grantee FROM all_tab_privs WHERE table_schema = {schema} ")
    for query in (dba, fallback):
        assert f"AND table_name = 'MEMORY_UNITS' AND privilege = '{privilege}' " in query
        assert query.endswith(f"grantee NOT IN ('PUBLIC', SYS_CONTEXT('USERENV', 'SESSION_USER'), {schema})")


class _FakeConn:
    backend_type = "oracle"

    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple]] = []
        self.executemany_calls: list[tuple[str, list]] = []
        self.fetch_responses: list[list[dict]] = []
        self.fetchval_responses: list[object] = []
        self.fetchrow_responses: list[dict | None] = []
        self.tx_entered = 0

    @asynccontextmanager
    async def transaction(self):
        self.tx_entered += 1
        yield

    async def execute(self, sql: str, *args):
        self.executed.append((" ".join(sql.split()), args))
        return "OK"

    async def executemany(self, sql: str, rows: list):
        self.executemany_calls.append((" ".join(sql.split()), list(rows)))

    async def fetch(self, sql: str, *args):
        self.executed.append((" ".join(sql.split()), args))
        return self.fetch_responses.pop(0) if self.fetch_responses else []

    async def fetchval(self, sql: str, *args, **_kwargs):
        self.executed.append((" ".join(sql.split()), args))
        return self.fetchval_responses.pop(0) if self.fetchval_responses else None

    async def fetchrow(self, sql: str, *args):
        self.executed.append((" ".join(sql.split()), args))
        return self.fetchrow_responses.pop(0) if self.fetchrow_responses else None


class _FakeBackend:
    backend_type = "oracle"

    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def acquire(self):
        return self._conn

    async def release(self, _conn) -> None:
        return None


def _sample_doc_row(doc_id: str = "doc-1", *, tags: object = '["alpha", "beta"]') -> dict:
    now = datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc)
    return {
        "document_id": doc_id,
        "filename": f"{doc_id}.md",
        "content_type": "text/markdown",
        "media_type": "text",
        "size_bytes": 128,
        "storage_key": f"kb/{doc_id}.md",
        "content_hash": "hash-1",
        "status": "ready",
        "error": None,
        "passage_count": 2,
        "tags": tags,
        "created_at": now,
        "updated_at": now,
        "source_document_id": None,
        "content_tokens": 42,
    }


def _record_oracle_migration_run(mod: Any) -> tuple[list[str], list[str]]:
    exec_stmts: list[str] = []
    op_stmts: list[str] = []
    mock_bind = MagicMock()
    mock_bind.dialect.name = "oracle"
    mock_bind.exec_driver_sql.side_effect = lambda _block, params=None: exec_stmts.append(
        params["stmt"] if isinstance(params, dict) and "stmt" in params else _block
    )
    with (
        patch.object(mod.op, "get_bind", return_value=mock_bind),
        patch.object(mod.op, "execute", side_effect=lambda sql: op_stmts.append(str(sql))),
    ):
        mod.upgrade()
        mod.upgrade()
        mod.downgrade()
    return exec_stmts, op_stmts


def test_oracle_knowledge_banks_migration_ddl_and_dialect():
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    alembic_dir = Path(__file__).resolve().parents[1] / "hindsight_api" / "alembic"
    cfg = Config()
    cfg.set_main_option("script_location", str(alembic_dir))
    assert ScriptDirectory.from_config(cfg).get_heads() == ["e3c4d5e6f7a8"]

    mod = _load_migration_module()
    assert mod.revision == "e3c4d5e6f7a8"
    assert mod.down_revision == "987888d4c7fa"

    exec_stmts, op_stmts = _record_oracle_migration_run(mod)
    joined = "\n".join(exec_stmts + op_stmts)
    for tbl in ("kb_documents", "kb_passages", "kb_passage_vectors", "kb_staged_passages", "kb_staged_passage_vectors"):
        assert joined.count(f"CREATE TABLE {tbl}") == 2
        assert f"DROP TABLE {tbl} CASCADE CONSTRAINTS PURGE" in joined
    for expected in (
        "idx_kb_pvec_bank_role",
        "idx_kb_passages_text",
        "CTXSYS.CONTEXT",
        "STANDARD_HASH(v_owner, 'SHA256')",
        "hs_kb_bank_sg",
    ):
        assert expected in joined
    assert "privilege = ''INSERT''" in joined
    assert "FROM dba_tab_privs" in joined and "FROM all_tab_privs" in joined
    _assert_grantees_scoped_to_current_schema(mod._GRANT_KB_TABLES_PLSQL, "INSERT")

    pg_bind = MagicMock()
    pg_bind.dialect.name = "postgresql"
    with patch.object(mod.op, "get_bind", return_value=pg_bind):
        mod.upgrade()
        mod.downgrade()
    pg_bind.exec_driver_sql.assert_not_called()


def test_oracle_literal_str_dispatch_and_parallel_capability():
    raw_uuid = "550e8400-e29b-41d4-a716-446655440000"
    assert isinstance(_convert_arg(raw_uuid), bytes)
    assert _convert_arg(OracleLiteralStr(raw_uuid)) == raw_uuid
    assert OracleBackend().supports_parallel_queries is True

    async def _provider():
        return None

    assert isinstance(load_knowledge_store(_provider, None, backend_type="oracle"), OracleKnowledgeStore)
    assert isinstance(load_knowledge_store(_provider, None, backend_type="postgresql"), PostgresKnowledgeStore)


@pytest.mark.asyncio
async def test_oracle_ops_has_text_sdata_index_checks_owner_and_valid_domidx():
    ops = OracleOps()
    conn = MagicMock()
    conn.fetchval = AsyncMock(return_value=1)
    assert await ops.has_text_sdata_index(conn, "IDX_KB_PASSAGES_TEXT", "HS_KB_BANK_SG") is True
    sql = conn.fetchval.await_args.args[0]
    assert "owner = COALESCE(SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA'), USER)" in sql
    assert "status = 'VALID'" in sql and "domidx_status = 'VALID'" in sql and "domidx_opstatus = 'VALID'" in sql


@pytest.mark.asyncio
async def test_oracle_store_put_list_get_delete_and_ready():
    conn = _FakeConn()
    store = OracleKnowledgeStore(AsyncMock(return_value=_FakeBackend(conn)))
    conn.fetch_responses.append([])
    await store.ensure_ready(1536)

    conn2 = _FakeConn()
    conn2.fetch_responses.append([{"dim": 768}])
    with pytest.raises(RuntimeError, match="does not match configured dimension 1536"):
        await OracleKnowledgeStore(AsyncMock(return_value=_FakeBackend(conn2))).ensure_ready(1536)

    conn.fetch_responses.append([{"document_id": "doc-1", "storage_key": "old-key"}])
    prev = await store.put_documents(
        "kb-1",
        [
            KnowledgeDocument(
                document_id="doc-1",
                filename="doc-1.md",
                content_type="text/markdown",
                media_type="text",
                size_bytes=10,
                storage_key="new-key",
                content_hash="h1",
                status="pending",
                error=None,
                passage_count=0,
                tags=["alpha"],
                content_tokens=5,
            )
        ],
    )
    assert prev == {"doc-1": "old-key"} and "MERGE INTO" in conn.executemany_calls[0][0]

    conn.fetch_responses.append([_sample_doc_row("doc-1", tags=["alpha", "beta"])])
    assert (await store.get_documents("kb-1", ["doc-1"]))["doc-1"].tags == ["alpha", "beta"]

    conn.fetchval_responses.append(1)
    conn.fetch_responses.append([_sample_doc_row("doc-1")])
    page = await store.list_documents("kb-1", limit=10, offset=0, query="doc", tags=["alpha"])
    assert page.total == 1 and any("JSON_EXISTS(tags" in sql for sql, _ in conn.executed)

    conn.fetch_responses.append([{"document_id": "doc-1"}])
    assert await store.delete_some_documents("kb-1", 5) == 1
    conn.fetch_responses.append([_sample_doc_row("doc-1")])
    assert len(await store.delete_documents("kb-1", ["doc-1"])) == 1


@pytest.mark.asyncio
async def test_oracle_store_stage_replace_and_passages():
    conn = _FakeConn()
    store = OracleKnowledgeStore(AsyncMock(return_value=_FakeBackend(conn)))
    conn.fetch_responses.append([{"document_id": "doc-1", "storage_key": "k1"}])
    skipped = await store.stage_passages(
        "kb-1",
        [
            PassageStage(
                document_id="doc-1",
                storage_key="k1",
                staged=0,
                passages=[
                    KnowledgePassage(
                        index=0,
                        modality="text",
                        text="hello",
                        embedding=[0.1, 0.2],
                        extra_vectors=[RoleVector("window", 0, [0.3, 0.4])],
                    )
                ],
            ),
            PassageStage(document_id="doc-missing", storage_key="k2", staged=0, passages=[]),
        ],
    )
    assert skipped == ["doc-missing"]
    assert isinstance(conn.executemany_calls[0][1][0][-1], array.array)

    conn.fetch_responses.extend(
        [[{"document_id": "doc-1", "storage_key": "k1"}], [{"media_key": "stale-media"}], [{"media_key": "kept-media"}]]
    )
    replaced = await store.replace_passages(
        "kb-1",
        [
            PassageReplacement(
                document_id="doc-1",
                storage_key="k1",
                staged=1,
                passages=[KnowledgePassage(index=1, modality="text", text="world", embedding=[0.5, 0.6])],
            )
        ],
    )
    assert replaced.stale_media_keys == ["stale-media"] and replaced.skipped_document_ids == []


@pytest.mark.asyncio
async def test_oracle_store_tags_stats_timeseries_and_statuses():
    conn = _FakeConn()
    store = OracleKnowledgeStore(AsyncMock(return_value=_FakeBackend(conn)))
    conn.fetchval_responses.append(1)
    conn.fetch_responses.append([{"tag": "alpha", "documents": 2}])
    tag_page = await store.list_tags("kb-1", pattern="alp*", limit=10, offset=0)
    assert tag_page.total == 1 and tag_page.tags[0].tag == "alpha"

    now = datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc)
    conn.fetch_responses.append(
        [
            {
                "bank_id": "kb-1",
                "media_type": "text",
                "status": "ready",
                "documents": 2,
                "passages": 4,
                "content_tokens": 100,
                "last_at": now,
            }
        ]
    )
    stats = await store.bank_stats(["kb-1"])
    assert stats["kb-1"].document_count == 2 and stats["kb-1"].content_tokens == 100

    conn.fetch_responses.append([{"t": datetime(2026, 11, 22, 12, 0), "documents": 2, "passages": 4}])
    buckets = await store.timeseries("kb-1", since=now, trunc="day")
    assert len(buckets) == 1 and buckets[0].time.tzinfo == timezone.utc

    assert await store.set_statuses("kb-1", []) == []
    conn.fetch_responses.append(
        [
            {"document_id": "doc-a", "storage_key": "k-a"},
            {"document_id": "doc-b", "storage_key": "k-b-newer"},
            {"document_id": "doc-c", "storage_key": "k-c"},
        ]
    )
    updated = await store.set_statuses(
        "kb-1",
        [
            StatusUpdate("doc-a", "failed", error="unreadable", storage_key="k-a", drop_file=True),
            StatusUpdate("doc-b", "failed", error="stale", storage_key="k-b-old", drop_file=True),
            StatusUpdate("doc-c", "ready", error=None, storage_key="k-c", drop_file=False),
            StatusUpdate("doc-missing", "failed", error="gone", storage_key="k-missing", drop_file=True),
        ],
    )
    assert updated == ["doc-a", "doc-c"]
    assert "storage_key = CASE WHEN $3 = 1 THEN NULL ELSE storage_key END" in conn.executemany_calls[0][0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "expected_mode", "expected_clause"),
    [
        (None, "exact", "FETCH EXACT FIRST 100 ROWS ONLY"),
        ({"vector_mode": "exact"}, "exact", "FETCH EXACT FIRST 100 ROWS ONLY"),
        (
            {"vector_mode": "approx", "vector_target_accuracy": "82"},
            "approx",
            "FETCH APPROX FIRST 100 ROWS ONLY WITH TARGET ACCURACY 82",
        ),
        (
            SimpleNamespace(vector_mode="approx", vector_target_accuracy=88),
            "approx",
            "FETCH APPROX FIRST 100 ROWS ONLY WITH TARGET ACCURACY 88",
        ),
        (
            SimpleNamespace(oracle_vector_search="approx", oracle_vector_target_accuracy=91),
            "approx",
            "FETCH APPROX FIRST 100 ROWS ONLY WITH TARGET ACCURACY 91",
        ),
    ],
)
async def test_oracle_knowledge_store_respects_vector_mode_in_both_vector_arms(
    config: Any, expected_mode: str, expected_clause: str
) -> None:
    conn = _FakeConn()
    conn.fetchval_responses.append(1)
    conn.fetch_responses.extend(
        [
            [{"document_id": "doc-1", "idx": 0, "arm_score": 0.9}],
            [{"document_id": "doc-1", "idx": 0, "arm_score": 0.85}],
            [
                {
                    **_sample_doc_row("doc-1"),
                    "idx": 0,
                    "modality": "text",
                    "text": "hello",
                    "page": None,
                    "start_ms": None,
                    "end_ms": None,
                    "media_key": None,
                    "view_of": None,
                    "score": 0.9,
                }
            ],
            [],
        ]
    )
    store = OracleKnowledgeStore(AsyncMock(return_value=_FakeBackend(conn)), config=config)  # type: ignore[arg-type]
    await store.search("bank-1", query_text="", vector=[0.1, 0.2], top_k=2, around=0, filters=SearchFilters())

    fetch_sqls = [sql for sql, _ in conn.executed if "arm_score" in sql]
    arm1_sql = next(sql for sql in fetch_sqls if "kb_passages x" in sql)
    arm2_sql = next(sql for sql in fetch_sqls if "kb_passage_vectors x" in sql)
    assert expected_clause in arm1_sql
    if expected_mode == "approx":
        assert expected_clause in arm2_sql
    else:
        assert "FETCH FIRST 100 ROWS ONLY" in arm2_sql and "FETCH EXACT FIRST" not in arm2_sql


def test_resolve_vector_search_options_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from hindsight_api.knowledge._oracle_vector_config import OracleVectorSearchOptions, resolve_vector_search_options

    opts = resolve_vector_search_options(
        SimpleNamespace(oracle_vector_search="approx", oracle_vector_target_accuracy=87)
    )
    assert isinstance(opts, OracleVectorSearchOptions) and opts.mode == "approx" and opts.target_accuracy == 87

    monkeypatch.setattr(
        "hindsight_api.config.get_config",
        lambda: SimpleNamespace(oracle_vector_search="approx", oracle_vector_target_accuracy=84),
    )
    store = load_knowledge_store(AsyncMock(), None, backend_type="oracle")
    assert (
        isinstance(store, OracleKnowledgeStore)
        and store._vector_mode == "approx"
        and store._vector_target_accuracy == 84
    )

    provider = AsyncMock()
    for bad in (
        {"vector_mode": "hnsw"},
        {"vector_mode": "approx", "vector_target_accuracy": 0},
        {"vector_mode": "approx", "vector_target_accuracy": "101"},
    ):
        with pytest.raises(ValueError):
            OracleKnowledgeStore(provider, config=bad)
