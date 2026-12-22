"""Unit tests for PR 2 deterministic Oracle fixes (webhooks and KB vector_mode)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleLiteralStr
from hindsight_api.engine.db.result import DictResultRow as ResultRow
from hindsight_api.knowledge.store import SearchFilters
from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore


class _CapturingConn:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, tuple[Any, ...]]] = []
        self.fetch_results: list[list[Any]] = []
        self.fetchrow_result: Any = None
        self.fetchval_results: list[Any] = []
        self.execute_result: str = "DELETE 1"

    async def fetch(self, sql: str, *args: Any) -> list[Any]:
        self.calls.append(("fetch", sql, args))
        if self.fetch_results:
            return self.fetch_results.pop(0)
        return []

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        self.calls.append(("fetchrow", sql, args))
        return self.fetchrow_result

    async def fetchval(self, sql: str, *args: Any) -> Any:
        self.calls.append(("fetchval", sql, args))
        if self.fetchval_results:
            return self.fetchval_results.pop(0)
        return None

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append(("execute", sql, args))
        return self.execute_result


@pytest.mark.asyncio
async def test_oracle_ops_webhook_methods_wrap_bank_id_as_literal_str() -> None:
    ops = OracleOps()
    conn = _CapturingConn()
    uuid_bank = str(uuid.uuid4())
    webhook_uuid = uuid.uuid4()

    await ops.create_webhook(
        conn, "webhooks", webhook_uuid, uuid_bank, "https://example.com", "sec", ["retain"], True, "{}"
    )
    await ops.list_webhooks_for_bank(conn, "webhooks", uuid_bank, 10, 0)
    conn.fetchrow_result = {"total": 2}
    total = await ops.count_webhooks_for_bank(conn, "webhooks", uuid_bank)
    await ops.get_webhooks_for_dispatch(conn, "webhooks", uuid_bank)
    await ops.update_webhook(
        conn, "webhooks", webhook_uuid, uuid_bank, ["enabled = $3"], [webhook_uuid, uuid_bank, False]
    )
    deleted = await ops.delete_webhook(conn, "webhooks", webhook_uuid, uuid_bank)
    await ops.insert_webhook_delivery_task(conn, "async_operations", "op-1", uuid_bank, "{}", datetime.now(UTC))

    assert total == 2
    assert deleted is True

    # Each call must pass an OracleLiteralStr instance for bank_id so UUID-shaped bank IDs are not coerced to RAW(16).
    expected_bank_positions = [1, 0, 0, 0, 1, 1, 1]
    assert len(conn.calls) == len(expected_bank_positions)
    for (_kind, _sql, args), pos in zip(conn.calls, expected_bank_positions, strict=True):
        assert type(args[pos]) is OracleLiteralStr
        assert args[pos] == uuid_bank


@pytest.mark.asyncio
async def test_oracle_ops_list_webhook_deliveries_cursor_and_iso_timestamps() -> None:
    ops = OracleOps()
    conn = _CapturingConn()
    uuid_bank = str(uuid.uuid4())
    webhook_uuid = uuid.uuid4()

    created_naive = datetime(2026, 12, 11, 10, 0, 0)
    updated_aware = datetime(2026, 12, 11, 10, 1, 0, tzinfo=timezone.utc)
    conn.fetch_results.append(
        [
            ResultRow(
                {
                    "operation_id": "op-1",
                    "status": "completed",
                    "retry_count": 0,
                    "next_retry_at": None,
                    "error_message": None,
                    "task_payload": {"webhook_id": str(webhook_uuid)},
                    "result_metadata": "{}",
                    "created_at": created_naive,
                    "updated_at": updated_aware,
                }
            )
        ]
    )

    rows = await ops.list_webhook_deliveries(
        conn,
        "async_operations",
        webhook_uuid,
        uuid_bank,
        limit=10,
        cursor="2026-12-11T12:00:00Z",
    )

    _kind, sql, args = conn.calls[0]
    assert "CAST($3 AS TIMESTAMP WITH TIME ZONE)" in sql
    assert "$3::timestamptz" not in sql
    assert type(args[0]) is OracleLiteralStr
    assert args[0] == uuid_bank
    assert type(args[1]) is OracleLiteralStr
    assert args[1] == str(webhook_uuid)
    assert isinstance(args[2], datetime)
    assert args[2].tzinfo == UTC
    assert args[3] == 11

    assert len(rows) == 1
    assert rows[0]["next_retry_at"] is None
    assert rows[0]["created_at"] == "2026-12-11T10:00:00+00:00"
    assert rows[0]["updated_at"] == "2026-12-11T10:01:00+00:00"
    assert isinstance(rows[0]["created_at"], str)
    assert isinstance(rows[0]["updated_at"], str)


@pytest.mark.asyncio
async def test_oracle_ops_list_webhook_deliveries_without_cursor() -> None:
    ops = OracleOps()
    conn = _CapturingConn()
    uuid_bank = str(uuid.uuid4())
    webhook_id_str = str(uuid.uuid4())
    conn.fetch_results.append(
        [
            ResultRow(
                {
                    "operation_id": "op-2",
                    "status": "pending",
                    "retry_count": 1,
                    "next_retry_at": datetime(2026, 12, 11, 11, 0, 0, tzinfo=UTC),
                    "error_message": None,
                    "task_payload": {"webhook_id": webhook_id_str},
                    "result_metadata": "{}",
                    "created_at": "2026-12-11T10:00:00+00:00",
                    "updated_at": datetime(2026, 12, 11, 10, 5, 0),
                }
            )
        ]
    )

    rows = await ops.list_webhook_deliveries(conn, "async_operations", webhook_id_str, uuid_bank, limit=5, cursor=None)
    _kind, sql, args = conn.calls[0]
    assert "CAST($3 AS TIMESTAMP WITH TIME ZONE)" not in sql
    assert type(args[0]) is OracleLiteralStr
    assert type(args[1]) is OracleLiteralStr
    assert args[2] == 6
    assert rows[0]["next_retry_at"] == "2026-12-11T11:00:00+00:00"
    assert rows[0]["created_at"] == "2026-12-11T10:00:00+00:00"
    assert rows[0]["updated_at"] == "2026-12-11T10:05:00+00:00"


class _FakeKbBackend:
    backend_type = "oracle"

    def __init__(self, conn: _CapturingConn) -> None:
        self._conn = conn

    async def acquire(self) -> _CapturingConn:
        return self._conn

    async def release(self, _conn: _CapturingConn) -> None:
        return None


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
    config: Any,
    expected_mode: str,
    expected_clause: str,
) -> None:
    conn = _CapturingConn()
    conn.fetchval_results.append(1)  # bank exists
    conn.fetch_results.extend(
        [
            [{"document_id": "doc-1", "idx": 0, "arm_score": 0.9}],  # Arm 1 (kb_passages)
            [{"document_id": "doc-1", "idx": 0, "arm_score": 0.85}],  # Arm 2 (kb_passage_vectors)
            [
                {
                    "document_id": "doc-1",
                    "filename": "doc.md",
                    "content_type": "text/markdown",
                    "media_type": "text",
                    "size_bytes": 128,
                    "storage_key": "kb/doc-1.md",
                    "content_hash": "hash-1",
                    "status": "ready",
                    "error": None,
                    "passage_count": 1,
                    "tags": "[]",
                    "created_at": datetime(2026, 12, 11, tzinfo=UTC),
                    "updated_at": datetime(2026, 12, 11, tzinfo=UTC),
                    "source_document_id": None,
                    "content_tokens": 10,
                    "idx": 0,
                    "modality": "text",
                    "text": "hello",
                    "page": None,
                    "start_ms": None,
                    "end_ms": None,
                    "media_key": None,
                    "view_of": None,
                    "language": None,
                    "score": 0.9,
                }
            ],
            [],
        ]
    )

    store = OracleKnowledgeStore(AsyncMock(return_value=_FakeKbBackend(conn)), config=config)  # ty: ignore[invalid-argument-type]
    await store.search("bank-1", query_text="", vector=[0.1, 0.2], top_k=2, around=0, filters=SearchFilters())

    fetch_sqls = [sql for kind, sql, _ in conn.calls if kind == "fetch"]
    arm1_sql = next(sql for sql in fetch_sqls if "kb_passages x" in sql)
    arm2_sql = next(sql for sql in fetch_sqls if "kb_passage_vectors x" in sql)

    assert expected_clause in arm1_sql
    if expected_mode == "approx":
        assert expected_clause in arm2_sql
        assert arm2_sql.index(expected_clause) < arm2_sql.index("GROUP BY v.document_id, v.idx")
    else:
        # Exact mode must group duplicate role vectors per passage BEFORE limiting rows.
        assert "GROUP BY x.document_id, x.idx" in arm2_sql
        assert "FETCH FIRST 100 ROWS ONLY" in arm2_sql
        assert arm2_sql.index("GROUP BY x.document_id, x.idx") < arm2_sql.index("FETCH FIRST 100 ROWS ONLY")
        assert "FETCH EXACT FIRST" not in arm2_sql


def test_resolve_vector_search_options_returns_named_dataclass_and_load_store_propagates_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hindsight_api.knowledge._oracle_vector_config import (
        OracleVectorSearchOptions,
        resolve_vector_search_options,
    )
    from hindsight_api.knowledge.store import load_knowledge_store

    opts = resolve_vector_search_options(
        SimpleNamespace(oracle_vector_search="approx", oracle_vector_target_accuracy=87)
    )
    assert isinstance(opts, OracleVectorSearchOptions)
    assert opts.mode == "approx"
    assert opts.target_accuracy == 87

    fake_cfg = SimpleNamespace(oracle_vector_search="approx", oracle_vector_target_accuracy=84)
    monkeypatch.setattr("hindsight_api.config.get_config", lambda: fake_cfg)
    store = load_knowledge_store(AsyncMock(), None, backend_type="oracle")
    assert isinstance(store, OracleKnowledgeStore)
    assert store._vector_mode == "approx"
    assert store._vector_target_accuracy == 84


def test_oracle_knowledge_store_validates_vector_mode_and_accuracy() -> None:
    provider = AsyncMock()
    with pytest.raises(ValueError, match="vector_mode"):
        OracleKnowledgeStore(provider, config={"vector_mode": "hnsw"})
    with pytest.raises(ValueError, match="vector_target_accuracy"):
        OracleKnowledgeStore(provider, config={"vector_mode": "approx", "vector_target_accuracy": 0})
    with pytest.raises(ValueError, match="vector_target_accuracy"):
        OracleKnowledgeStore(provider, config={"vector_mode": "approx", "vector_target_accuracy": "101"})
