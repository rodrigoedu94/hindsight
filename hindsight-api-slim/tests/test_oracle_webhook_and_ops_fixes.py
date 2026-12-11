"""Unit tests for Oracle webhook binds, UTC cursor timestamps, and OracleOps bug fixes."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timezone
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleLiteralStr, _convert_arg, _convert_row_from_oracle
from hindsight_api.engine.db.result import DictResultRow as ResultRow


class _CapturingConn:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, tuple[Any, ...]]] = []
        self.fetch_results: list[list[Any]] = []
        self.fetchrow_result: Any = None
        self.execute_result: str = "DELETE 1"

    async def fetch(self, sql: str, *args: Any) -> list[Any]:
        self.calls.append(("fetch", sql, args))
        if self.fetch_results:
            return self.fetch_results.pop(0)
        return []

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        self.calls.append(("fetchrow", sql, args))
        return self.fetchrow_result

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

    expected_bank_positions = [1, 0, 0, 0, 1, 1, 1]
    assert len(conn.calls) == len(expected_bank_positions)
    for (_kind, _sql, args), pos in zip(conn.calls, expected_bank_positions, strict=True):
        assert type(args[pos]) is OracleLiteralStr
        assert args[pos] == uuid_bank
        assert type(_convert_arg(args[pos])) is str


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


def test_convert_row_from_oracle_parses_mm_tags_json() -> None:
    row = _convert_row_from_oracle(["id", "mm_tags"], ("page-1", '["policy", "hr"]'))
    assert row == ("page-1", ["policy", "hr"])


@pytest.mark.asyncio
async def test_oracle_entity_resolution_keys_results_by_requested_name() -> None:
    ops = OracleOps()
    conn = AsyncMock()
    conn.fetch.side_effect = [
        [{"id": "entity-1", "canonical_name": "İstanbul", "name_lower": "istanbul", "input_name": "İstanbul"}],
        [{"id": "entity-1", "canonical_name": "İstanbul", "name_lower": "istanbul", "input_name": "İstanbul"}],
    ]

    inserted = await ops.bulk_insert_entities(conn, "entities", "bank-1", ["İstanbul"], [None], ["regular"])
    (fallback,) = await ops.fetch_missing_entity_ids(conn, "entities", "bank-1", ["İstanbul"])

    assert inserted["İstanbul".lower()] == "entity-1"
    assert fallback["id"] == "entity-1"
    assert fallback["input_name"] == "İstanbul"


@pytest.mark.asyncio
async def test_oracle_fetch_reconcilable_batch_parents_ignores_cancelled_children() -> None:
    ops = OracleOps()
    conn = _CapturingConn()
    await ops.fetch_reconcilable_batch_parents(cast(Any, conn), "async_operations")
    _kind, sql, _args = conn.calls[0]
    assert "child.status NOT IN ('completed', 'failed', 'cancelled')" in sql


@pytest.mark.asyncio
async def test_oracle_release_entity_postings_aggregates_and_retries_dup_val() -> None:
    ops = OracleOps()
    conn = AsyncMock()
    eid = "00000000-0000-0000-0000-000000000001"
    conn.fetch.return_value = [{"entity_id": eid, "n": 2}, {"entity_id": eid, "n": 3}]

    enqueued = await ops.release_entity_postings(
        conn, "entity_maintenance_queue", "entities", "unit_entities", "memory_units", "bank-1", ["u1"]
    )
    assert enqueued == 1
    (_lock_sql, lock_rows), (queue_sql, queue_rows), (_debit_sql, debit_rows) = (
        call.args for call in conn.executemany.await_args_list
    )
    assert lock_rows == [("u1",)]
    assert "WHEN DUP_VAL_ON_INDEX THEN NULL" in queue_sql
    assert type(queue_rows[0][0]) is OracleLiteralStr
    assert debit_rows == [(eid, "bank-1", 5)]
