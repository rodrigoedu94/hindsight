"""Unit tests for the Oracle history-table guard in ``transfer/export.py``."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any
from unittest.mock import patch

import pytest

from hindsight_api.engine.transfer.export import _oracle_missing_history_tables, stream_export_bank
from hindsight_api.engine.transfer.schema import HISTORY_TABLES, TransferScope


class _StubConn:
    def __init__(self, backend_type: str, existing_tables: set[str], rows_by_table: dict[str, list[dict[str, Any]]]):
        self.backend_type = backend_type
        self._existing_tables = {t.upper() for t in existing_tables}
        self._rows_by_table = rows_by_table
        self.queried_tables: list[str] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if "FROM all_tables" in sql:
            requested = {str(t).upper() for t in args[0]}
            return [{"table_name": name} for name in sorted(self._existing_tables & requested)]
        for table in HISTORY_TABLES:
            if table in sql:
                self.queried_tables.append(table)
                if table.upper() not in self._existing_tables:
                    raise RuntimeError(f"ORA-00942: table or view does not exist: {table}")
                return self._rows_by_table.get(table, [])
        return []

    async def fetchval(self, sql: str, *args: Any) -> Any:
        if "FROM banks" in sql or 'FROM "public".banks' in sql or "banks" in sql:
            return 1
        return None


@pytest.mark.asyncio
async def test_oracle_missing_history_tables_returns_empty_for_postgres() -> None:
    conn = _StubConn("postgresql", existing_tables=set(), rows_by_table={})
    assert await _oracle_missing_history_tables(conn, HISTORY_TABLES) == set()


@pytest.mark.asyncio
async def test_oracle_missing_history_tables_detects_absent_tables() -> None:
    conn = _StubConn("oracle", existing_tables={"audit_log"}, rows_by_table={})
    assert await _oracle_missing_history_tables(conn, HISTORY_TABLES) == {"llm_requests"}


@pytest.mark.asyncio
async def test_oracle_export_skips_missing_history_tables_without_ora_00942() -> None:
    conn = _StubConn(
        "oracle",
        existing_tables={"audit_log"},
        rows_by_table={"audit_log": [{"id": 1, "bank_id": "b1", "action": "recall"}]},
    )

    async def _fake_pages(_conn_or_backend: Any, table: str, _bank_id: str):
        conn.queried_tables.append(table)
        yield conn._rows_by_table.get(table, [])

    with (
        patch("hindsight_api.engine.transfer.export.bank_exists_on_conn", return_value=True),
        patch("hindsight_api.engine.transfer.export._iter_bank_row_pages", side_effect=_fake_pages),
    ):
        chunks = [
            chunk
            async for chunk in stream_export_bank(
                conn,
                "b1",
                scope=TransferScope(data=False, bank_config=False, history=True),
            )
        ]

    assert conn.queried_tables == ["audit_log"]
    with zipfile.ZipFile(io.BytesIO(b"".join(chunks))) as zf:
        names = set(zf.namelist())
        assert "history/audit_log.json" in names
        assert "history/llm_requests.json" not in names
        assert json.loads(zf.read("history/audit_log.json")) == [{"id": 1, "bank_id": "b1", "action": "recall"}]
