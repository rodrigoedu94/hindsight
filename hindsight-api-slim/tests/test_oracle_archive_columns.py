"""Curation archive round-trip on the Oracle backend must not leak PostgreSQL-only SQL.

``invalidate_memory`` and ``restore_memory`` read the column list of ``memory_units`` from the catalog. On PostgreSQL
that is ``pg_attribute`` with a ``::regclass`` cast; the Oracle SQL rewriter does not know ``regclass``, so the cast
reached the driver as an unbound ``:REGCLASS`` placeholder (DPY-4010) and every invalidation of a fact failed. The
revert path had a second leak of the same kind: ``::regconfig`` inside the native ``search_vector`` expression.

The fake connection runs every statement through the real PostgreSQL-to-Oracle rewriter, checks its binds and models
a session user different from CURRENT_SCHEMA. It does not contact a database.
"""

from __future__ import annotations

import re
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from hindsight_api.engine.db.oracle import _rewrite_pg_to_oracle
from hindsight_api.engine.memories.pg import writes

# Synthetic visible columns in schema order; ALL_TAB_COLUMNS omits system-generated hidden columns.
ORACLE_COLUMNS = (
    "ID BANK_ID DOCUMENT_ID CHUNK_ID TEXT EMBEDDING CONTEXT EVENT_DATE OCCURRED_START OCCURRED_END MENTIONED_AT "
    "FACT_TYPE CONFIDENCE_SCORE CONSOLIDATED_AT OBSERVATION_SCOPES METADATA PROOF_COUNT SOURCE_MEMORY_IDS "
    "TEXT_SIGNALS CONSOLIDATION_FAILED_AT EDITED_AT CREATED_AT UPDATED_AT ATTACHMENT_IDS "
    "CONSOLIDATION_OUTAGE_FAILURES CONSOLIDATION_OUTAGE_AT TAGS"
).split()

UNIT_ID = "00000000-0000-0000-0000-000000000001"

_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
_BIND = re.compile(r":(\w+)")
# What is left of PostgreSQL once the rewriter ran: casts, ``$n`` binds, catalog names, ``now()``.
_PG_RESIDUE = re.compile(r"::\w+|\$\d+|\bpg_\w+|\bnow\(\)|\bregclass\b|\bregconfig\b|\bto_tsvector\b", re.IGNORECASE)


class _OracleConn:
    backend_type = "oracle"

    def __init__(
        self,
        archive_row: dict[str, Any] | None = None,
        *,
        catalog_visible: bool = True,
        archive_inserted: bool = True,
    ) -> None:
        self.statements: list[str] = []
        self.archive_args: tuple[Any, ...] | None = None
        self._archive_row = archive_row
        self._catalog_visible = catalog_visible
        self._archive_inserted = archive_inserted

    def _run(self, sql: str, args: tuple[Any, ...]) -> str:
        result = _rewrite_pg_to_oracle(sql)
        rewritten = result.query
        self.statements.append(rewritten)
        binds = set(_BIND.findall(_STRING_LITERAL.sub("''", rewritten)))
        expected = {str(i + 1) for i in range(len(args))}
        expected.update(f"ret_{i}" for i in range(len(result.returning_cols or ())))
        assert binds == expected
        if rewritten.lstrip().lower().startswith("insert into invalidated_memory_units"):
            assert result.returning_cols is None, "Oracle forbids RETURNING on INSERT ... SELECT"
        return rewritten

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        rewritten = self._run(sql, args)
        if "user_tab_columns" in rewritten.lower():
            # The login owns a different table with the same name.
            return [{"attname": "LOGIN_ONLY"}]
        if "all_tab_columns" in rewritten.lower():
            assert "owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')" in rewritten
            assert "table_name = 'MEMORY_UNITS' ORDER BY column_id" in rewritten
            return [{"attname": name} for name in ORACLE_COLUMNS] if self._catalog_visible else []
        return []

    async def fetchval(self, sql: str, *args: Any) -> Any:
        rewritten = self._run(sql, args).lstrip().lower()
        if rewritten.startswith("select id from invalidated_memory_units"):
            assert rewritten == "select id from invalidated_memory_units where id = :1 and bank_id = :2"
            assert args == (UNIT_ID, "bank-1")
            assert self.archive_args is not None
            return UNIT_ID if self._archive_inserted else None
        return None if rewritten.startswith("select causal_links") else UNIT_ID

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        self._run(sql, args)
        return self._archive_row

    async def execute(self, sql: str, *args: Any) -> str:
        rewritten = self._run(sql, args)
        if rewritten.startswith("INSERT INTO invalidated_memory_units"):
            self.archive_args = args
        return "OK"


class _FakeOps:
    async def delete_unit_links(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _archive_row() -> dict[str, Any]:
    return {
        "id": UNIT_ID,
        "text": "fact",
        "fact_type": "world",
        "context": None,
        "document_id": None,
        "chunk_id": None,
        "tags": [],
        "metadata": {},
        "proof_count": 1,
        "event_date": None,
        "occurred_start": None,
        "occurred_end": None,
        "mentioned_at": None,
        "created_at": None,
        "consolidated_at": None,
        "entity_ids": None,
    }


def _no_pg_residue(statements: list[str]) -> list[tuple[int, list[str]]]:
    return [
        (i, hits) for i, sql in enumerate(statements) if (hits := _PG_RESIDUE.findall(_STRING_LITERAL.sub("''", sql)))
    ]


@pytest.mark.asyncio
async def test_oracle_archive_columns_come_from_current_schema_without_the_two_omitted() -> None:
    conn = _OracleConn()

    cols = await writes._archive_columns(conn, lambda name: name)

    assert "all_tab_columns" in conn.statements[0].lower()
    assert "pg_attribute" not in conn.statements[0].lower()
    listed = [c.strip('"') for c in cols.split(", ")]
    # Oracle stores the names upper case; the archive has no embedding and no search_vector.
    assert "EMBEDDING" not in listed and "SEARCH_VECTOR" not in listed
    assert listed == [c for c in ORACLE_COLUMNS if c != "EMBEDDING"]


@pytest.mark.asyncio
async def test_postgres_archive_columns_still_use_pg_attribute() -> None:
    seen: list[str] = []

    class _PgConn:
        backend_type = "postgresql"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, str]]:
            seen.append(sql)
            return [{"attname": n} for n in ("id", "text", "embedding", "search_vector", "tags")]

    cols = await writes._archive_columns(_PgConn(), lambda name: name)

    assert "::regclass" in seen[0] and "pg_attribute" in seen[0]
    assert cols == '"id", "text", "tags"'


@pytest.mark.asyncio
async def test_oracle_invalidate_memory_sends_no_postgres_sql() -> None:
    conn = _OracleConn()

    with (
        patch("hindsight_api.engine.memories.pg.links.snapshot_causal_links", AsyncMock(return_value=[])),
        patch("hindsight_api.engine.memories.pg.graph._ops_for", return_value=_FakeOps()),
    ):
        ok = await writes.invalidate_memory(
            conn=conn, fq_table=lambda name: name, bank_id="bank-1", unit_id=UNIT_ID, reason="retired"
        )

    assert ok is True
    assert "all_tab_columns" in conn.statements[0].lower()
    insert = next(sql for sql in conn.statements if sql.startswith("INSERT INTO invalidated_memory_units"))
    assert '"EMBEDDING"' not in insert
    assert conn.archive_args == (UNIT_ID, "retired", [], "bank-1", "[]")
    verified = next(sql for sql in conn.statements if sql.startswith("SELECT id FROM invalidated_memory_units"))
    deleted = next(sql for sql in conn.statements if sql.startswith("DELETE FROM memory_units"))
    assert conn.statements.index(insert) < conn.statements.index(verified) < conn.statements.index(deleted)
    assert _no_pg_residue(conn.statements) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("catalog_visible", "archive_inserted", "error"),
    [(False, True, "No archive columns found"), (True, False, "Incomplete archive insert")],
)
async def test_oracle_invalidate_preserves_live_memory_when_archive_cannot_be_verified(
    catalog_visible: bool, archive_inserted: bool, error: str
) -> None:
    conn = _OracleConn(catalog_visible=catalog_visible, archive_inserted=archive_inserted)
    ops = _FakeOps()
    with (
        patch("hindsight_api.engine.memories.pg.links.snapshot_causal_links", AsyncMock(return_value=[])),
        patch("hindsight_api.engine.memories.pg.graph._ops_for", return_value=ops),
        patch.object(ops, "delete_unit_links", new_callable=AsyncMock) as delete_links,
        pytest.raises(RuntimeError, match=error),
    ):
        await writes.invalidate_memory(
            conn=conn, fq_table=lambda name: name, bank_id="bank-1", unit_id=UNIT_ID, reason="retired"
        )
    delete_links.assert_not_awaited()
    assert not any(sql.startswith("DELETE") for sql in conn.statements)
    if not catalog_visible:
        assert len(conn.statements) == 1


@pytest.mark.asyncio
async def test_oracle_restore_memory_sends_no_postgres_sql() -> None:
    conn = _OracleConn(archive_row=_archive_row())

    with (
        patch("hindsight_api.engine.memories.pg.graph._ops_for", return_value=_FakeOps()),
        patch("hindsight_api.engine.memories.pg.graph.enqueue_graph_maintenance_at_commit", AsyncMock()),
    ):
        restored = await writes.restore_memory(conn=conn, fq_table=lambda name: name, bank_id="bank-1", unit_id=UNIT_ID)

    assert restored is not None and restored.unit_id == UNIT_ID
    # No search_vector rebuild: the Oracle table has no such column and the native expression carries ``::regconfig``.
    assert not any("search_vector" in sql.lower() for sql in conn.statements)
    assert _no_pg_residue(conn.statements) == []
