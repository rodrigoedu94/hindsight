"""Curation archive round-trip on the Oracle backend must not leak PostgreSQL-only SQL.

``invalidate_memory`` and ``restore_memory`` read the column list of ``memory_units`` from the catalog. On PostgreSQL
that is ``pg_attribute`` with a ``::regclass`` cast; the Oracle SQL rewriter does not know ``regclass``, so the cast
reached the driver as an unbound ``:REGCLASS`` placeholder (DPY-4010) and every invalidation of a fact failed. The
revert path had a second leak of the same kind: ``::regconfig`` inside the native ``search_vector`` expression.

The fake connection below pushes every statement through the real PostgreSQL-to-Oracle rewriter and raises what
oracledb raises when a named placeholder has no value, so these tests fail on the original code without a database.
"""

from __future__ import annotations

import re
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from hindsight_api.engine.db.oracle import _rewrite_pg_to_oracle
from hindsight_api.engine.memories.pg import writes

# Representative Oracle dictionary columns, excluding hidden function-index columns.
ORACLE_COLUMNS = (
    "ID BANK_ID DOCUMENT_ID CHUNK_ID TEXT EMBEDDING CONTEXT EVENT_DATE OCCURRED_START OCCURRED_END MENTIONED_AT "
    "FACT_TYPE CONFIDENCE_SCORE CONSOLIDATED_AT OBSERVATION_SCOPES METADATA PROOF_COUNT SOURCE_MEMORY_IDS "
    "TEXT_SIGNALS CONSOLIDATION_FAILED_AT SEARCH_VECTOR EDITED_AT CREATED_AT UPDATED_AT ATTACHMENT_IDS "
    "CONSOLIDATION_OUTAGE_FAILURES CONSOLIDATION_OUTAGE_AT TAGS"
).split()

UNIT_ID = "00000000-0000-0000-0000-000000000001"

_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
_NAMED_BIND = re.compile(r":([A-Za-z_]\w*)")
# What is left of PostgreSQL once the rewriter ran: casts, ``$n`` binds, catalog names, ``now()``.
_PG_RESIDUE = re.compile(r"::\w+|\$\d+|\bpg_\w+|\bnow\(\)|\bregclass\b|\bregconfig\b|\bto_tsvector\b", re.IGNORECASE)


def _unbound_named_binds(sql: str) -> list[str]:
    """Named placeholders oracledb would reject; ``:ret_N`` is the RETURNING out-bind the connection layer supplies."""
    names = _NAMED_BIND.findall(_STRING_LITERAL.sub("''", sql))
    return [n for n in names if not re.fullmatch(r"ret_\d+", n)]


class _OracleConn:
    backend_type = "oracle"

    def __init__(self, archive_row: dict[str, Any] | None = None) -> None:
        self.statements: list[str] = []
        self._archive_row = archive_row

    def _run(self, sql: str) -> str:
        rewritten = _rewrite_pg_to_oracle(sql).query
        self.statements.append(rewritten)
        unbound = _unbound_named_binds(rewritten)
        if unbound:
            raise RuntimeError(
                f'DPY-4010: a bind variable replacement value for placeholder ":{unbound[0].upper()}" was not provided'
            )
        return rewritten

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if "all_tab_columns" in self._run(sql).lower():
            return [{"attname": name} for name in ORACLE_COLUMNS]
        if "SELECT id FROM" in sql:
            unit_ids = args[1] if "WHERE bank_id = $1 AND" in sql else args[0]
            return [{"id": unit_id} for unit_id in unit_ids]
        return []

    async def executemany(self, sql: str, rows: list[tuple]) -> None:
        if "INSERT INTO invalidated_memory_units" in sql:
            self.archive_rows = rows
        self._run(sql)

    async def fetchval(self, sql: str, *args: Any) -> Any:
        rewritten = self._run(sql)
        return None if rewritten.lstrip().lower().startswith("select causal_links") else UNIT_ID

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        self._run(sql)
        return self._archive_row

    async def execute(self, sql: str, *args: Any) -> str:
        self._run(sql)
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
async def test_oracle_archive_columns_come_from_all_tab_columns_without_the_two_omitted() -> None:
    conn = _OracleConn()

    cols = await writes._archive_columns(conn, lambda name: name)

    assert "all_tab_columns" in conn.statements[0].lower()
    assert "owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')" in conn.statements[0]
    assert "pg_attribute" not in conn.statements[0].lower()
    listed = [c.strip('"') for c in cols.split(", ")]
    # Oracle stores the names upper case; the archive has no embedding and no search_vector.
    assert "SEARCH_VECTOR" in ORACLE_COLUMNS
    assert "EMBEDDING" not in listed and "SEARCH_VECTOR" not in listed
    assert listed == [c for c in ORACLE_COLUMNS if c not in {"EMBEDDING", "SEARCH_VECTOR"}]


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

    with patch("hindsight_api.engine.memories.pg.graph._ops_for", return_value=_FakeOps()):
        ok = await writes.invalidate_memory(
            conn=conn, fq_table=lambda name: name, bank_id="bank-1", unit_id=UNIT_ID, reason="retired"
        )

    assert ok is True
    assert "all_tab_columns" in conn.statements[0].lower()
    insert = next(sql for sql in conn.statements if sql.startswith("INSERT INTO invalidated_memory_units"))
    assert "RETURNING" not in insert.upper()
    assert any("JSON_TABLE" in sql.upper() and "causal_links" in sql for sql in conn.statements)
    assert '"EMBEDDING"' not in insert and '"SEARCH_VECTOR"' not in insert
    assert _no_pg_residue(conn.statements) == []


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


@pytest.mark.asyncio
async def test_missing_catalog_stops_before_writing():
    conn = _OracleConn()
    with patch.object(conn, "fetch", AsyncMock(return_value=[])), pytest.raises(RuntimeError, match="memory_units"):
        await writes.invalidate_memory(conn=conn, fq_table=str, bank_id="b", unit_id=UNIT_ID, reason=None)
    assert not conn.statements


@pytest.mark.asyncio
async def test_incomplete_archive_stops_before_deleting_live_facts():
    class Partial(_OracleConn):
        async def fetch(self, sql, *args):
            if "FROM invalidated_memory_units" in sql and "SELECT id" in sql:
                return [{"id": UNIT_ID}]
            return await super().fetch(sql, *args)

    conn = Partial()
    ids = [UNIT_ID, "00000000-0000-0000-0000-000000000002"]
    with pytest.raises(RuntimeError, match="archive"):
        await writes.invalidate_memories(conn=conn, fq_table=str, bank_id="b", unit_ids=ids, reason=None)
    assert [row[0] for row in conn.archive_rows] == ids
    assert not any("DELETE FROM" in sql for sql in conn.statements)


@pytest.mark.asyncio
async def test_oracle_transfers_the_causal_edge_to_both_archive_rows():
    import json

    peer = "00000000-0000-0000-0000-000000000002"
    edge = {"from_unit_id": UNIT_ID, "to_unit_id": peer, "link_type": "caused_by", "weight": 0.5}

    class Connected(_OracleConn):
        async def fetch(self, sql, *args):
            if "JSON_TABLE" in sql:
                assert "jsonb_to_recordset" not in self._run(sql)
                return [edge]
            return await super().fetch(sql, *args)

    conn = Connected()
    with patch("hindsight_api.engine.memories.pg.graph._ops_for", return_value=_FakeOps()):
        moved = await writes.invalidate_memories(
            conn=conn, fq_table=str, bank_id="b", unit_ids=[peer, UNIT_ID, peer], reason=None
        )
    assert moved == [UNIT_ID, peer]
    assert [json.loads(row[-1]) for row in conn.archive_rows] == [[edge], [edge]]
