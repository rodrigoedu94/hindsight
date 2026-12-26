"""Regression tests for the Oracle rename-bank schema restore: cancelled sessions, ROW MOVEMENT, clean sessions.

Updated 2026-12-26 21:42 UTC by Codex (LIN-547).
"""

from __future__ import annotations

import asyncio
import copy
import re
from dataclasses import dataclass, field, replace
from typing import Any

import pytest

from hindsight_api.admin import rename_oracle
from hindsight_api.admin.rename_oracle import (
    OracleRenameRequest,
    OracleSchemaRestoreError,
    OracleSessionTaintedError,
    fetch_rigid_bank_id_fks,
    rename_bank_oracle,
    run_rename_bank_oracle,
)
from hindsight_api.engine.db import oracle as oracle_db
from hindsight_api.engine.db.oracle import _rewrite_pg_to_oracle
from tests.test_oracle_rename_bank import (
    UUID_BANK_A,
    UUID_BANK_B,
    _ctx,
    _make_rename_harness,
    _StatefulOracleRenameHarness,
)
from tests.test_oracle_rename_bank_safety import _FakeSessions

_FK_DOCS = ("DOCUMENTS", "FK_DOCUMENTS_BANK")
_ADD_DOCS_DEFERRABLE = r'ADD CONSTRAINT "FK_DOCUMENTS_BANK" .* DEFERRABLE INITIALLY IMMEDIATE'
_FOREIGN_OWNER_REF = 'REFERENCES "OTHER$1"."BANKS"'


class _HarnessRawCursor:
    """Driver cursor that runs the SQL ``OracleConnection`` sends against the in-memory harness."""

    def __init__(self, raw: _HarnessRawConn) -> None:
        self._raw = raw
        self._rows: list[tuple[Any, ...]] = []
        self.description: list[tuple[str]] | None = None
        self.rowcount = 0

    async def execute(self, sql: str, _params: Any = None) -> None:
        self._raw.sql.append(sql)
        upper = " ".join(sql.split()).upper()
        if "SYS_CONTEXT" in upper:
            self.description = [("SCHEMA_NAME",)]
            self._rows = [("HINDSIGHT",)]
        elif upper.startswith("SELECT"):
            rows = await self._raw.harness.fetch(sql)
            columns = list(rows[0]) if rows else []
            self.description = [(col.upper(),) for col in columns]
            self._rows = [tuple(row[col] for col in columns) for row in rows]
        elif upper != "ALTER SESSION DISABLE PARALLEL DML":
            await self._raw.harness.execute(sql)

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def close(self) -> None:
        if self._raw.disconnected:
            raise ConnectionError("connection lost during cursor close")


@dataclass
class _HarnessRawConn:
    """python-oracledb ``AsyncConnection`` stand-in: one session over the shared harness catalog."""

    harness: _StatefulOracleRenameHarness
    sql: list[str] = field(default_factory=list)
    version: str = "23.26.4.1.0"
    disconnected: bool = False

    def cursor(self) -> _HarnessRawCursor:
        if self.disconnected:
            raise ConnectionError("cannot reuse disconnected session")
        return _HarnessRawCursor(self)

    async def commit(self) -> None:
        await self.harness.commit()

    async def rollback(self) -> None:
        await self.harness.rollback()

    async def close(self) -> None:
        await self.harness.close()


@dataclass
class _FakeOracledb:
    """Opens one ``_HarnessRawConn`` per session, all sharing ``source``'s catalog and rows."""

    source: _StatefulOracleRenameHarness
    opened: list[_HarnessRawConn] = field(default_factory=list)

    async def connect_async(self, **_kwargs: Any) -> _HarnessRawConn:
        session = _StatefulOracleRenameHarness(
            fks=self.source.fks,
            tables=self.source.tables,
            rows=self.source.rows,
            before_execute=self.source.before_execute,
        )
        raw = _HarnessRawConn(session)
        self.opened.append(raw)
        return raw


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True])
async def test_cancel_after_fk_drop_invalidates_real_connection_and_restores_on_clean_session(monkeypatch, disconnect):
    source = _make_rename_harness()
    source.fks[_FK_DOCS]["r_owner"] = "OTHER$1"
    fks_before = copy.deepcopy(source.fks)
    entered = asyncio.Event()

    async def _hold_deferrable_add(upper: str) -> None:
        if re.search(_ADD_DOCS_DEFERRABLE, upper):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                fake_oracledb.opened[0].disconnected = disconnect

    source.before_execute = _hold_deferrable_add
    fake_oracledb = _FakeOracledb(source)
    monkeypatch.setattr(rename_oracle, "_import_oracledb", lambda: fake_oracledb)
    monkeypatch.setattr(oracle_db, "_import_oracledb", lambda: fake_oracledb)
    request = OracleRenameRequest(
        db_url="oracle://u:p@localhost:1521/FREEPDB1",
        schema="public",
        old_bank_id=UUID_BANK_A,
        new_bank_id=UUID_BANK_B,
    )

    task = asyncio.create_task(run_rename_bank_oracle(request))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(fake_oracledb.opened) == 2
    dml_raw, clean_raw = fake_oracledb.opened
    assert getattr(dml_raw, "_closed_on_cancel", False) is True
    assert dml_raw.harness.closed and clean_raw.harness.closed
    assert any(_FOREIGN_OWNER_REF in sql for sql in dml_raw.sql)
    assert any(_FOREIGN_OWNER_REF in sql and "NOT DEFERRABLE" in sql for sql in clean_raw.sql)
    assert source.fks == fks_before
    assert source.tables["MEMORY_UNITS"]["row_movement"] is False


@pytest.mark.asyncio
async def test_row_movement_restore_failure_is_a_critical_restore_error():
    harness = _make_rename_harness()
    fks_before = copy.deepcopy(harness.fks)
    harness.failures = [("DISABLE ROW MOVEMENT", RuntimeError("ORA-00054: resource busy"))]

    with pytest.raises(OracleSchemaRestoreError, match="CRITICAL") as exc_info:
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=True))

    message = str(exc_info.value)
    assert "MEMORY_UNITS" in message and "ORA-00054" in message
    assert 'ALTER TABLE "MEMORY_UNITS" DISABLE ROW MOVEMENT' in message
    assert harness.fks == fks_before
    assert harness.tables["MEMORY_UNITS"]["row_movement"] is True


@pytest.mark.asyncio
async def test_fk_and_row_movement_failures_are_reported_together():
    harness = _make_rename_harness()
    harness.failures = [
        (r'ADD CONSTRAINT "FK_MU_DOCUMENT" .* NOT DEFERRABLE', RuntimeError("ORA-02298: parent keys not found")),
        ("DISABLE ROW MOVEMENT", RuntimeError("ORA-00054: resource busy")),
    ]

    with pytest.raises(OracleSchemaRestoreError) as exc_info:
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=True))

    message = str(exc_info.value)
    assert "MEMORY_UNITS.FK_MU_DOCUMENT" in message and "ORA-02298" in message
    assert 'ALTER TABLE "MEMORY_UNITS" DISABLE ROW MOVEMENT' in message and "ORA-00054" in message


@pytest.mark.asyncio
async def test_clean_session_configuration_failure_raises_restore_error_with_manual_sql():
    tainted = _make_rename_harness()
    tainted.fail_rollback = RuntimeError("DPY-4011: the database or network closed the connection")
    clean = _StatefulOracleRenameHarness(fks=tainted.fks, tables=tainted.tables, rows={})
    clean.failures = [("DDL_LOCK_TIMEOUT", RuntimeError("ORA-02248: invalid option for ALTER SESSION"))]
    sessions = _FakeSessions(clean)
    ctx = replace(_ctx(tainted, UUID_BANK_A, UUID_BANK_B, dry_run=True), sessions=sessions)

    with pytest.raises(OracleSchemaRestoreError, match="CRITICAL") as exc_info:
        await rename_bank_oracle(tainted, ctx)

    message = str(exc_info.value)
    assert "ORA-02248" in message
    assert 'ADD CONSTRAINT "FK_DOCUMENTS_BANK"' in message and "NOT DEFERRABLE" in message
    assert 'ALTER TABLE "MEMORY_UNITS" DISABLE ROW MOVEMENT' in message
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert not isinstance(exc_info.value, OracleSessionTaintedError)
    assert sessions.opened == 1 and sessions.closed == [tainted, clean] and clean.closed


def test_pg_param_rewrite_skips_quoted_identifiers_and_literals():
    query = (
        'ALTER TABLE "T" ADD CONSTRAINT "FK" FOREIGN KEY ("BANK_ID") REFERENCES "OTHER$1"."BANKS" ("BANK_ID")'
        " NOT DEFERRABLE NORELY ENABLE VALIDATE"
    )
    assert _rewrite_pg_to_oracle(query, supports_for_update_row_limit=True).query == query

    select = 'SELECT "A$1" FROM t WHERE x = $1 AND y = \'{"k": "v"}\' AND q = \'"\' AND z = $2'
    assert _rewrite_pg_to_oracle(select, supports_for_update_row_limit=True).query == (
        'SELECT "A$1" FROM t WHERE x = :1 AND y = \'{"k": "v"}\' AND q = \'"\' AND z = :2'
    )

    # An apostrophe in a comment must not pair with a later quote and hide "A$1" inside a fake literal.
    commented = "-- the owner's table\nSELECT \"A$1\" FROM t WHERE b = '\"' AND c = $1"
    assert _rewrite_pg_to_oracle(commented, supports_for_update_row_limit=True).query == (
        "-- the owner's table\nSELECT \"A$1\" FROM t WHERE b = '\"' AND c = :1"
    )


def test_pg_param_rewrite_leaves_dollar_digits_inside_string_literals():
    query = "SELECT 'cost is $1', 'it''s $2' FROM t WHERE name NOT LIKE 'BIN$0%' AND id = $1"
    assert _rewrite_pg_to_oracle(query, supports_for_update_row_limit=True).query == (
        "SELECT 'cost is $1', 'it''s $2' FROM t WHERE name NOT LIKE 'BIN$0%' AND id = :1"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", [None, "TENANT_A"])
async def test_fk_discovery_skips_recycle_bin_tables(owner: str | None):
    seen: list[str] = []

    class _RecordingConn:
        async def fetch(self, query: str, *_args: Any) -> list[dict[str, Any]]:
            seen.append(_rewrite_pg_to_oracle(query, supports_for_update_row_limit=True).query)
            return []

    await fetch_rigid_bank_id_fks(_RecordingConn(), owner=owner)
    await rename_oracle._current_bank_id_fks(_RecordingConn(), owner)

    assert len(seen) == 2
    assert all("AND c.table_name NOT LIKE 'BIN$%'" in sql for sql in seen)


@pytest.mark.asyncio
async def test_row_movement_table_missing_from_catalog_is_not_proven_restored():
    harness = _make_rename_harness()
    hidden: dict[str, dict[str, Any]] = {}

    async def _hide_table_then_fail(upper: str) -> None:
        if "DISABLE ROW MOVEMENT" in upper and "MEMORY_UNITS" in harness.tables:
            hidden["MEMORY_UNITS"] = harness.tables.pop("MEMORY_UNITS")

    harness.before_execute = _hide_table_then_fail
    harness.failures = [("DISABLE ROW MOVEMENT", RuntimeError("ORA-00054: resource busy"))]

    with pytest.raises(OracleSchemaRestoreError, match="MEMORY_UNITS ROW MOVEMENT"):
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=True))
    assert hidden["MEMORY_UNITS"]["row_movement"] is True
