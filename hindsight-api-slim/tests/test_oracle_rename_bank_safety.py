"""Regression tests for Oracle rename-bank safety: FK restore (B1), tainted sessions (B2), FK metadata (B3)."""

from __future__ import annotations

import asyncio
import copy
import re
from dataclasses import dataclass, field, replace
from typing import Any

import pytest

from hindsight_api.admin.rename_oracle import (
    OracleAdminSession,
    OracleSchemaRestoreError,
    OracleSessionTaintedError,
    RenameBankError,
    rename_bank_oracle,
)
from tests.test_oracle_rename_bank import (
    UUID_BANK_A,
    UUID_BANK_B,
    _ctx,
    _make_rename_harness,
    _StatefulOracleRenameHarness,
)

_FK_DOCS = ("DOCUMENTS", "FK_DOCUMENTS_BANK")
_ADD_DOCS_DEFERRABLE = r'ADD CONSTRAINT "FK_DOCUMENTS_BANK" .* DEFERRABLE INITIALLY IMMEDIATE'
_ADD_DOCS_RIGID = r'ADD CONSTRAINT "FK_DOCUMENTS_BANK" .* NOT DEFERRABLE'


@dataclass
class _FakeSessions:
    clean: _StatefulOracleRenameHarness
    opened: int = 0
    closed: list[Any] = field(default_factory=list)

    async def open(self) -> OracleAdminSession:
        self.opened += 1
        return OracleAdminSession(conn=self.clean, raw_conn=self.clean)

    async def close(self, raw_conn: Any) -> None:
        self.closed.append(raw_conn)
        await raw_conn.close()


def _ddl_after_first_dml(harness: _StatefulOracleRenameHarness) -> list[str]:
    first_dml = next(i for i, sql in enumerate(harness.executed) if sql.startswith(("DELETE", "UPDATE")))
    return [sql for sql in harness.executed[first_dml:] if sql.startswith("ALTER TABLE")]


def _is_rigid_add_fk(upper: str) -> bool:
    return "ADD CONSTRAINT" in upper and "NOT DEFERRABLE" in upper


@pytest.mark.asyncio
async def test_b1_fk_dropped_then_cancelled_and_unrestorable_raises_critical_error():
    harness = _make_rename_harness()
    fks_before = copy.deepcopy(harness.fks)
    rows_before = copy.deepcopy(harness.rows)
    harness.failures = [
        (_ADD_DOCS_DEFERRABLE, asyncio.CancelledError()),
        (_ADD_DOCS_RIGID, RuntimeError("ORA-02298: cannot validate - parent keys not found")),
    ]

    with pytest.raises(OracleSchemaRestoreError, match="CRITICAL") as exc_info:
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=False))

    message = str(exc_info.value)
    assert "DOCUMENTS.FK_DOCUMENTS_BANK" in message and "ORA-02298" in message
    assert 'ADD CONSTRAINT "FK_DOCUMENTS_BANK"' in message and "NOT DEFERRABLE" in message
    assert len([sql for sql in harness.executed if re.search(_ADD_DOCS_RIGID, sql)]) == 2
    assert _FK_DOCS not in harness.fks
    assert {k: v for k, v in harness.fks.items() if k != _FK_DOCS} == {
        k: v for k, v in fks_before.items() if k != _FK_DOCS
    }
    assert harness.tables["MEMORY_UNITS"]["row_movement"] is False
    assert harness.commits == 0 and harness.rows == rows_before


@pytest.mark.asyncio
async def test_b1_fk_dropped_then_transient_restore_error_recovers_on_retry():
    harness = _make_rename_harness()
    fks_before = copy.deepcopy(harness.fks)
    harness.failures = [(_ADD_DOCS_DEFERRABLE, asyncio.CancelledError())]
    failed_once = False

    async def _fail_first_restore(upper: str) -> None:
        nonlocal failed_once
        if not failed_once and re.search(_ADD_DOCS_RIGID, upper):
            failed_once = True
            raise RuntimeError("ORA-00054: resource busy")

    harness.before_execute = _fail_first_restore

    with pytest.raises(asyncio.CancelledError):
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=False))

    assert failed_once
    assert len([sql for sql in harness.executed if re.search(_ADD_DOCS_RIGID, sql)]) == 2
    assert harness.fks == fks_before
    assert harness.tables["MEMORY_UNITS"]["row_movement"] is False


@pytest.mark.asyncio
async def test_b1_never_returns_success_when_fk_restore_cannot_be_proven():
    harness = _make_rename_harness()
    harness.failures = [(r'ADD CONSTRAINT "FK_MU_DOCUMENT" .* NOT DEFERRABLE', RuntimeError("ORA-00054: busy"))]

    with pytest.raises(OracleSchemaRestoreError, match="MEMORY_UNITS.FK_MU_DOCUMENT"):
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=False))
    assert harness.commits == 1
    assert ("MEMORY_UNITS", "FK_MU_DOCUMENT") not in harness.fks


@pytest.mark.asyncio
async def test_b1_restore_finishes_through_cancellation_then_reraises_it():
    harness = _make_rename_harness()
    fks_before = copy.deepcopy(harness.fks)
    entered, gate = asyncio.Event(), asyncio.Event()

    async def _hold_first_restore(upper: str) -> None:
        if entered.is_set() or not _is_rigid_add_fk(upper):
            return
        entered.set()
        await gate.wait()

    harness.before_execute = _hold_first_restore
    task = asyncio.create_task(rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=True)))
    await entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    gate.set()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert harness.fks == fks_before
    assert harness.tables["MEMORY_UNITS"]["row_movement"] is False


@pytest.mark.asyncio
async def test_b2_dry_run_rollback_failure_never_runs_ddl_on_the_dml_session():
    tainted = _make_rename_harness()
    fks_before = copy.deepcopy(tainted.fks)
    rows_before = copy.deepcopy(tainted.rows)
    tainted.fail_rollback = RuntimeError("DPY-4011: the database or network closed the connection")
    clean = _StatefulOracleRenameHarness(fks=tainted.fks, tables=tainted.tables, rows={})
    sessions = _FakeSessions(clean)
    ctx = replace(_ctx(tainted, UUID_BANK_A, UUID_BANK_B, dry_run=True), sessions=sessions)

    with pytest.raises(OracleSessionTaintedError, match="rollback"):
        await rename_bank_oracle(tainted, ctx)

    assert _ddl_after_first_dml(tainted) == []
    assert tainted.implicit_commits == 0 and tainted.commits == 0
    assert tainted.closed and tainted.rows == rows_before
    assert sessions.opened == 1 and sessions.closed == [tainted, clean] and clean.closed
    assert clean.ddl_lock_timeout == 5
    assert any(re.search(_ADD_DOCS_RIGID, sql) for sql in clean.executed)
    assert tainted.fks == fks_before
    assert tainted.tables["MEMORY_UNITS"]["row_movement"] is False

    orphan = _make_rename_harness()
    orphan.fail_rollback = RuntimeError("DPY-4011: the database or network closed the connection")
    with pytest.raises(OracleSchemaRestoreError, match="no clean session"):
        await rename_bank_oracle(orphan, _ctx(orphan, UUID_BANK_A, UUID_BANK_B, dry_run=True))
    assert _ddl_after_first_dml(orphan) == []
    assert orphan.implicit_commits == 0 and orphan.commits == 0


@pytest.mark.asyncio
async def test_b2_commit_failure_taints_session_and_restores_on_clean_session():
    tainted = _make_rename_harness()
    fks_before = copy.deepcopy(tainted.fks)
    tainted.fail_commit = RuntimeError("DPY-4011: the database or network closed the connection")
    clean = _StatefulOracleRenameHarness(fks=tainted.fks, tables=tainted.tables, rows={})
    sessions = _FakeSessions(clean)
    ctx = replace(_ctx(tainted, UUID_BANK_A, UUID_BANK_B, dry_run=False), sessions=sessions)

    with pytest.raises(OracleSessionTaintedError, match="commit"):
        await rename_bank_oracle(tainted, ctx)

    assert _ddl_after_first_dml(tainted) == []
    assert tainted.implicit_commits == 0 and tainted.commits == 0
    assert tainted.closed
    assert sessions.opened == 1 and sessions.closed == [tainted, clean] and clean.closed
    assert tainted.fks == fks_before
    assert tainted.tables["MEMORY_UNITS"]["row_movement"] is False


@pytest.mark.asyncio
async def test_b3_preserves_foreign_r_owner_novalidate_and_rely():
    harness = _make_rename_harness()
    harness.fks[_FK_DOCS].update(r_owner="OTHER", validated="NOT VALIDATED", rely="RELY")
    fks_before = copy.deepcopy(harness.fks)

    await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=False))

    prefix = 'ALTER TABLE "DOCUMENTS" ADD CONSTRAINT "FK_DOCUMENTS_BANK" FOREIGN KEY ("BANK_ID") '
    references = 'REFERENCES "OTHER"."BANKS" ("BANK_ID") ON DELETE CASCADE'
    assert [sql for sql in harness.executed if sql.startswith(prefix)] == [
        f"{prefix}{references} DEFERRABLE INITIALLY IMMEDIATE RELY ENABLE NOVALIDATE",
        f"{prefix}{references} NOT DEFERRABLE RELY ENABLE NOVALIDATE",
    ]
    assert harness.fks == fks_before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [{"delete_rule": "SET DEFAULT"}, {"validated": "UNKNOWN"}, {"status": "X"}, {"rely": "UNKNOWN"}],
)
async def test_b3_refuses_unsupported_fk_state_before_any_ddl(override: dict[str, str]):
    harness = _make_rename_harness()
    harness.fks[_FK_DOCS].update(override)

    with pytest.raises(RenameBankError, match="cannot recreate foreign key.*nothing was changed"):
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=False))
    assert not [sql for sql in harness.executed if sql.startswith("ALTER TABLE")]
