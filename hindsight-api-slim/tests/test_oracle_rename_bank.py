"""Tests for Oracle 26ai compatibility of hindsight-admin rename-bank and pg/admin helpers.

Updated 2026-12-26 21:32 UTC by Codex (LIN-547).
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
from typer.testing import CliRunner

from hindsight_api.admin import cli as admin_cli
from hindsight_api.admin import rename_oracle
from hindsight_api.admin.cli import RenameBankError, _run_rename_bank
from hindsight_api.admin.rename_oracle import (
    OracleBankTable,
    OracleFileMoveSpec,
    OracleForeignKey,
    OracleRenameContext,
    OracleRenameRequest,
    fetch_bank_id_tables,
    fetch_rigid_bank_id_fks,
    move_bank_files_oracle,
    rename_bank_oracle,
    run_rename_bank_oracle,
)
from hindsight_api.engine.db import oracle as oracle_db
from hindsight_api.engine.db.oracle import OracleLiteralStr
from hindsight_api.engine.memories.pg import admin as pg_admin

UUID_BANK_A = "550e8400-e29b-41d4-a716-446655440000"
UUID_BANK_B = "660e8400-e29b-41d4-a716-446655440001"

_RE_TIMEOUT = re.compile(r"^ALTER SESSION SET DDL_LOCK_TIMEOUT = (\d+)$")
_RE_ROW_MOVEMENT = re.compile(r'^ALTER TABLE (?:"[^"]+"\.)?"([^"]+)" (ENABLE|DISABLE) ROW MOVEMENT$')
_RE_DROP_FK = re.compile(r'^ALTER TABLE (?:"[^"]+"\.)?"([^"]+)" DROP CONSTRAINT "([^"]+)"$')
_RE_ADD_FK = re.compile(
    r'^ALTER TABLE (?:"[^"]+"\.)?"([^"]+)" ADD CONSTRAINT "([^"]+)" '
    r'FOREIGN KEY \(([^)]+)\) REFERENCES (?:"([^"]+)"\.)?"([^"]+)" \(([^)]+)\)'
    r"(?: ON DELETE (CASCADE|SET NULL))? (DEFERRABLE INITIALLY IMMEDIATE|NOT DEFERRABLE) "
    r"(RELY|NORELY) (ENABLE|DISABLE) (VALIDATE|NOVALIDATE)$"
)
_RE_UPDATE_BANK = re.compile(r'^UPDATE "([^"]+)" SET BANK_ID = \$1 WHERE BANK_ID = \$2$')


@pytest.mark.asyncio
async def test_pg_admin_bank_file_keys_uses_escaped_like_on_oracle_and_starts_with_on_pg():
    oracle_calls: list[tuple[str, tuple[Any, ...]]] = []
    pg_calls: list[tuple[str, tuple[Any, ...]]] = []

    class _OracleStub:
        backend_type = "oracle"

        async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
            oracle_calls.append((query, args))
            return []

        async def execute(self, query: str, *args: Any) -> str:
            oracle_calls.append((query, args))
            return "UPDATE 2"

    class _PgStub:
        backend_type = "postgresql"

        async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
            pg_calls.append((query, args))
            return []

    prefix = "tenants/public/banks/a%2Fb_c\\d/"
    await pg_admin.bank_file_keys(
        conn=_OracleStub(),
        fq_table_explicit=lambda t, s: f'"{s}".{t}',
        schema="public",
        bank_id=UUID_BANK_A,
        prefix=prefix,
    )
    ora_sql, ora_args = oracle_calls[0]
    assert "starts_with" not in ora_sql.lower()
    assert "LIKE $2 ESCAPE '\\'" in ora_sql
    assert isinstance(ora_args[0], OracleLiteralStr) and ora_args[0] == UUID_BANK_A
    assert ora_args[1] == "tenants/public/banks/a\\%2Fb\\_c\\\\d/%"

    moved = await pg_admin.move_bank_id(
        conn=_OracleStub(),
        fq_table_explicit=lambda t, s: f'"{s}".{t}',
        schema="public",
        tables=["BANKS", "MEMORY_UNITS"],
        old_bank_id=UUID_BANK_A,
        new_bank_id=UUID_BANK_B,
    )
    assert moved == {"banks": 2, "memory_units": 2}

    await pg_admin.bank_file_keys(
        conn=_PgStub(),
        fq_table_explicit=lambda t, s: f'"{s}".{t}',
        schema="public",
        bank_id="bank-1",
        prefix=prefix,
    )
    pg_sql, pg_args = pg_calls[0]
    assert "starts_with(storage_key, $2)" in pg_sql
    assert "starts_with(file_storage_key, $2)" in pg_sql
    assert pg_args == ("bank-1", prefix)


def test_oracle_fk_ddl_builder_preserves_composite_columns_delete_rules_and_status():
    fk_cascade = OracleForeignKey(
        table_name="KB_PASSAGE_VECTORS",
        constraint_name="FK_KB_PVEC_PASSAGE",
        columns=("BANK_ID", "DOCUMENT_ID", "IDX"),
        r_owner="HINDSIGHT",
        r_table_name="KB_PASSAGES",
        r_columns=("BANK_ID", "DOCUMENT_ID", "IDX"),
        delete_rule="CASCADE",
        status="ENABLED",
    )
    assert fk_cascade.drop_constraint_sql() == 'ALTER TABLE "KB_PASSAGE_VECTORS" DROP CONSTRAINT "FK_KB_PVEC_PASSAGE"'
    assert fk_cascade.add_constraint_sql("DEFERRABLE INITIALLY IMMEDIATE") == (
        'ALTER TABLE "KB_PASSAGE_VECTORS" ADD CONSTRAINT "FK_KB_PVEC_PASSAGE" '
        'FOREIGN KEY ("BANK_ID", "DOCUMENT_ID", "IDX") '
        'REFERENCES "HINDSIGHT"."KB_PASSAGES" ("BANK_ID", "DOCUMENT_ID", "IDX") '
        "ON DELETE CASCADE DEFERRABLE INITIALLY IMMEDIATE NORELY ENABLE VALIDATE"
    )

    fk_no_action = OracleForeignKey(
        table_name="AUDIT_LOG",
        constraint_name="FK_AUDIT_BANK",
        columns=("BANK_ID",),
        r_owner="TENANT_A",
        r_table_name="BANKS",
        r_columns=("BANK_ID",),
        delete_rule="NO ACTION",
        status="DISABLED",
        owner="TENANT_A",
        validated="NOT VALIDATED",
    )
    ddl = fk_no_action.add_constraint_sql("NOT DEFERRABLE")
    assert "ON DELETE" not in ddl
    assert '"TENANT_A"."AUDIT_LOG"' in ddl
    assert 'REFERENCES "TENANT_A"."BANKS"' in ddl
    assert ddl.endswith("NOT DEFERRABLE NORELY DISABLE NOVALIDATE")


def _fk_meta(columns: tuple[str, ...], r_table: str, r_columns: tuple[str, ...], **overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "columns": columns,
        "r_owner": "HINDSIGHT",
        "r_table_name": r_table,
        "r_columns": r_columns,
        "delete_rule": "CASCADE",
        "status": "ENABLED",
        "validated": "VALIDATED",
        "rely": None,
        "deferrable": "NOT DEFERRABLE",
    }
    meta.update(overrides)
    return meta


@dataclass
class _StatefulOracleRenameHarness:
    """In-memory Oracle session: FK catalog, row movement, tx state, rows, implicit DDL commits."""

    fks: dict[tuple[str, str], dict[str, Any]]
    tables: dict[str, dict[str, Any]]
    rows: dict[str, list[dict[str, Any]]]
    failures: list[tuple[str, BaseException]] = field(default_factory=list)
    fail_commit: BaseException | None = None
    fail_rollback: BaseException | None = None
    before_execute: Callable[[str], Awaitable[None]] | None = None
    executed: list[str] = field(default_factory=list)
    constraints_deferred: bool = False
    ddl_lock_timeout: int | None = None
    current_schema: str = "HINDSIGHT"
    commits: int = 0
    rollbacks: int = 0
    implicit_commits: int = 0
    closed: bool = False
    _tx_snapshot: dict[str, list[dict[str, Any]]] | None = None

    @property
    def backend_type(self) -> str:
        return "oracle"

    def _begin_if_needed(self) -> None:
        if self._tx_snapshot is None:
            self._tx_snapshot = {t: [dict(r) for r in rs] for t, rs in self.rows.items()}

    async def commit(self) -> None:
        if self.fail_commit is not None:
            raise self.fail_commit
        self.commits += 1
        self.constraints_deferred = False
        self._tx_snapshot = None

    async def rollback(self) -> None:
        if self.fail_rollback is not None:
            raise self.fail_rollback
        self.rollbacks += 1
        if self._tx_snapshot is not None:
            self.rows = self._tx_snapshot
            self._tx_snapshot = None
        self.constraints_deferred = False

    async def close(self) -> None:
        """Closing an Oracle session rolls back its uncommitted transaction server-side."""
        self.closed = True
        if self._tx_snapshot is not None:
            self.rows = self._tx_snapshot
            self._tx_snapshot = None

    def _fk_catalog_rows(self, *, rigid_only: bool) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for (tbl, cname), meta in sorted(self.fks.items()):
            if "BANK_ID" not in meta["columns"]:
                continue
            if rigid_only and meta["deferrable"] != "NOT DEFERRABLE":
                continue
            for pos, (col, rcol) in enumerate(zip(meta["columns"], meta["r_columns"], strict=True), start=1):
                out.append(
                    {
                        "table_name": tbl,
                        "constraint_name": cname,
                        "delete_rule": meta["delete_rule"],
                        "status": meta["status"],
                        "validated": meta["validated"],
                        "rely": meta["rely"],
                        "deferrable": meta["deferrable"],
                        "r_owner": meta["r_owner"],
                        "r_table_name": meta["r_table_name"],
                        "column_name": col,
                        "r_column_name": rcol,
                        "position": pos,
                    }
                )
        return out

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        assert not self.closed, "query on a closed session"
        upper = " ".join(query.split()).upper()
        if "FROM USER_CONSTRAINTS C" in upper or "FROM ALL_CONSTRAINTS C" in upper:
            return self._fk_catalog_rows(rigid_only="C.DEFERRABLE = 'NOT DEFERRABLE'" in upper)
        if "FROM USER_TAB_COLUMNS C" in upper or "FROM ALL_TAB_COLUMNS C" in upper:
            return [
                {
                    "table_name": tname,
                    "partitioned": "YES" if meta["partitioned"] else "NO",
                    "row_movement": "ENABLED" if meta["row_movement"] else "DISABLED",
                }
                for tname, meta in sorted(self.tables.items())
            ]
        raise AssertionError(f"Unexpected fetch: {query} {args}")

    def _count_active_ops(self, bank_id: str) -> int:
        return sum(
            1
            for r in self.rows["ASYNC_OPERATIONS"]
            if r["bank_id"] == bank_id and r["status"] in ("pending", "processing")
        )

    async def set_current_schema(self, schema: str) -> None:
        self.current_schema = schema

    async def fetchrow(self, query: str) -> dict[str, str]:
        schemas = {
            "SELECT SYS_CONTEXT('USERENV', 'SESSION_USER') AS schema_name FROM DUAL": "HINDSIGHT",
            "SELECT SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AS schema_name FROM DUAL": self.current_schema,
        }
        return {"schema_name": schemas[query]}

    async def fetchval(self, query: str, *args: Any) -> Any:
        upper = " ".join(query.split()).upper()
        key = args[0]
        assert isinstance(key, OracleLiteralStr)
        if "SELECT 1 FROM BANKS WHERE BANK_ID = $1" in upper:
            return 1 if any(r["bank_id"] == key for r in self.rows["BANKS"]) else None
        if "SELECT BANK_ID FROM BANK_ALIASES WHERE ALIAS = $1" in upper:
            return next((r["bank_id"] for r in self.rows["BANK_ALIASES"] if r["alias"] == key), None)
        if "SELECT COUNT(*) FROM ASYNC_OPERATIONS" in upper:
            return self._count_active_ops(key)
        raise AssertionError(f"Unexpected fetchval: {query} {args}")

    def _verify_immediate_fks(self) -> None:
        live_banks = {r["bank_id"] for r in self.rows["BANKS"]}
        for tname, trows in self.rows.items():
            if tname != "BANKS":
                assert all(r["bank_id"] in live_banks for r in trows), f"Orphan FK row in {tname}"

    def _exec_add_fk(self, match: re.Match[str]) -> str:
        tbl, cname, cols_s, r_owner, rtbl, rcols_s, del_rule, defer_clause, rely, enable, validate = match.groups()
        key = (tbl, cname)
        assert key not in self.fks, f"Duplicate FK {key}"
        self.fks[key] = _fk_meta(
            tuple(c.strip().strip('"') for c in cols_s.split(",")),
            rtbl,
            tuple(c.strip().strip('"') for c in rcols_s.split(",")),
            r_owner=r_owner or "HINDSIGHT",
            delete_rule=del_rule or "NO ACTION",
            status="ENABLED" if enable == "ENABLE" else "DISABLED",
            validated="VALIDATED" if validate == "VALIDATE" else "NOT VALIDATED",
            rely="RELY" if rely == "RELY" else None,
            deferrable="DEFERRABLE" if defer_clause.startswith("DEFERRABLE") else "NOT DEFERRABLE",
        )
        return "ALTER 0"

    def _exec_update_bank(self, tname: str, args: tuple[Any, ...]) -> str:
        self._begin_if_needed()
        new_id, old_id = args
        assert isinstance(new_id, OracleLiteralStr) and isinstance(old_id, OracleLiteralStr)
        if self.tables[tname]["partitioned"] and not self.tables[tname]["row_movement"]:
            raise RuntimeError("ORA-14402: updating partition key column would cause a partition change")
        assert self.constraints_deferred, "UPDATE ran without SET CONSTRAINTS ALL DEFERRED"
        count = 0
        for row in self.rows[tname]:
            if row["bank_id"] == old_id:
                row["bank_id"] = str(new_id)
                count += 1
        return f"UPDATE {count}"

    def _exec_ddl(self, upper: str) -> str | None:
        if upper == 'ALTER SESSION SET CURRENT_SCHEMA = "HINDSIGHT"':
            self.current_schema = "HINDSIGHT"
            return "ALTER 0"
        if m_timeout := _RE_TIMEOUT.match(upper):
            self.ddl_lock_timeout = int(m_timeout.group(1))
            return "ALTER 0"
        if upper.startswith("ALTER TABLE") and self._tx_snapshot is not None:
            # Oracle commits the session's pending transaction before any DDL.
            self.implicit_commits += 1
            self._tx_snapshot = None
        if m_rm := _RE_ROW_MOVEMENT.match(upper):
            self.tables[m_rm.group(1)]["row_movement"] = m_rm.group(2) == "ENABLE"
            return "ALTER 0"
        if m_drop := _RE_DROP_FK.match(upper):
            del self.fks[(m_drop.group(1), m_drop.group(2))]
            return "ALTER 0"
        if m_add := _RE_ADD_FK.match(upper):
            return self._exec_add_fk(m_add)
        return None

    def _exec_constraints_mode(self, upper: str) -> str | None:
        if upper == "SET CONSTRAINTS ALL DEFERRED":
            assert all(meta["deferrable"] == "DEFERRABLE" for meta in self.fks.values())
            self.constraints_deferred = True
            return "SET 0"
        if upper == "SET CONSTRAINTS ALL IMMEDIATE":
            self.constraints_deferred = False
            self._verify_immediate_fks()
            return "SET 0"
        return None

    def _exec_dml(self, upper: str, args: tuple[Any, ...]) -> str | None:
        if upper.startswith("DELETE FROM BANK_ALIASES WHERE ALIAS = $1"):
            self._begin_if_needed()
            before = len(self.rows["BANK_ALIASES"])
            self.rows["BANK_ALIASES"] = [r for r in self.rows["BANK_ALIASES"] if r["alias"] != args[0]]
            return f"DELETE {before - len(self.rows['BANK_ALIASES'])}"
        if m_upd := _RE_UPDATE_BANK.match(upper):
            return self._exec_update_bank(m_upd.group(1), args)
        return None

    def _raise_if_injected_failure(self, upper: str) -> None:
        for pattern, exc in self.failures:
            if re.search(pattern, upper):
                raise exc

    def _dispatch_statement(self, query: str, upper: str, args: tuple[Any, ...]) -> str:
        for result in (self._exec_ddl(upper), self._exec_constraints_mode(upper), self._exec_dml(upper, args)):
            if result is not None:
                return result
        raise AssertionError(f"Unexpected execute: {query} {args}")

    async def execute(self, query: str, *args: Any) -> str:
        assert not self.closed, "statement on a closed session"
        upper = " ".join(query.split()).upper()
        self.executed.append(upper)
        if self.before_execute is not None:
            await self.before_execute(upper)
        self._raise_if_injected_failure(upper)
        return self._dispatch_statement(query, upper, args)


def _make_rename_harness() -> _StatefulOracleRenameHarness:
    return _StatefulOracleRenameHarness(
        fks={
            ("DOCUMENTS", "FK_DOCUMENTS_BANK"): _fk_meta(("BANK_ID",), "BANKS", ("BANK_ID",)),
            ("MEMORY_UNITS", "FK_MU_DOCUMENT"): _fk_meta(("DOCUMENT_ID", "BANK_ID"), "DOCUMENTS", ("ID", "BANK_ID")),
            ("BANK_ALIASES", "FK_BANK_ALIASES_BANK"): _fk_meta(("BANK_ID",), "BANKS", ("BANK_ID",)),
        },
        tables={
            "ASYNC_OPERATIONS": {"partitioned": False, "row_movement": False},
            "BANKS": {"partitioned": False, "row_movement": False},
            "BANK_ALIASES": {"partitioned": False, "row_movement": False},
            "DOCUMENTS": {"partitioned": False, "row_movement": False},
            "MEMORY_UNITS": {"partitioned": True, "row_movement": False},
        },
        rows={
            "BANKS": [{"bank_id": UUID_BANK_A}, {"bank_id": "bystander"}],
            "DOCUMENTS": [{"id": "doc-1", "bank_id": UUID_BANK_A}, {"id": "doc-2", "bank_id": "bystander"}],
            "MEMORY_UNITS": [
                {"id": "mu-1", "document_id": "doc-1", "bank_id": UUID_BANK_A},
                {"id": "mu-2", "document_id": "doc-2", "bank_id": "bystander"},
            ],
            "BANK_ALIASES": [
                {"alias": UUID_BANK_B, "bank_id": UUID_BANK_A},
                {"alias": "keep-alias", "bank_id": UUID_BANK_A},
            ],
            "ASYNC_OPERATIONS": [{"operation_id": "op-1", "bank_id": UUID_BANK_A, "status": "completed"}],
        },
    )


def _ctx(harness: _StatefulOracleRenameHarness, old: str, new: str, *, dry_run: bool) -> OracleRenameContext:
    return OracleRenameContext(
        raw_conn=harness, schema_label="HINDSIGHT", owner=None, old_bank_id=old, new_bank_id=new, dry_run=dry_run
    )


@pytest.mark.asyncio
async def test_rename_bank_oracle_dry_run_and_live_move_restore_fks_and_row_movement():
    harness = _make_rename_harness()
    fks_before = {k: dict(v) for k, v in harness.fks.items()}

    dry_moved = await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=True))
    assert dry_moved == {"async_operations": 1, "bank_aliases": 1, "banks": 1, "documents": 1, "memory_units": 1}
    assert harness.rollbacks == 1 and harness.commits == 0
    assert harness.fks == fks_before
    assert harness.tables["MEMORY_UNITS"]["row_movement"] is False
    assert {r["alias"] for r in harness.rows["BANK_ALIASES"]} == {UUID_BANK_B, "keep-alias"}
    assert harness.ddl_lock_timeout == 5

    moved = await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, UUID_BANK_B, dry_run=False))
    assert moved == dry_moved
    assert harness.commits == 1
    assert harness.fks == fks_before
    assert harness.tables["MEMORY_UNITS"]["row_movement"] is False
    assert {r["bank_id"] for r in harness.rows["BANKS"]} == {UUID_BANK_B, "bystander"}
    assert {r["bank_id"] for r in harness.rows["MEMORY_UNITS"]} == {UUID_BANK_B, "bystander"}
    assert harness.rows["BANK_ALIASES"] == [{"alias": "keep-alias", "bank_id": UUID_BANK_B}]


@pytest.mark.asyncio
async def test_rename_bank_oracle_restores_fks_on_preconditions_and_mid_prepare_lock_timeout():
    harness = _make_rename_harness()
    fks_before = {k: dict(v) for k, v in harness.fks.items()}

    with pytest.raises(RenameBankError, match="does not exist"):
        await rename_bank_oracle(harness, _ctx(harness, "missing", "new", dry_run=False))
    assert harness.fks == fks_before

    harness.rows["ASYNC_OPERATIONS"].append({"operation_id": "op-2", "bank_id": UUID_BANK_A, "status": "pending"})
    with pytest.raises(RenameBankError, match="pending or processing"):
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, "new", dry_run=False))
    assert harness.fks == fks_before
    harness.rows["ASYNC_OPERATIONS"].pop()

    harness.rows["BANK_ALIASES"].append({"alias": "taken-by-other", "bank_id": "bystander"})
    with pytest.raises(RenameBankError, match="alias of bank 'bystander'"):
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, "taken-by-other", dry_run=False))
    assert harness.fks == fks_before

    harness.failures = [
        (
            'DROP CONSTRAINT "FK_DOCUMENTS_BANK"',
            RuntimeError("ORA-00054: resource busy and acquire with NOWAIT specified or timeout expired"),
        )
    ]
    with pytest.raises(RenameBankError, match="could not lock the bank tables"):
        await rename_bank_oracle(harness, _ctx(harness, UUID_BANK_A, "new", dry_run=False))
    assert harness.fks == fks_before
    assert harness.tables["MEMORY_UNITS"]["row_movement"] is False


@pytest.mark.asyncio
async def test_move_bank_files_oracle_commits_each_repoint_before_delete_prefix(monkeypatch):
    events: list[str] = []

    class _FakeStorage:
        async def retrieve(self, key: str) -> bytes:
            events.append(f"retrieve:{key}")
            return b"payload"

        async def store(self, *, file_data: bytes, key: str) -> None:
            assert file_data == b"payload"
            events.append(f"store:{key}")

        async def delete_prefix(self, prefix: str) -> int:
            events.append(f"delete_prefix:{prefix}")
            return 1

    class _FakeOracleBackend:
        async def initialize(self, _dsn: str, **_kwargs: Any) -> None:
            events.append("backend:init")

        async def shutdown(self) -> None:
            events.append("backend:shutdown")

    class _FakeRawConn:
        async def commit(self) -> None:
            events.append("raw:commit")

    class _FakeOracleConn:
        backend_type = "oracle"

        async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
            assert "LIKE $2 ESCAPE '\\'" in query
            assert args[0] == UUID_BANK_B
            return [{"table_name": "attachments", "key": f"tenants/public/banks/{UUID_BANK_A}/att-1"}]

        async def execute(self, query: str, *args: Any) -> str:
            events.append(f"repoint:{args[0]}")
            assert "UPDATE attachments SET storage_key = $1" in query
            return "UPDATE 1"

    monkeypatch.setattr(rename_oracle, "OracleBackend", _FakeOracleBackend)
    monkeypatch.setattr(rename_oracle, "create_file_storage", lambda **_kwargs: _FakeStorage())

    spec = OracleFileMoveSpec(
        db_url="oracle://u:p@localhost:1521/FREEPDB1",
        schema="public",
        oracle_schema=None,
        old_id=UUID_BANK_A,
        new_id=UUID_BANK_B,
    )
    assert await move_bank_files_oracle(_FakeOracleConn(), _FakeRawConn(), spec) == 1
    assert events == [
        "backend:init",
        f"retrieve:tenants/public/banks/{UUID_BANK_A}/att-1",
        f"store:tenants/public/banks/{UUID_BANK_B}/att-1",
        f"repoint:tenants/public/banks/{UUID_BANK_B}/att-1",
        "raw:commit",
        f"delete_prefix:tenants/public/banks/{UUID_BANK_A}/",
        "backend:shutdown",
    ]


@pytest.mark.asyncio
async def test_run_rename_bank_dispatches_oracle(monkeypatch):
    dispatched: list[OracleRenameRequest] = []

    async def _fake_run_oracle(request: OracleRenameRequest) -> dict[str, int]:
        dispatched.append(request)
        return {"banks": 1, "documents": 2}

    monkeypatch.setattr(admin_cli, "bank_indexes_are_store_owned", lambda _bid: False)
    monkeypatch.setattr(admin_cli, "run_rename_bank_oracle", _fake_run_oracle)

    oracle_url = "oracle+oracledb://user:pass@localhost:1521/FREEPDB1"
    result = await _run_rename_bank(oracle_url, "public", "old", "new", dry_run=True)
    assert result == {"banks": 1, "documents": 2}
    assert dispatched == [
        OracleRenameRequest(db_url=oracle_url, schema="public", old_bank_id="old", new_bank_id="new", dry_run=True)
    ]


def test_cli_rename_bank_allows_oracle_url(monkeypatch, capsys):
    async def _fake_run_oracle(_request: OracleRenameRequest) -> dict[str, int]:
        return {"banks": 1, "documents": 2}

    monkeypatch.setattr(admin_cli, "bank_indexes_are_store_owned", lambda _bid: False)
    monkeypatch.setattr(admin_cli, "run_rename_bank_oracle", _fake_run_oracle)
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", "oracle+oracledb://user:pass@localhost:1521/FREEPDB1")

    cli_res = CliRunner().invoke(admin_cli.app, ["rename-bank", "--from", "old", "--to", "new", "--dry-run"])
    captured = capsys.readouterr()
    combined = cli_res.output + captured.out + captured.err
    assert cli_res.exit_code == 0, combined
    assert "PostgreSQL-only" not in combined
    assert "Dry run: 3 row(s) would move; rolled back." in combined


@pytest.mark.asyncio
async def test_oracle_catalog_queries_switch_to_all_views_for_explicit_tenant_schema():
    seen_queries: list[tuple[str, tuple[Any, ...]]] = []

    class _CatalogConn:
        async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
            seen_queries.append((query, args))
            return []

    conn = _CatalogConn()
    assert await fetch_rigid_bank_id_fks(conn, owner=None) == []
    assert await fetch_rigid_bank_id_fks(conn, owner="TENANT_B") == []
    assert await fetch_bank_id_tables(conn, owner=None) == []
    assert await fetch_bank_id_tables(conn, owner="TENANT_B") == []

    assert "FROM user_constraints c" in seen_queries[0][0]
    assert "FROM all_constraints c" in seen_queries[1][0] and seen_queries[1][1] == (OracleLiteralStr("TENANT_B"),)
    assert "FROM user_tab_columns c" in seen_queries[2][0]
    assert "FROM all_tab_columns c" in seen_queries[3][0] and seen_queries[3][1] == (OracleLiteralStr("TENANT_B"),)


@pytest.mark.asyncio
async def test_run_rename_bank_oracle_disables_parallel_dml_and_skips_pg_vector_rebuild(monkeypatch):
    executed_raw: list[str] = []

    class _FakeRawCursor:
        rowcount = 0
        description = [("SCHEMA_NAME",)]

        async def execute(self, sql: str, _params: Any = None) -> None:
            executed_raw.append(sql)

        async def fetchone(self) -> tuple[Any, ...] | None:
            return ("HINDSIGHT_USER",)

        def close(self) -> None:
            pass

    class _FakeRawConn:
        version = "23.26.4.1.0"
        closed = False

        def cursor(self) -> _FakeRawCursor:
            return _FakeRawCursor()

        async def close(self) -> None:
            self.closed = True

    class _FakeOracledb:
        async def connect_async(self, **_kwargs: Any) -> _FakeRawConn:
            return raw_conn

    raw_conn = _FakeRawConn()
    fake_oracledb = _FakeOracledb()
    monkeypatch.setattr(rename_oracle, "_import_oracledb", lambda: fake_oracledb)
    monkeypatch.setattr(oracle_db, "_import_oracledb", lambda: fake_oracledb)

    async def _fake_rename(*_args: Any, **_kwargs: Any) -> dict[str, int]:
        return {"banks": 1}

    async def _fake_files(*_args: Any, **_kwargs: Any) -> int:
        return 0

    monkeypatch.setattr(rename_oracle, "rename_bank_oracle", _fake_rename)
    monkeypatch.setattr(rename_oracle, "move_bank_files_oracle", _fake_files)

    def _must_not_run(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("PG vector index rebuild must not run on Oracle")

    monkeypatch.setattr(admin_cli, "reconcile_bank_vector_indexes", _must_not_run)

    moved = await run_rename_bank_oracle(
        OracleRenameRequest(
            db_url="oracle://u:p@localhost:1521/FREEPDB1",
            schema="public",
            old_bank_id="old",
            new_bank_id="new",
            dry_run=False,
        )
    )
    assert moved == {"banks": 1}
    assert "ALTER SESSION DISABLE PARALLEL DML" in executed_raw
    assert 'ALTER SESSION SET CURRENT_SCHEMA = "HINDSIGHT_USER"' in executed_raw
    assert raw_conn.closed is True
    assert OracleBankTable("MEMORY_UNITS", partitioned=True, row_movement_enabled=False).needs_row_movement is True
