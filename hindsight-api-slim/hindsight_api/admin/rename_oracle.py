"""Oracle 26ai implementation of ``hindsight-admin rename-bank``.

Updated 2026-12-26 21:10 UTC by Codex (LIN-547).

Oracle cannot flip a foreign key's deferrability in place with ``ALTER CONSTRAINT``,
and list-partitioned tables on ``bank_id`` (``memory_units``) refuse partition-key
updates unless ``ROW MOVEMENT`` is enabled. This module discovers every ``BANK_ID``
table and every ``NOT DEFERRABLE`` foreign key dynamically from the Oracle data
dictionary, recreates those FKs as ``DEFERRABLE INITIALLY IMMEDIATE`` (and enables
row movement on partitioned tables) before the rename transaction, executes the
whole rename atomically under ``SET CONSTRAINTS ALL DEFERRED`` / ``IMMEDIATE``,
and restores the original ``NOT DEFERRABLE`` constraints and row movement in
``finally``.

Every DDL statement is recorded before it runs, the restore runs to completion even
when the caller is cancelled, and the restored FKs and ``ROW MOVEMENT`` settings are
checked against the catalog: a restore that cannot be proven raises
:class:`OracleSchemaRestoreError`. Oracle commits a session's pending transaction
before any DDL, so when the rename transaction's commit or rollback fails, or a
cancellation invalidated the connection mid-call, the restore DDL runs on a fresh
session after the original one is closed (which rolls its pending work back).
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import parse_qs, urlsplit

import typer

from ..config import DEFAULT_DATABASE_SCHEMA, HindsightConfig
from ..db_url import is_oracle_url
from ..engine.db._oracle_helpers import is_conn_cancelled
from ..engine.db.oracle import (
    OracleBackend,
    OracleConnection,
    OracleLiteralStr,
    _disable_parallel_dml,
    _import_oracledb,
    _oracle_connect_params,
)
from ..engine.memories import sql_memories
from ..engine.storage import bank_storage_prefix, create_file_storage
from ..schema_context import _current_schema

_DDL_LOCK_TIMEOUT_SECONDS = 5
_ORACLE_LOCK_TIMEOUT_CODES = ("ORA-00054", "ORA-30006")
_RESTORE_ATTEMPTS = 2
_SUPPORTED_FK_STATES: dict[str, tuple[str, ...]] = {
    "delete_rule": ("NO ACTION", "CASCADE", "SET NULL"),
    "status": ("ENABLED", "DISABLED"),
    "validated": ("VALIDATED", "NOT VALIDATED"),
    "rely": ("RELY", ""),
}


class RenameBankError(Exception):
    """A rename-bank precondition failed; nothing was changed."""


def _oracle_destination(value: str) -> str:
    """Match the driver's dsn precedence without its implicit localhost fallback."""
    url = urlsplit(value)
    if url.port == 0:  # The driver would silently use 1521.
        raise ValueError
    params = parse_qs(url.query, keep_blank_values=True)
    return params.get("dsn", [url.hostname or ""])[0].strip()


def _validate_oracle_url(value: str, variable: str) -> None:
    if not value.lower().startswith(("oracle://", "oracle+oracledb://")):
        raise RenameBankError(f"{variable} must point to Oracle.")
    try:
        destination = _oracle_destination(value)
    except ValueError:
        raise RenameBankError(f"Invalid {variable}.") from None
    if not destination:
        raise RenameBankError(f"{variable} requires an explicit Oracle host or dsn.")


def rename_database_url(config: HindsightConfig) -> str:
    """Use the Oracle schema owner for rename DDL, preserving the PostgreSQL connection."""
    try:
        if not config.migration_database_url or not is_oracle_url(config.database_url):
            return config.database_url
    except ValueError:
        raise RenameBankError("Invalid HINDSIGHT_API_DATABASE_URL.") from None
    _validate_oracle_url(config.database_url, "HINDSIGHT_API_DATABASE_URL")
    _validate_oracle_url(config.migration_database_url, "HINDSIGHT_API_MIGRATION_DATABASE_URL")
    return config.migration_database_url


class OracleSessionTaintedError(RuntimeError):
    """The rename transaction's commit or rollback failed, so its session may still hold pending DML."""


class OracleSchemaRestoreError(RuntimeError):
    """CRITICAL: the rename could not prove the schema is back as it found it; manual DDL is required."""


@dataclass(frozen=True, slots=True)
class OracleAdminSession:
    """An open admin Oracle session pairing the wrapper connection and raw driver connection."""

    conn: Any
    raw_conn: Any


@dataclass(frozen=True, slots=True)
class _OracleSessionSchema:
    """Resolved Oracle tenant owner (``None`` for session user) and display label."""

    owner: str | None
    label: str


class OracleAdminSessions(Protocol):
    """Opens extra admin sessions; ``close`` on a session that is already closed is a no-op."""

    async def open(self) -> OracleAdminSession:
        """Open a fresh admin session."""
        ...

    async def close(self, raw_conn: Any) -> None:
        """Close ``raw_conn``; Oracle rolls back its uncommitted work."""
        ...


def _quote_oracle_ident(ident: str) -> str:
    """Double-quote an Oracle identifier, escaping embedded quotes."""
    return '"' + ident.replace('"', '""') + '"'


def _is_oracle_lock_timeout(exc: BaseException) -> bool:
    msg = str(exc)
    return any(code in msg for code in _ORACLE_LOCK_TIMEOUT_CODES)


def _is_default_oracle_schema(schema: str, session_user: str) -> bool:
    """Return True when ``schema`` maps to the connected Oracle user's own schema."""
    if not schema or schema == DEFAULT_DATABASE_SCHEMA:
        return True
    # Explicit tenants are quoted below. A mixed-case tenant may coexist with the owner.
    return schema == session_user


@dataclass(frozen=True, slots=True)
class OracleRenameRequest:
    """Top-level parameters for an Oracle ``hindsight-admin rename-bank`` invocation."""

    db_url: str
    schema: str
    old_bank_id: str
    new_bank_id: str
    dry_run: bool = False


@dataclass(frozen=True, slots=True)
class OracleRenameContext:
    """Session-scoped state for executing the Oracle rename transaction."""

    raw_conn: Any
    schema_label: str
    owner: str | None
    old_bank_id: str
    new_bank_id: str
    dry_run: bool = False
    sessions: OracleAdminSessions | None = None


@dataclass(frozen=True, slots=True)
class OracleFileMoveSpec:
    """Parameters for re-keying stored files after an Oracle bank rename commits."""

    db_url: str
    schema: str
    oracle_schema: str | None
    old_id: str
    new_id: str


@dataclass(frozen=True, slots=True)
class OracleForeignKey:
    """Metadata required to drop and recreate an Oracle foreign key identically."""

    table_name: str
    constraint_name: str
    columns: tuple[str, ...]
    r_owner: str
    r_table_name: str
    r_columns: tuple[str, ...]
    delete_rule: str
    status: str
    owner: str | None = None
    validated: str = "VALIDATED"
    rely: str = ""
    deferrable: str = "NOT DEFERRABLE"

    @property
    def key(self) -> tuple[str, str]:
        return (self.table_name, self.constraint_name)

    @property
    def label(self) -> str:
        return f"{self.table_name}.{self.constraint_name}"

    def unsupported_state(self) -> str | None:
        """Name the first catalog attribute this module cannot reproduce in DDL, if any."""
        for attr, allowed in _SUPPORTED_FK_STATES.items():
            value = getattr(self, attr)
            if value not in allowed:
                return f"{attr}={value!r}"
        return None

    def table_ref(self) -> str:
        quoted = _quote_oracle_ident(self.table_name)
        return f"{_quote_oracle_ident(self.owner)}.{quoted}" if self.owner else quoted

    def ref_table_ref(self) -> str:
        # The catalog's R_OWNER is the parent's true owner; an unqualified name would
        # resolve against the session schema and could point at another table.
        quoted = _quote_oracle_ident(self.r_table_name)
        return f"{_quote_oracle_ident(self.r_owner)}.{quoted}" if self.r_owner else quoted

    def state_clause(self) -> str:
        rely = "RELY" if self.rely == "RELY" else "NORELY"
        enable = "DISABLE" if self.status == "DISABLED" else "ENABLE"
        validate = "VALIDATE" if self.validated == "VALIDATED" else "NOVALIDATE"
        return f"{rely} {enable} {validate}"

    def drop_constraint_sql(self) -> str:
        return f"ALTER TABLE {self.table_ref()} DROP CONSTRAINT {_quote_oracle_ident(self.constraint_name)}"

    def add_constraint_sql(self, deferrability: str) -> str:
        child_cols = ", ".join(_quote_oracle_ident(col) for col in self.columns)
        parent_cols = ", ".join(_quote_oracle_ident(col) for col in self.r_columns)
        on_delete = f" ON DELETE {self.delete_rule}" if self.delete_rule in ("CASCADE", "SET NULL") else ""
        return (
            f"ALTER TABLE {self.table_ref()} ADD CONSTRAINT {_quote_oracle_ident(self.constraint_name)} "
            f"FOREIGN KEY ({child_cols}) REFERENCES {self.ref_table_ref()} ({parent_cols})"
            f"{on_delete} {deferrability} {self.state_clause()}"
        )

    def manual_restore_sql(self) -> str:
        return f"{self.drop_constraint_sql()} (only if it exists); {self.add_constraint_sql('NOT DEFERRABLE')}"


@dataclass(frozen=True, slots=True)
class OracleBankTable:
    """A base table carrying ``BANK_ID`` discovered from the Oracle data dictionary."""

    table_name: str
    partitioned: bool
    row_movement_enabled: bool
    owner: str | None = None

    @property
    def needs_row_movement(self) -> bool:
        return self.partitioned and not self.row_movement_enabled

    @property
    def row_movement_label(self) -> str:
        return f"{self.table_name} ROW MOVEMENT"

    def table_ref(self) -> str:
        quoted = _quote_oracle_ident(self.table_name)
        return f"{_quote_oracle_ident(self.owner)}.{quoted}" if self.owner else quoted

    def disable_row_movement_sql(self) -> str:
        return f"ALTER TABLE {self.table_ref()} DISABLE ROW MOVEMENT"


_USER_BANK_ID_FKS_SQL = """
    SELECT c.table_name,
           c.constraint_name,
           c.delete_rule,
           c.status,
           c.validated,
           c.rely,
           c.deferrable,
           c.r_owner,
           r.table_name AS r_table_name,
           cc.column_name,
           rcc.column_name AS r_column_name,
           cc.position
    FROM user_constraints c
    JOIN user_cons_columns cc
      ON cc.constraint_name = c.constraint_name
     AND cc.table_name = c.table_name
    JOIN all_constraints r
      ON r.owner = c.r_owner
     AND r.constraint_name = c.r_constraint_name
    JOIN all_cons_columns rcc
      ON rcc.owner = r.owner
     AND rcc.constraint_name = r.constraint_name
     AND rcc.position = cc.position
    WHERE c.constraint_type = 'R'
      AND c.table_name NOT LIKE 'BIN$%'
      AND EXISTS (
          SELECT 1
          FROM user_cons_columns bc
          WHERE bc.constraint_name = c.constraint_name
            AND bc.table_name = c.table_name
            AND bc.column_name = 'BANK_ID'
      )"""

_ALL_BANK_ID_FKS_SQL = """
    SELECT c.table_name,
           c.constraint_name,
           c.delete_rule,
           c.status,
           c.validated,
           c.rely,
           c.deferrable,
           c.r_owner,
           r.table_name AS r_table_name,
           cc.column_name,
           rcc.column_name AS r_column_name,
           cc.position
    FROM all_constraints c
    JOIN all_cons_columns cc
      ON cc.owner = c.owner
     AND cc.constraint_name = c.constraint_name
     AND cc.table_name = c.table_name
    JOIN all_constraints r
      ON r.owner = c.r_owner
     AND r.constraint_name = c.r_constraint_name
    JOIN all_cons_columns rcc
      ON rcc.owner = r.owner
     AND rcc.constraint_name = r.constraint_name
     AND rcc.position = cc.position
    WHERE c.owner = $1
      AND c.constraint_type = 'R'
      AND c.table_name NOT LIKE 'BIN$%'
      AND EXISTS (
          SELECT 1
          FROM all_cons_columns bc
          WHERE bc.owner = c.owner
            AND bc.constraint_name = c.constraint_name
            AND bc.table_name = c.table_name
            AND bc.column_name = 'BANK_ID'
      )"""

_RIGID_FK_FILTER = "\n      AND c.deferrable = 'NOT DEFERRABLE'"
_FK_ORDER_BY = "\n    ORDER BY c.table_name, c.constraint_name, cc.position\n"

_USER_BANK_ID_TABLES_SQL = """
    SELECT c.table_name, t.partitioned, t.row_movement
    FROM user_tab_columns c
    JOIN user_tables t ON t.table_name = c.table_name
    WHERE c.column_name = 'BANK_ID'
      AND t.temporary = 'N'
      AND t.secondary = 'N'
      AND c.table_name NOT LIKE 'BIN$%'
    ORDER BY c.table_name
"""

_ALL_BANK_ID_TABLES_SQL = """
    SELECT c.table_name, t.partitioned, t.row_movement
    FROM all_tab_columns c
    JOIN all_tables t ON t.owner = c.owner AND t.table_name = c.table_name
    WHERE c.owner = $1
      AND c.column_name = 'BANK_ID'
      AND t.temporary = 'N'
      AND t.secondary = 'N'
      AND c.table_name NOT LIKE 'BIN$%'
    ORDER BY c.table_name
"""


def _upper_str(row: Any, key: str, default: str = "") -> str:
    raw = row[key]
    return str(raw).upper() if raw else default


def _fk_from_rows(head: Any, column_pairs: list[tuple[str, str]], owner: str | None) -> OracleForeignKey:
    rely = _upper_str(head, "rely")
    return OracleForeignKey(
        table_name=str(head["table_name"]),
        constraint_name=str(head["constraint_name"]),
        columns=tuple(col for col, _ in column_pairs),
        r_owner=str(head["r_owner"] or ""),
        r_table_name=str(head["r_table_name"]),
        r_columns=tuple(r_col for _, r_col in column_pairs),
        delete_rule=_upper_str(head, "delete_rule", "NO ACTION"),
        status=_upper_str(head, "status", "ENABLED"),
        owner=owner,
        validated=_upper_str(head, "validated", "VALIDATED"),
        rely="" if rely == "NORELY" else rely,
        deferrable=_upper_str(head, "deferrable", "NOT DEFERRABLE"),
    )


def _group_foreign_keys(rows: list[Any], *, owner: str | None = None) -> list[OracleForeignKey]:
    heads: dict[tuple[str, str], Any] = {}
    pairs: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for row in rows:
        key = (str(row["table_name"]), str(row["constraint_name"]))
        heads.setdefault(key, row)
        pairs.setdefault(key, []).append((str(row["column_name"]), str(row["r_column_name"])))
    return [_fk_from_rows(heads[key], column_pairs, owner) for key, column_pairs in pairs.items()]


async def _fetch_bank_id_fks(conn: Any, owner: str | None, *, rigid_only: bool) -> list[OracleForeignKey]:
    base_sql = _USER_BANK_ID_FKS_SQL if owner is None else _ALL_BANK_ID_FKS_SQL
    sql = base_sql + (_RIGID_FK_FILTER if rigid_only else "") + _FK_ORDER_BY
    rows = await (conn.fetch(sql) if owner is None else conn.fetch(sql, OracleLiteralStr(owner)))
    return _group_foreign_keys(rows, owner=owner)


async def fetch_rigid_bank_id_fks(conn: Any, *, owner: str | None = None) -> list[OracleForeignKey]:
    """Discover all ``NOT DEFERRABLE`` foreign keys whose columns include ``BANK_ID``."""
    return await _fetch_bank_id_fks(conn, owner, rigid_only=True)


async def _current_bank_id_fks(conn: Any, owner: str | None) -> dict[tuple[str, str], OracleForeignKey]:
    return {fk.key: fk for fk in await _fetch_bank_id_fks(conn, owner, rigid_only=False)}


def _require_supported_fks(fks: list[OracleForeignKey]) -> None:
    """Refuse, before any DDL, FKs whose catalog state the drop/re-add cycle cannot reproduce."""
    unsupported = [
        f"{fk.table_name}.{fk.constraint_name} ({reason})" for fk in fks if (reason := fk.unsupported_state())
    ]
    if unsupported:
        raise RenameBankError(
            f"cannot recreate foreign key(s) faithfully: {', '.join(unsupported)}; nothing was changed"
        )


async def fetch_bank_id_tables(conn: Any, *, owner: str | None = None) -> list[OracleBankTable]:
    """Discover all non-temporary, non-secondary base tables carrying ``BANK_ID``."""
    if owner is None:
        rows = await conn.fetch(_USER_BANK_ID_TABLES_SQL)
    else:
        rows = await conn.fetch(_ALL_BANK_ID_TABLES_SQL, OracleLiteralStr(owner))
    return [
        OracleBankTable(
            table_name=str(row["table_name"]),
            partitioned=str(row.get("partitioned", "NO")).upper() == "YES",
            row_movement_enabled=str(row.get("row_movement", "DISABLED")).upper() == "ENABLED",
            owner=owner,
        )
        for row in rows
    ]


@dataclass(slots=True)
class _SchemaRestorePlan:
    """DDL the rename must undo, recorded *before* each statement runs so no outcome can hide it."""

    owner: str | None
    fks: list[OracleForeignKey] = field(default_factory=list)
    row_movement: list[OracleBankTable] = field(default_factory=list)
    session_tainted: bool = False

    def manual_restore_by_label(self) -> dict[str, str]:
        """Map each recorded change to the SQL that undoes it by hand, FKs first."""
        by_label = {fk.label: fk.manual_restore_sql() for fk in self.fks}
        by_label.update({tbl.row_movement_label: tbl.disable_row_movement_sql() for tbl in self.row_movement})
        return by_label

    def manual_restore_sql(self) -> list[str]:
        return list(self.manual_restore_by_label().values())


async def _prepare_oracle_fks(conn: Any, rigid: list[OracleForeignKey], touched: list[OracleForeignKey]) -> None:
    """Recreate each rigid FK as ``DEFERRABLE INITIALLY IMMEDIATE``, recording it in ``touched`` before its DROP."""
    for fk in rigid:
        touched.append(fk)
        try:
            await conn.execute(fk.drop_constraint_sql())
            await conn.execute(fk.add_constraint_sql("DEFERRABLE INITIALLY IMMEDIATE"))
        except Exception as exc:
            if _is_oracle_lock_timeout(exc):
                raise RenameBankError(
                    f"could not lock the bank tables within {_DDL_LOCK_TIMEOUT_SECONDS}s to prepare the rename; "
                    "retry when fewer long transactions run"
                ) from exc
            raise


async def _converge_fk(conn: Any, fk: OracleForeignKey, owner: str | None) -> None:
    """Bring ``fk`` back to its original definition from whatever state the catalog shows (idempotent)."""
    current = (await _current_bank_id_fks(conn, owner)).get(fk.key)
    if current == fk:
        return
    if current is not None:
        await conn.execute(fk.drop_constraint_sql())
    await conn.execute(fk.add_constraint_sql("NOT DEFERRABLE"))


async def _retry_restore(step: Callable[[], Awaitable[Any]]) -> str | None:
    """Run ``step`` up to ``_RESTORE_ATTEMPTS`` times, returning the last error if every attempt fails."""
    last_error: str | None = None
    for _attempt in range(_RESTORE_ATTEMPTS):
        try:
            await step()
            return None
        except Exception as exc:  # noqa: BLE001 - every failure is re-checked in the catalog afterwards
            last_error = repr(exc)
    return last_error


def _undo_steps(conn: Any, plan: _SchemaRestorePlan) -> dict[str, Callable[[], Awaitable[Any]]]:
    """One idempotent undo step per recorded change, keyed by its label, in reverse order: FKs first."""
    steps: dict[str, Callable[[], Awaitable[Any]]] = {
        fk.label: functools.partial(_converge_fk, conn, fk, plan.owner) for fk in reversed(plan.fks)
    }
    for tbl in reversed(plan.row_movement):
        steps[tbl.row_movement_label] = functools.partial(conn.execute, tbl.disable_row_movement_sql())
    return steps


async def _undo_schema_changes(conn: Any, plan: _SchemaRestorePlan) -> dict[str, str]:
    """Undo every recorded change, returning the last error per change label."""
    errors: dict[str, str] = {}
    for label, step in _undo_steps(conn, plan).items():
        error = await _retry_restore(step)
        if error is not None:
            errors[label] = error
    return errors


async def _unrestored_labels(conn: Any, plan: _SchemaRestorePlan) -> set[str]:
    """Read the catalog and name every recorded change it does not show undone."""
    current_fks = await _current_bank_id_fks(conn, plan.owner)
    tables = await fetch_bank_id_tables(conn, owner=plan.owner)
    # Positive proof: a table the catalog no longer lists is not proven restored.
    disabled = {tbl.table_name for tbl in tables if not tbl.row_movement_enabled}
    broken = {fk.label for fk in plan.fks if current_fks.get(fk.key) != fk}
    return broken | {tbl.row_movement_label for tbl in plan.row_movement if tbl.table_name not in disabled}


def _restore_failure_message(plan: _SchemaRestorePlan, unrestored: set[str], errors: dict[str, str]) -> str:
    broken = {label: sql for label, sql in plan.manual_restore_by_label().items() if label in unrestored}
    lines = [
        f"CRITICAL: could not prove {len(broken)} schema change(s) are undone (foreign keys back to NOT DEFERRABLE, "
        "ROW MOVEMENT disabled). Do not write to these tables until each one is restored manually:"
    ]
    for label, sql in broken.items():
        reason = errors.get(label, "catalog definition differs or could not be read")
        lines.append(f"  {label} [{reason}]: {sql}")
    return "\n".join(lines)


async def _enable_row_movement(conn: Any, tables: list[OracleBankTable], enabled: list[OracleBankTable]) -> None:
    """Enable ``ROW MOVEMENT`` on partitioned ``BANK_ID`` tables so list partitions accept key updates."""
    for tbl in tables:
        if not tbl.needs_row_movement:
            continue
        enabled.append(tbl)  # before the DDL: DISABLE on a table that never enabled it is a no-op
        try:
            await conn.execute(f"ALTER TABLE {tbl.table_ref()} ENABLE ROW MOVEMENT")
        except Exception as exc:
            if _is_oracle_lock_timeout(exc):
                raise RenameBankError(
                    f"could not lock partitioned table {tbl.table_name} within {_DDL_LOCK_TIMEOUT_SECONDS}s; "
                    "retry when fewer long transactions run"
                ) from exc
            raise


async def _restore_schema_on(conn: Any, plan: _SchemaRestorePlan) -> None:
    """Undo every recorded change, then prove each one against the catalog or raise a critical error."""
    errors = await _undo_schema_changes(conn, plan)
    try:
        unrestored = await _unrestored_labels(conn, plan)
    except Exception as exc:
        everything = set(plan.manual_restore_by_label())
        raise OracleSchemaRestoreError(_restore_failure_message(plan, everything, errors)) from exc
    if unrestored:
        raise OracleSchemaRestoreError(_restore_failure_message(plan, unrestored, errors))


def _manual_restore_message(plan: _SchemaRestorePlan, reason: str) -> str:
    return f"CRITICAL: {reason}, so the schema was not restored. Run manually on a new session:\n  " + "\n  ".join(
        plan.manual_restore_sql()
    )


async def _close_quietly(sessions: OracleAdminSessions, raw_conn: Any, what: str) -> None:
    """Close ``raw_conn`` without letting a close failure mask the restore outcome."""
    try:
        await sessions.close(raw_conn)
    except Exception as exc:  # noqa: BLE001 - restore DDL waits on a dead session's locks instead
        typer.echo(f"Warning: closing {what} failed ({exc!r}).", err=True)


async def _select_rename_schema(conn: OracleConnection, schema: str) -> None:
    """Pin unqualified SQL to the requested tenant, even if a logon trigger selected another schema."""
    await conn.execute(f"ALTER SESSION SET CURRENT_SCHEMA = {_quote_oracle_ident(schema)}")
    active_schema = await conn.fetchval("SELECT SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') FROM DUAL")
    if active_schema != schema:
        raise RenameBankError("Oracle CURRENT_SCHEMA does not match the requested tenant.")


async def _session_user(conn: OracleConnection) -> str:
    session_user = str(await conn.fetchval("SELECT SYS_CONTEXT('USERENV', 'SESSION_USER') FROM DUAL") or "")
    if not session_user:
        raise RenameBankError("Oracle did not confirm SESSION_USER for the rename.")
    return session_user


async def _open_restore_session(
    sessions: OracleAdminSessions, plan: _SchemaRestorePlan, schema: str
) -> OracleAdminSession:
    """Open and configure a clean session for the restore; any failure is a critical restore error."""
    try:
        session = await sessions.open()
    except Exception as exc:
        raise OracleSchemaRestoreError(
            _manual_restore_message(plan, f"could not open a clean session to restore the schema ({exc!r})")
        ) from exc
    try:
        await session.conn.execute(f"ALTER SESSION SET DDL_LOCK_TIMEOUT = {_DDL_LOCK_TIMEOUT_SECONDS}")
        if plan.owner is None and await _session_user(session.conn) != schema:
            raise RenameBankError("Oracle SESSION_USER changed before restoring the owner's schema.")
        await _select_rename_schema(session.conn, schema)
    except Exception as exc:
        await _close_quietly(sessions, session.raw_conn, "the restore session")
        raise OracleSchemaRestoreError(
            _manual_restore_message(plan, f"could not configure the clean restore session ({exc!r})")
        ) from exc
    return session


async def _restore_on_clean_session(ctx: OracleRenameContext, plan: _SchemaRestorePlan) -> None:
    """Discard the unusable rename session and run the restore DDL on a fresh one.

    Oracle commits a session's pending transaction before any DDL, so restore DDL on
    the session whose rollback failed could commit a dry run, and a session a
    cancellation invalidated refuses every statement. Closing that session rolls its
    pending work back instead.
    """
    sessions = ctx.sessions
    if sessions is None:
        raise OracleSchemaRestoreError(
            _manual_restore_message(
                plan,
                "the rename session is unusable (its transaction outcome is unknown or a cancellation "
                "invalidated it) and no clean session is available",
            )
        )
    await _close_quietly(sessions, ctx.raw_conn, "the unusable rename session")
    session = await _open_restore_session(sessions, plan, ctx.schema_label)
    try:
        await _restore_schema_on(session.conn, plan)
    finally:
        await _close_quietly(sessions, session.raw_conn, "the restore session")


async def _restore_schema(conn: Any, ctx: OracleRenameContext, plan: _SchemaRestorePlan) -> None:
    if not plan.fks and not plan.row_movement:
        return
    if plan.session_tainted or is_conn_cancelled(conn, ctx.raw_conn):
        await _restore_on_clean_session(ctx, plan)
    else:
        await _restore_schema_on(conn, plan)


async def _run_to_completion(coro: Coroutine[Any, Any, None]) -> None:
    """Await ``coro`` to the end even if the caller is cancelled meanwhile, then re-raise the cancellation.

    A failure of ``coro`` itself outranks the cancellation: it is the critical signal.
    """
    task = asyncio.ensure_future(coro)
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


async def _validate_and_prepare_bank_rows(conn: Any, ctx: OracleRenameContext) -> None:
    """Lock the source bank row, enforce rename preconditions, and retire a self-alias if present."""
    lit_old = OracleLiteralStr(ctx.old_bank_id)
    lit_new = OracleLiteralStr(ctx.new_bank_id)
    if not await conn.fetchval("SELECT 1 FROM banks WHERE bank_id = $1 FOR UPDATE", lit_old):
        raise RenameBankError(f"bank '{ctx.old_bank_id}' does not exist in schema '{ctx.schema_label}'")
    if await conn.fetchval("SELECT 1 FROM banks WHERE bank_id = $1", lit_new):
        raise RenameBankError(f"bank '{ctx.new_bank_id}' already exists in schema '{ctx.schema_label}'")
    alias_owner = await conn.fetchval("SELECT bank_id FROM bank_aliases WHERE alias = $1", lit_new)
    if alias_owner is not None and alias_owner != ctx.old_bank_id:
        raise RenameBankError(f"'{ctx.new_bank_id}' is an alias of bank '{alias_owner}' in schema '{ctx.schema_label}'")
    if alias_owner is not None:
        await conn.execute("DELETE FROM bank_aliases WHERE alias = $1", lit_new)
    active = await conn.fetchval(
        "SELECT count(*) FROM async_operations WHERE bank_id = $1 AND status IN ('pending', 'processing')",
        lit_old,
    )
    if active:
        raise RenameBankError(
            f"bank '{ctx.old_bank_id}' has {active} pending or processing operation(s); "
            "wait for them to finish or cancel them, then retry"
        )


async def _end_transaction(raw_conn: Any, *, commit: bool) -> None:
    """Commit or roll back; an unknown outcome taints the session so no DDL may run on it."""
    try:
        await (raw_conn.commit() if commit else raw_conn.rollback())
    except BaseException as exc:
        action = "commit" if commit else "rollback"
        raise OracleSessionTaintedError(
            f"{action} of the rename transaction failed ({exc!r}); its outcome is unknown, so the session is "
            "closed without running DDL on it"
        ) from exc


async def _move_bank_rows_oracle(conn: Any, ctx: OracleRenameContext, tables: list[OracleBankTable]) -> dict[str, int]:
    """Execute the atomic rename transaction; all bank_id FKs must already be DEFERRABLE."""
    try:
        await _validate_and_prepare_bank_rows(conn, ctx)
        await conn.execute("SET CONSTRAINTS ALL DEFERRED")
        moved = await sql_memories().admin_move_bank_id(
            conn=conn,
            schema=ctx.schema_label,
            tables=[tbl.table_name for tbl in tables],
            old_bank_id=ctx.old_bank_id,
            new_bank_id=ctx.new_bank_id,
        )
        await conn.execute("SET CONSTRAINTS ALL IMMEDIATE")
    except BaseException:
        await _end_transaction(ctx.raw_conn, commit=False)
        raise
    await _end_transaction(ctx.raw_conn, commit=not ctx.dry_run)
    return moved


async def rename_bank_oracle(conn: Any, ctx: OracleRenameContext) -> dict[str, int]:
    """Prepare Oracle FKs/row movement, move all rows of ``ctx.old_bank_id``, and restore schema DDL."""
    await conn.execute(f"ALTER SESSION SET DDL_LOCK_TIMEOUT = {_DDL_LOCK_TIMEOUT_SECONDS}")
    rigid = await fetch_rigid_bank_id_fks(conn, owner=ctx.owner)
    _require_supported_fks(rigid)
    tables = await fetch_bank_id_tables(conn, owner=ctx.owner)
    plan = _SchemaRestorePlan(owner=ctx.owner)
    try:
        await _enable_row_movement(conn, tables, plan.row_movement)
        await _prepare_oracle_fks(conn, rigid, plan.fks)
        return await _move_bank_rows_oracle(conn, ctx, tables)
    except OracleSessionTaintedError:
        plan.session_tainted = True
        raise
    finally:
        await _run_to_completion(_restore_schema(conn, ctx, plan))


async def move_bank_files_oracle(conn: Any, raw_conn: Any, spec: OracleFileMoveSpec) -> int:
    """Re-key stored files for a renamed bank on Oracle, committing each repoint before prefix deletion."""
    old_prefix = bank_storage_prefix(spec.old_id, spec.schema)
    new_prefix = bank_storage_prefix(spec.new_id, spec.schema)
    backend = OracleBackend()
    await backend.initialize(spec.db_url, min_size=1, max_size=2)
    token = _current_schema.set(spec.oracle_schema) if spec.oracle_schema is not None else None
    try:
        storage = create_file_storage(
            storage_type=HindsightConfig.from_env().file_storage_type,
            pool_getter=lambda: backend,
            schema=spec.oracle_schema or spec.schema,
        )
        pg_store = sql_memories()
        rows = await pg_store.admin_bank_file_keys(
            conn=conn, schema=spec.schema, bank_id=spec.new_id, prefix=old_prefix
        )
        columns = {"attachments": "storage_key", "documents": "file_storage_key"}
        moved = 0
        for row in rows:
            new_key = new_prefix + row["key"][len(old_prefix) :]
            try:
                data = await storage.retrieve(row["key"])
            except FileNotFoundError:
                typer.echo(f"Warning: {row['key']} has no stored bytes; its row keeps the old key.")
                continue
            await storage.store(file_data=data, key=new_key)
            await pg_store.admin_repoint_file_key(
                conn=conn,
                schema=spec.schema,
                table=row["table_name"],
                column=columns[row["table_name"]],
                bank_id=spec.new_id,
                old_key=row["key"],
                new_key=new_key,
            )
            await raw_conn.commit()
            moved += 1
        try:
            await storage.delete_prefix(old_prefix)
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"Warning: could not clear the old prefix {old_prefix} ({exc}); its files are now orphans.")
        return moved
    finally:
        if token is not None:
            _current_schema.reset(token)
        await backend.shutdown()


async def _configure_oracle_session(conn: OracleConnection, raw_conn: Any, schema: str) -> _OracleSessionSchema:
    """Disable parallel DML and resolve optional tenant schema on the admin Oracle session."""
    await _disable_parallel_dml(raw_conn, None)
    session_user = await _session_user(conn)
    owner = None if _is_default_oracle_schema(schema, session_user) else schema
    target = owner or session_user
    await _select_rename_schema(conn, target)
    return _OracleSessionSchema(owner=owner, label=target)


class _OwnedOracleSessions:
    """Admin Oracle sessions opened for one rename, each closed exactly once."""

    def __init__(self, db_url: str) -> None:
        self._db_url = db_url
        self._open: list[Any] = []

    async def open(self) -> OracleAdminSession:
        raw_conn = await _import_oracledb().connect_async(**_oracle_connect_params(self._db_url))
        self._open.append(raw_conn)
        return OracleAdminSession(conn=OracleConnection(raw_conn), raw_conn=raw_conn)

    async def close(self, raw_conn: Any) -> None:
        remaining = [open_conn for open_conn in self._open if open_conn is not raw_conn]
        if len(remaining) == len(self._open):
            return
        self._open = remaining
        await raw_conn.close()

    async def close_all(self) -> None:
        for raw_conn in reversed(self._open):
            await self.close(raw_conn)


async def run_rename_bank_oracle(request: OracleRenameRequest) -> dict[str, int]:
    """Run ``rename-bank`` against an Oracle 26ai database and move its stored files."""
    sessions = _OwnedOracleSessions(request.db_url)
    try:
        session = await sessions.open()
        resolved = await _configure_oracle_session(session.conn, session.raw_conn, request.schema)
        ctx = OracleRenameContext(
            raw_conn=session.raw_conn,
            schema_label=resolved.label,
            owner=resolved.owner,
            old_bank_id=request.old_bank_id,
            new_bank_id=request.new_bank_id,
            dry_run=request.dry_run,
            sessions=sessions,
        )
        moved = await rename_bank_oracle(session.conn, ctx)
        if not request.dry_run:
            spec = OracleFileMoveSpec(
                db_url=request.db_url,
                schema=request.schema,
                oracle_schema=resolved.label,
                old_id=request.old_bank_id,
                new_id=request.new_bank_id,
            )
            files = await move_bank_files_oracle(session.conn, session.raw_conn, spec)
            typer.echo(f"Stored files: {files} re-keyed under the new bank id")
        # Oracle uses LOCAL partitioned indexes on memory_units rather than PG partial
        # per-bank vector indexes, so there are no partial indexes to rebuild.
        return moved
    finally:
        await sessions.close_all()
