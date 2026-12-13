"""Oracle 26ai implementation of ``hindsight-admin rename-bank``.

Oracle cannot flip a foreign key's deferrability in place with ``ALTER CONSTRAINT``,
and list-partitioned tables on ``bank_id`` (``memory_units``) refuse partition-key
updates unless ``ROW MOVEMENT`` is enabled. This module discovers every ``BANK_ID``
table and every ``NOT DEFERRABLE`` foreign key dynamically from the Oracle data
dictionary, recreates those FKs as ``DEFERRABLE INITIALLY IMMEDIATE`` (and enables
row movement on partitioned tables) before the rename transaction, executes the
whole rename atomically under ``SET CONSTRAINTS ALL DEFERRED`` / ``IMMEDIATE``,
and restores the original ``NOT DEFERRABLE`` constraints and row movement in
``finally``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import typer

from ..config import DEFAULT_DATABASE_SCHEMA, HindsightConfig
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


class RenameBankError(Exception):
    """A rename-bank precondition failed; nothing was changed."""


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
    return bool(session_user and schema.upper() == session_user.upper())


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

    def table_ref(self) -> str:
        quoted = _quote_oracle_ident(self.table_name)
        return f"{_quote_oracle_ident(self.owner)}.{quoted}" if self.owner else quoted

    def ref_table_ref(self) -> str:
        quoted = _quote_oracle_ident(self.r_table_name)
        if self.owner and self.r_owner:
            return f"{_quote_oracle_ident(self.r_owner)}.{quoted}"
        return quoted

    def drop_constraint_sql(self) -> str:
        return f"ALTER TABLE {self.table_ref()} DROP CONSTRAINT {_quote_oracle_ident(self.constraint_name)}"

    def add_constraint_sql(self, deferrability: str) -> str:
        child_cols = ", ".join(_quote_oracle_ident(col) for col in self.columns)
        parent_cols = ", ".join(_quote_oracle_ident(col) for col in self.r_columns)
        on_delete = f" ON DELETE {self.delete_rule}" if self.delete_rule in ("CASCADE", "SET NULL") else ""
        state = " DISABLE" if self.status == "DISABLED" else ""
        return (
            f"ALTER TABLE {self.table_ref()} ADD CONSTRAINT {_quote_oracle_ident(self.constraint_name)} "
            f"FOREIGN KEY ({child_cols}) REFERENCES {self.ref_table_ref()} ({parent_cols})"
            f"{on_delete} {deferrability}{state}"
        )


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

    def table_ref(self) -> str:
        quoted = _quote_oracle_ident(self.table_name)
        return f"{_quote_oracle_ident(self.owner)}.{quoted}" if self.owner else quoted


_USER_RIGID_BANK_ID_FKS_SQL = """
    SELECT c.table_name,
           c.constraint_name,
           c.delete_rule,
           c.status,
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
      AND c.deferrable = 'NOT DEFERRABLE'
      AND EXISTS (
          SELECT 1
          FROM user_cons_columns bc
          WHERE bc.constraint_name = c.constraint_name
            AND bc.table_name = c.table_name
            AND bc.column_name = 'BANK_ID'
      )
    ORDER BY c.table_name, c.constraint_name, cc.position
"""

_ALL_RIGID_BANK_ID_FKS_SQL = """
    SELECT c.table_name,
           c.constraint_name,
           c.delete_rule,
           c.status,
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
      AND c.deferrable = 'NOT DEFERRABLE'
      AND EXISTS (
          SELECT 1
          FROM all_cons_columns bc
          WHERE bc.owner = c.owner
            AND bc.constraint_name = c.constraint_name
            AND bc.table_name = c.table_name
            AND bc.column_name = 'BANK_ID'
      )
    ORDER BY c.table_name, c.constraint_name, cc.position
"""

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


def _group_foreign_keys(rows: list[Any], *, owner: str | None = None) -> list[OracleForeignKey]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["table_name"]), str(row["constraint_name"]))
        entry = grouped.get(key)
        if entry is None:
            entry = {
                "table_name": str(row["table_name"]),
                "constraint_name": str(row["constraint_name"]),
                "delete_rule": str(row["delete_rule"] or "NO ACTION").upper(),
                "status": str(row["status"] or "ENABLED").upper(),
                "r_owner": str(row["r_owner"] or ""),
                "r_table_name": str(row["r_table_name"]),
                "columns": [],
                "r_columns": [],
            }
            grouped[key] = entry
        entry["columns"].append(str(row["column_name"]))
        entry["r_columns"].append(str(row["r_column_name"]))
    return [
        OracleForeignKey(
            table_name=item["table_name"],
            constraint_name=item["constraint_name"],
            columns=tuple(item["columns"]),
            r_owner=item["r_owner"],
            r_table_name=item["r_table_name"],
            r_columns=tuple(item["r_columns"]),
            delete_rule=item["delete_rule"],
            status=item["status"],
            owner=owner,
        )
        for item in grouped.values()
    ]


async def fetch_rigid_bank_id_fks(conn: Any, *, owner: str | None = None) -> list[OracleForeignKey]:
    """Discover all ``NOT DEFERRABLE`` foreign keys whose columns include ``BANK_ID``."""
    if owner is None:
        rows = await conn.fetch(_USER_RIGID_BANK_ID_FKS_SQL)
    else:
        rows = await conn.fetch(_ALL_RIGID_BANK_ID_FKS_SQL, OracleLiteralStr(owner))
    return _group_foreign_keys(rows, owner=owner)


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


async def _prepare_oracle_fks(conn: Any, rigid: list[OracleForeignKey], flipped: list[OracleForeignKey]) -> None:
    """Recreate each rigid FK as ``DEFERRABLE INITIALLY IMMEDIATE``, recording each flipped FK in place."""
    for fk in rigid:
        dropped = False
        try:
            await conn.execute(fk.drop_constraint_sql())
            dropped = True
            await conn.execute(fk.add_constraint_sql("DEFERRABLE INITIALLY IMMEDIATE"))
            flipped.append(fk)
        except Exception as exc:
            if dropped:
                await _best_effort_readd_fk(conn, fk, "NOT DEFERRABLE")
            if _is_oracle_lock_timeout(exc):
                raise RenameBankError(
                    f"could not lock the bank tables within {_DDL_LOCK_TIMEOUT_SECONDS}s to prepare the rename; "
                    "retry when fewer long transactions run"
                ) from exc
            raise


async def _best_effort_readd_fk(conn: Any, fk: OracleForeignKey, deferrability: str) -> None:
    try:
        await conn.execute(fk.add_constraint_sql(deferrability))
    except Exception as restore_exc:  # noqa: BLE001
        typer.echo(
            f"Warning: could not restore {deferrability} on {fk.table_name}.{fk.constraint_name} ({restore_exc}). "
            f"Run manually: {fk.add_constraint_sql(deferrability)}",
            err=True,
        )


async def _restore_oracle_fks(conn: Any, flipped: list[OracleForeignKey]) -> None:
    """Restore flipped FKs back to ``NOT DEFERRABLE`` without masking the rename outcome."""
    failed: list[str] = []
    for fk in flipped:
        dropped = False
        try:
            await conn.execute(fk.drop_constraint_sql())
            dropped = True
            await conn.execute(fk.add_constraint_sql("NOT DEFERRABLE"))
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{fk.table_name}.{fk.constraint_name} ({exc})")
            if dropped:
                await _best_effort_readd_fk(conn, fk, "DEFERRABLE INITIALLY IMMEDIATE")
    if failed:
        typer.echo(
            f"Warning: could not restore NOT DEFERRABLE on {', '.join(failed)}. "
            "Restore by dropping and re-adding each constraint as NOT DEFERRABLE.",
            err=True,
        )


async def _enable_row_movement(conn: Any, tables: list[OracleBankTable], enabled: list[OracleBankTable]) -> None:
    """Enable ``ROW MOVEMENT`` on partitioned ``BANK_ID`` tables so list partitions accept key updates."""
    for tbl in tables:
        if not tbl.needs_row_movement:
            continue
        try:
            await conn.execute(f"ALTER TABLE {tbl.table_ref()} ENABLE ROW MOVEMENT")
            enabled.append(tbl)
        except Exception as exc:
            if _is_oracle_lock_timeout(exc):
                raise RenameBankError(
                    f"could not lock partitioned table {tbl.table_name} within {_DDL_LOCK_TIMEOUT_SECONDS}s; "
                    "retry when fewer long transactions run"
                ) from exc
            raise


async def _restore_row_movement(conn: Any, enabled: list[OracleBankTable]) -> None:
    for tbl in enabled:
        try:
            await conn.execute(f"ALTER TABLE {tbl.table_ref()} DISABLE ROW MOVEMENT")
        except Exception as exc:  # noqa: BLE001
            typer.echo(
                f"Warning: could not restore DISABLE ROW MOVEMENT on {tbl.table_name} ({exc}).",
                err=True,
            )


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
        await ctx.raw_conn.rollback()
        raise
    if ctx.dry_run:
        await ctx.raw_conn.rollback()
    else:
        await ctx.raw_conn.commit()
    return moved


async def rename_bank_oracle(conn: Any, ctx: OracleRenameContext) -> dict[str, int]:
    """Prepare Oracle FKs/row movement, move all rows of ``ctx.old_bank_id``, and restore schema DDL."""
    await conn.execute(f"ALTER SESSION SET DDL_LOCK_TIMEOUT = {_DDL_LOCK_TIMEOUT_SECONDS}")
    rigid = await fetch_rigid_bank_id_fks(conn, owner=ctx.owner)
    tables = await fetch_bank_id_tables(conn, owner=ctx.owner)
    row_movement_toggled: list[OracleBankTable] = []
    flipped: list[OracleForeignKey] = []
    try:
        await _enable_row_movement(conn, tables, row_movement_toggled)
        await _prepare_oracle_fks(conn, rigid, flipped)
        return await _move_bank_rows_oracle(conn, ctx, tables)
    finally:
        await _restore_oracle_fks(conn, list(reversed(flipped)))
        await _restore_row_movement(conn, list(reversed(row_movement_toggled)))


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


async def _configure_oracle_session(conn: OracleConnection, raw_conn: Any, schema: str) -> tuple[str | None, str]:
    """Disable parallel DML and resolve optional tenant schema on the admin Oracle session."""
    await _disable_parallel_dml(raw_conn, None)
    session_user = str(await conn.fetchval("SELECT SYS_CONTEXT('USERENV', 'SESSION_USER') FROM DUAL") or "")
    if _is_default_oracle_schema(schema, session_user):
        return None, session_user or schema
    safe_schema = schema.replace('"', '""')
    await conn.execute(f'ALTER SESSION SET CURRENT_SCHEMA = "{safe_schema}"')
    active_schema = str(await conn.fetchval("SELECT SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') FROM DUAL") or schema)
    return active_schema, active_schema


async def run_rename_bank_oracle(request: OracleRenameRequest) -> dict[str, int]:
    """Run ``rename-bank`` against an Oracle 26ai database and move its stored files."""
    oracledb = _import_oracledb()
    raw_conn = await oracledb.connect_async(**_oracle_connect_params(request.db_url))
    conn = OracleConnection(raw_conn)
    try:
        owner, schema_label = await _configure_oracle_session(conn, raw_conn, request.schema)
        ctx = OracleRenameContext(
            raw_conn=raw_conn,
            schema_label=schema_label,
            owner=owner,
            old_bank_id=request.old_bank_id,
            new_bank_id=request.new_bank_id,
            dry_run=request.dry_run,
        )
        moved = await rename_bank_oracle(conn, ctx)
        if not request.dry_run:
            spec = OracleFileMoveSpec(
                db_url=request.db_url,
                schema=request.schema,
                oracle_schema=owner,
                old_id=request.old_bank_id,
                new_id=request.new_bank_id,
            )
            files = await move_bank_files_oracle(conn, raw_conn, spec)
            typer.echo(f"Stored files: {files} re-keyed under the new bank id")
        # Oracle uses LOCAL partitioned indexes on memory_units rather than PG partial
        # per-bank vector indexes, so there are no partial indexes to rebuild.
        return moved
    finally:
        await raw_conn.close()
