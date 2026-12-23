"""Shared sweep limits and Oracle session retention."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from ..config import ConfigLike, _get_raw_config, normalize_config_dict
from ..schema_context import _current_schema
from .db.oracle import OracleLiteralStr
from .db_utils import acquire_with_retry
from .schema import fq_table

if TYPE_CHECKING:
    from .memory_engine import MemoryEngine

logger = logging.getLogger(__name__)

# ── retention sweep pacing ────────────────────────────────────────────────────
# Retention used to issue one unbounded `DELETE FROM <table> WHERE started_at <
# cutoff` per schema. On a table with a real backlog that is a single statement
# holding row locks for minutes while it reads the whole expired range — and the
# maintenance loop runs in every API/worker process with no leader election, so
# every pod issued it at the same hourly boundary. Observed as two concurrent
# 330s+ deletes pinned on IO.DataFileRead, blocking each other on row locks,
# saturating RDS I/O and tripling recall latency.
#
# The fix is to design the collision out rather than elect one sweeper: each chunk
# claims its rows with FOR UPDATE SKIP LOCKED, so concurrent sweepers take
# *disjoint* chunks instead of waiting on each other, and the total work stays the
# number of expired rows however many pods join in. Chunks are short, index-driven
# transactions with a pause between them, so no statement holds locks for long and
# the deletes never monopolise disk I/O.
BATCH_SIZE = 2000
# Ceiling on chunks per table per schema per run: a backstop against looping
# forever on a table that is filling faster than it drains. A full run therefore
# removes at most 2M rows per schema, and the next sweep (whose cadence is
# HINDSIGHT_API_RETENTION_SWEEP_INTERVAL_SECONDS, default hourly) continues.
MAX_BATCHES = 1000
# Breather between chunks. Paces one process at ~8k rows/s worst case; several
# pods sweeping at once multiply that, which is still orders of magnitude gentler
# than the unbounded delete this replaces.
BATCH_PAUSE_SECONDS = 0.25
# Retention tables keyed by (bank_id, session_id, seq) instead of an id.
SESSION_TABLES = ("session_moments", "session_turns")
# Session retention is per bank (``session_retention_days`` in a bank's config), so discovery cannot
# use one server window: it asks for session rows at least this old, and each schema found is then
# purged by its banks' own windows. A day, so a bank set to 1 is still found.
SESSION_MIN_DISCOVERY_DAYS = 1


# Whether a ``banks`` row may set its own ``session_retention_days`` (either key form: the field name
# or its env var name). The value itself is read by ``bank_session_days``.
MAY_SET_SESSION_DAYS = "LOWER(config::text) LIKE '%session_retention_days%'"


def bank_session_days(conn: Any, rows: Iterable[Any], default_days: int) -> dict[str, int]:
    """The window of each bank in ``rows`` (those matching ``MAY_SET_SESSION_DAYS``).

    A value that is not a non-negative integer is ignored: the bank follows the server, as config
    resolution does.
    """
    out: dict[str, int] = {}
    for r in rows:
        raw = conn.parse_json(r["config"]) if isinstance(r["config"], str) else r["config"]
        value = normalize_config_dict(raw or {}).get("session_retention_days")
        try:
            days = default_days if isinstance(value, bool) or value is None else int(value)
        except (TypeError, ValueError):
            days = default_days
        out[r["bank_id"]] = days if days >= 0 else default_days
    return out


async def read_bank_days(
    conn: Any, banks_table: str, default_days: int, banks: list[str] | None = None
) -> dict[str, int]:
    """The window of each bank that may set its own, straight off ``banks.config``; only of ``banks`` when given."""
    query = f"SELECT bank_id, config FROM {banks_table} WHERE {MAY_SET_SESSION_DAYS}"
    if banks is None:
        rows = await conn.fetch(query)
    else:
        rows = await conn.fetch(f"{query} AND bank_id = ANY($1::text[])", banks)
    return bank_session_days(conn, rows, default_days)


@dataclass(frozen=True)
class SessionWindow:
    """One purge pass: a window in days, and the banks it is for.

    ``banks`` None is every bank that sets no window of its own, which the delete itself checks.
    """

    days: int
    default_days: int
    banks_table: str
    banks: list[str] | None = None

    async def banks_now(self, conn: Any) -> list[str] | None:
        """``banks`` without those whose window changed since the sweep read it; the next sweep takes them."""
        if self.banks is None:
            return None
        own = await read_bank_days(conn, self.banks_table, self.default_days, self.banks)
        return [bank for bank in self.banks if own.get(bank) == self.days]


def session_windows(own: dict[str, int], default_days: int, banks_table: str) -> list[SessionWindow]:
    """The purge passes of one sweep: the server's window, then each one that banks set."""
    windows = [SessionWindow(default_days, default_days, banks_table)] if default_days > 0 else []
    by_days: dict[int, list[str]] = {}
    for bank_id, days in own.items():
        if days > 0:
            by_days.setdefault(days, []).append(bank_id)
    return windows + [
        SessionWindow(days, default_days, banks_table, sorted(banks)) for days, banks in sorted(by_days.items())
    ]


def session_banks_sql(banks: list[str] | None, banks_table: str) -> str:
    """The condition on ``x.bank_id`` for one of ``session_windows``'s passes; a list binds as $3."""
    if banks is not None:
        return " AND x.bank_id = ANY($3::text[])"
    return f" AND NOT EXISTS (SELECT 1 FROM {banks_table} WHERE bank_id = x.bank_id AND {MAY_SET_SESSION_DAYS})"


def purge_table_sql(table: str, ts_col: str, banks: list[str] | None = None) -> tuple[str, str]:
    """Return ``(expired_sql, delete_sql)`` for a PostgreSQL retention batch delete."""
    schema, sep, name = table.rpartition(".")
    if name not in SESSION_TABLES:
        expired_sql = f"SELECT id FROM {table} WHERE {ts_col} < $1 ORDER BY {ts_col} LIMIT $2 FOR UPDATE SKIP LOCKED"
        delete_sql = f"DELETE FROM {table} t USING expired e WHERE t.id = e.id RETURNING 1"
        return expired_sql, delete_sql
    # Keyed by (bank_id, session_id, seq), not an id. A turn not saved into the session's
    # document yet is never removed, however old: it would be lost from memory. A session
    # with `document` off never saves, so its turns expire like any other row (they were
    # kept forever before: saved_seq never moves there).
    prefix = f"{schema}{sep}"
    unsaved = (
        f" AND EXISTS (SELECT 1 FROM {prefix}sessions s"
        " WHERE s.bank_id = x.bank_id AND s.session_id = x.session_id"
        " AND (x.seq <= s.saved_seq OR s.settings->>'document' = 'false'))"
        if name == "session_turns"
        else ""
    )
    unsaved += session_banks_sql(banks, f"{prefix}banks")
    expired_sql = (
        f"SELECT x.bank_id, x.session_id, x.seq FROM {table} x WHERE x.{ts_col} < $1{unsaved} "
        f"ORDER BY x.{ts_col} LIMIT $2 FOR UPDATE SKIP LOCKED"
    )
    delete_sql = (
        f"DELETE FROM {table} t USING expired e "
        "WHERE t.bank_id = e.bank_id AND t.session_id = e.session_id AND t.seq = e.seq RETURNING 1"
    )
    return expired_sql, delete_sql


class OracleSessionRetention:
    """Sweep each schema independently, without deleting turns waiting for a save."""

    def __init__(self, engine: MemoryEngine | None, stop: asyncio.Event) -> None:
        self._engine = engine
        self._stop = stop

    @staticmethod
    def enabled(cfg: ConfigLike) -> bool:
        return cfg.retention_sweep_interval_seconds > 0 and cfg.enable_sessions

    async def run(self, cfg: ConfigLike) -> None:
        if self._engine is None:
            return
        now = datetime.now(timezone.utc)
        # Per-bank field: the guarded config refuses it. This is only the server default (#7781).
        default_days = _get_raw_config().session_retention_days
        try:
            tenants = await self._engine._tenant_extension.list_tenants()
        except Exception:
            logger.warning(
                "Oracle session retention limited to the default schema: tenant discovery failed", exc_info=True
            )
            tenants = []
        for schema in dict.fromkeys([cfg.database_schema, *(t.schema for t in tenants)]):
            token = _current_schema.set(schema)
            try:
                await self._run_schema(schema, now, default_days)
            finally:
                _current_schema.reset(token)

    async def _run_schema(self, schema: str, now: datetime, default_days: int) -> None:
        try:
            windows = session_windows(await self._bank_days(default_days), default_days, fq_table("banks"))
        except Exception:
            logger.exception("Session retention skipped for Oracle schema %s: bank windows not read", schema)
            return
        for window in windows:
            for table, column in (("session_moments", "at"), ("session_turns", "created_at")):
                try:
                    await self.purge(table, column, now - timedelta(days=window.days), window)
                except Exception:
                    logger.exception("Session retention failed for Oracle table %s.%s", schema, table)

    async def _bank_days(self, default_days: int) -> dict[str, int]:
        async with acquire_with_retry(self._engine._backend, max_retries=1) as conn:
            return await read_bank_days(conn, fq_table("banks"), default_days)

    @staticmethod
    def _expired_rows_sql(table: str, column: str, banks: list[str] | None) -> str:
        # Lock only the rows claimed by this worker. The transaction keeps their ROWIDs stable.
        guard = ""
        if table == "session_turns":
            guard = (
                f" AND EXISTS (SELECT 1 FROM {fq_table('sessions')} s"
                " WHERE s.bank_id = x.bank_id AND s.session_id = x.session_id"
                " AND (x.seq <= s.saved_seq OR JSON_VALUE(s.settings, '$.document') = 'false'))"
            )
        return (
            f"SELECT ROWIDTOCHAR(x.ROWID) AS rid FROM {fq_table(table)} x"
            f" WHERE x.{column} < $1{guard}{session_banks_sql(banks, fq_table('banks'))} AND ROWNUM <= $2 FOR UPDATE SKIP LOCKED"
        )

    async def purge(self, table: str, column: str, cutoff: datetime, window: SessionWindow | None = None) -> None:
        if self._engine is None:
            return
        limit = min(1000, BATCH_SIZE)
        for batch in range(MAX_BATCHES):
            if self._stop.is_set():
                return
            if batch:
                await asyncio.sleep(BATCH_PAUSE_SECONDS)
            if await self._delete_batch(table, column, [cutoff, limit], window) < limit:
                return

    async def _delete_batch(self, table: str, column: str, args: list[Any], window: SessionWindow | None) -> int:
        async with acquire_with_retry(self._engine._backend, max_retries=1) as conn, conn.transaction():
            banks = await window.banks_now(conn) if window else None
            if banks == []:
                return 0
            if banks is not None:
                args = [*args, [OracleLiteralStr(b) for b in banks]]
            rows = await conn.fetch(self._expired_rows_sql(table, column, banks), *args)
            if rows:
                await conn.execute(
                    f"DELETE FROM {fq_table(table)} WHERE ROWID = ANY($1::text[])", [row["rid"] for row in rows]
                )
        return len(rows)
