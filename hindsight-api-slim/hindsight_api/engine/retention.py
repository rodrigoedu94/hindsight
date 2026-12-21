"""Shared sweep limits and Oracle session retention."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from ..config import ConfigLike
from ..schema_context import _current_schema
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


def purge_table_sql(table: str, ts_col: str) -> tuple[str, str]:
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
        return cfg.retention_sweep_interval_seconds > 0 and cfg.enable_sessions and cfg.session_retention_days > 0

    async def run(self, cfg: ConfigLike) -> None:
        if self._engine is None:
            return
        cutoff = datetime.now(timezone.utc) - timedelta(days=cfg.session_retention_days)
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
                for table, column in (("session_moments", "at"), ("session_turns", "created_at")):
                    try:
                        await self.purge(table, column, cutoff)
                    except Exception:
                        logger.exception("Session retention failed for Oracle table %s.%s", schema, table)
            finally:
                _current_schema.reset(token)

    @staticmethod
    def _expired_rows_sql(table: str, column: str) -> str:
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
            f" WHERE x.{column} < $1{guard} AND ROWNUM <= $2 FOR UPDATE SKIP LOCKED"
        )

    async def purge(self, table: str, column: str, cutoff: datetime) -> None:
        if self._engine is None:
            return
        select_expired = self._expired_rows_sql(table, column)
        name = fq_table(table)
        limit = min(1000, BATCH_SIZE)
        for batch in range(MAX_BATCHES):
            if self._stop.is_set():
                return
            if batch:
                await asyncio.sleep(BATCH_PAUSE_SECONDS)
            async with acquire_with_retry(self._engine._backend, max_retries=1) as conn, conn.transaction():
                rows = await conn.fetch(
                    select_expired,
                    cutoff,
                    limit,
                )
                if rows:
                    await conn.execute(
                        f"DELETE FROM {name} WHERE ROWID = ANY($1::text[])", [row["rid"] for row in rows]
                    )
            if len(rows) < limit:
                return
