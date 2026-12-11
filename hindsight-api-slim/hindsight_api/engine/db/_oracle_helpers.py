"""Internal helpers shared by ``oracle.py`` for timeout, cancellation, and session cleanup."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid as _uuid_mod
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

ORACLE_TIMEOUT_CODES = ("DPY-4024", "ORA-03156")


def is_oracle_timeout(exc: BaseException) -> bool:
    """Return whether ``exc`` represents an asyncio or Oracle driver call timeout."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return True
    msg = str(exc)
    return any(code in msg for code in ORACLE_TIMEOUT_CODES)


async def fetch_with_conn_timeout(conn: Any, query: str, params: list[Any], timeout: float) -> list[Any]:
    """Fetch query rows using Oracle ``call_timeout`` when available, or ``asyncio.wait_for`` otherwise."""
    if getattr(conn, "backend_type", None) == "oracle":
        return await conn.fetch(query, *params, timeout=timeout)
    return await asyncio.wait_for(conn.fetch(query, *params), timeout=timeout)


async def fetch_fallback_with_timeout(conn: Any, query: str, params: list[Any], timeout: float) -> list[Any]:
    """Run fallback query; on Oracle, bound it via ``timeout`` and return ``[]`` if that times out too."""
    if getattr(conn, "backend_type", None) != "oracle":
        return await conn.fetch(query, *params)
    try:
        return await conn.fetch(query, *params, timeout=timeout)
    except Exception as exc:
        if is_oracle_timeout(exc):
            return []
        raise


async def run_with_call_scope_or_timeout(conn: Any, fn: Any, args: tuple[Any, ...], timeout: float) -> Any:
    """Invoke ``fn(*args)`` bounded by ``conn._call_scope(timeout)`` if supported, else ``asyncio.wait_for``."""
    call_scope = getattr(conn, "_call_scope", None)
    if callable(call_scope):
        async with call_scope(timeout):
            return await fn(*args)
    return await asyncio.wait_for(fn(*args), timeout=timeout)


def apply_call_timeout(raw_conn: Any, timeout: float | None) -> int | None:
    """Set millisecond ``call_timeout`` on ``raw_conn`` and return its previous value, if any."""
    if timeout is None or not hasattr(raw_conn, "call_timeout"):
        return None
    prev = raw_conn.call_timeout
    raw_conn.call_timeout = max(1, int(timeout * 1000))
    return prev


def restore_call_timeout(wrapper: Any, raw_conn: Any, prev_timeout: int | None) -> None:
    """Restore ``call_timeout`` unless the connection was invalidated by cancellation."""
    if prev_timeout is None or getattr(wrapper, "_closed_on_cancel", False):
        return
    try:
        raw_conn.call_timeout = prev_timeout
    except Exception:
        pass


def mark_conn_cancelled(wrapper: Any, raw_conn: Any) -> None:
    """Mark both wrapper and underlying raw connection unusable after mid-call cancellation."""
    wrapper._closed_on_cancel = True
    try:
        raw_conn._closed_on_cancel = True
    except Exception:
        pass


def is_conn_cancelled(wrapper: Any, raw_conn: Any) -> bool:
    """Return whether wrapper or raw connection was invalidated by cancellation."""
    if getattr(wrapper, "_closed_on_cancel", False):
        return True
    return bool(getattr(raw_conn, "_closed_on_cancel", False))


def session_outcome(wrapper: Any, raw_conn: Any, flags: tuple[bool, bool, bool]) -> str:
    """Compute cleanup mode ('drop', 'release_quiet', or 'release') for an ending session."""
    broken, committed, unwinding = flags
    if broken:
        return "drop"
    if is_conn_cancelled(wrapper, raw_conn):
        return "drop"
    if committed:
        return "release_quiet"
    return "release_quiet" if unwinding else "release"


def apply_remaining_call_timeout(raw_conn: Any, deadline: float | None) -> None:
    """Enforce cumulative query timeout across multi-roundtrip driver calls."""
    if deadline is None:
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Oracle query exceeded timeout")
    if hasattr(raw_conn, "call_timeout"):
        raw_conn.call_timeout = max(1, int(remaining * 1000))


def close_cursor_safely(wrapper: Any, cursor: Any) -> None:
    """Close cursor, suppressing teardown errors if the connection was cancelled mid-call."""
    if not getattr(wrapper, "_closed_on_cancel", False):
        cursor.close()
        return
    try:
        cursor.close()
    except Exception:
        pass


def coerce_uuid_value(val: Any) -> Any:
    """Convert 32-char hex strings or 16-byte RAW values to ``UUID`` when valid."""
    if isinstance(val, str) and len(val) == 32:
        return _safe_uuid(hex=val, fallback=val)
    if isinstance(val, bytes) and len(val) == 16:
        return _safe_uuid(bytes=val, fallback=val)
    return val


def _safe_uuid(*, fallback: Any, **kwargs: Any) -> Any:
    try:
        return _uuid_mod.UUID(**kwargs)
    except Exception:
        return fallback


async def execute_ignoring_dup(cursor: Any, query: str, params: dict[str, Any]) -> bool:
    """Execute a dup-ignoring INSERT; return False when ORA-00001 suppresses the row."""
    try:
        await cursor.execute(query, params)
        return True
    except Exception as e:
        if "ORA-00001" in str(e):
            return False
        raise


async def _fetch_batches_within_deadline(raw_conn: Any, fetchmany: Any, deadline: float) -> list[Any]:
    rows: list[Any] = []
    while True:
        apply_remaining_call_timeout(raw_conn, deadline)
        batch = await fetchmany()
        if not batch:
            return rows
        rows.extend(batch)


async def fetch_rows_within_deadline(raw_conn: Any, cursor: Any, deadline: float | None) -> list[Any]:
    """Fetch all cursor rows while enforcing ``deadline`` across multi-roundtrip batches."""
    if deadline is None:
        return list(await cursor.fetchall())
    fetchmany = getattr(cursor, "fetchmany", None)
    if callable(fetchmany):
        return await _fetch_batches_within_deadline(raw_conn, fetchmany, deadline)
    if time.monotonic() >= deadline:
        raise TimeoutError("Oracle query exceeded timeout")
    return list(await cursor.fetchall())


async def _release_or_drop_on_error(release_or_drop: Any, pool: Any, conn: Any) -> None:
    try:
        await release_or_drop(pool, conn, broken=False)
    except BaseException as rel_err:
        logger.warning(f"Oracle pool.release failed; discarding connection: {rel_err!r}")
        await release_or_drop(pool, conn, broken=True)
        if isinstance(rel_err, asyncio.CancelledError):
            raise


async def finalize_session_conn(release_or_drop: Any, pool: Any, conn: Any, outcome: str) -> None:
    """Drop broken connections or release healthy ones back to the pool."""
    if outcome == "drop":
        await release_or_drop(pool, conn, broken=True)
        return
    if outcome == "release_quiet":
        await _release_or_drop_on_error(release_or_drop, pool, conn)
        return
    await release_or_drop(pool, conn, broken=False)


ORACLE_POST_LOAD_STATS_TABLES: tuple[str, ...] = (
    "MEMORY_UNITS",
    "ENTITIES",
    "UNIT_ENTITIES",
    "MEMORY_LINKS",
    "KB_DOCUMENTS",
    "KB_PASSAGES",
    "KB_PASSAGE_VECTORS",
)
_ORACLE_TABLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$#]{0,127}$")


def build_gather_table_stats_plsql(
    table_names: Sequence[str] = ORACLE_POST_LOAD_STATS_TABLES,
) -> str:
    """Build an idempotent PL/SQL block to gather Oracle CBO stats on existing tables."""
    normalized: list[str] = []
    for name in table_names:
        cleaned = name.strip().upper()
        if not _ORACLE_TABLE_IDENT_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid Oracle table identifier {name!r}")
        normalized.append(cleaned)
    if not normalized:
        return "BEGIN NULL; END;"

    stmts = []
    for table in normalized:
        stmts.append(
            "SELECT COUNT(*) INTO v_exists FROM all_tables "
            f"WHERE owner = v_owner AND table_name = '{table}';\n"
            "    IF v_exists > 0 THEN\n"
            "        BEGIN\n"
            "            DBMS_STATS.GATHER_TABLE_STATS(\n"
            "                ownname          => v_owner,\n"
            f"                tabname          => '{table}',\n"
            "                estimate_percent => DBMS_STATS.AUTO_SAMPLE_SIZE,\n"
            "                method_opt       => 'FOR ALL COLUMNS SIZE AUTO',\n"
            "                cascade          => TRUE\n"
            "            );\n"
            "        EXCEPTION\n"
            "            WHEN OTHERS THEN\n"
            "                IF SQLCODE IN (-20005) THEN NULL; ELSE RAISE; END IF;\n"
            "        END;\n"
            "    END IF;"
        )
    body = "\n    ".join(stmts)
    return (
        "DECLARE\n"
        "    v_owner VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA');\n"
        "    v_exists NUMBER;\n"
        "BEGIN\n"
        f"    {body}\n"
        "END;"
    )


async def gather_oracle_table_stats(
    conn: Any,
    table_names: Sequence[str] = ORACLE_POST_LOAD_STATS_TABLES,
    *,
    timeout: float | None = None,
) -> None:
    """Gather table and local-index optimizer statistics after bulk Oracle loads."""
    backend_type = getattr(conn, "backend_type", None)
    if backend_type is not None and backend_type != "oracle":
        return
    plsql = build_gather_table_stats_plsql(table_names)
    if timeout is not None and backend_type == "oracle":
        await conn.execute(plsql, timeout=timeout)
        return
    await conn.execute(plsql)


_BATCH_INSERT_CHUNK_SIZE = 5000


async def execute_oracle_batch_insert(
    conn: Any,
    query: str,
    rows_data: Sequence[tuple[Any, ...]],
    *,
    use_filtered: bool = False,
) -> None:
    """Execute a chunked batch insert via ``executemany_filtered`` when requested."""
    for start in range(0, len(rows_data), _BATCH_INSERT_CHUNK_SIZE):
        chunk = rows_data[start : start + _BATCH_INSERT_CHUNK_SIZE]
        if use_filtered:
            await conn.executemany_filtered(query, chunk, is_ignored_error=lambda _err: False)
        else:
            await conn.executemany(query, chunk)


def map_entity_ids_by_name(rows: Sequence[Any]) -> dict[str, str]:
    """Map fetched entity rows to their lowercase lookup names."""
    id_by_name: dict[str, str] = {}
    for row in rows:
        row_id = row["id"]
        _record_name_key(id_by_name, row.get("input_name"), row_id, overwrite=True)
        _record_name_key(id_by_name, row.get("canonical_name"), row_id, overwrite=False)
        _record_name_key(id_by_name, row.get("name_lower"), row_id, overwrite=False)
    return id_by_name


def _record_name_key(target: dict[str, str], raw_name: Any, row_id: str, *, overwrite: bool) -> None:
    if not isinstance(raw_name, str) or not raw_name:
        return
    key = raw_name.lower()
    if overwrite:
        target[key] = row_id
    else:
        target.setdefault(key, row_id)


def dedup_sorted_reassert_items(
    entity_ids: Sequence[Any],
    canonical_names: Sequence[str],
    entity_kinds: Sequence[str],
) -> list[tuple[str, str, str]]:
    """Deduplicate and sort entity reassertion rows ascending by id for deterministic locking."""
    seen_ids: set[str] = set()
    sorted_items: list[tuple[str, str, str]] = []
    for entity_id, canonical_name, kind in sorted(
        zip(entity_ids, canonical_names, entity_kinds),
        key=lambda item: str(item[0]),
    ):
        eid_str = str(entity_id)
        if eid_str not in seen_ids:
            seen_ids.add(eid_str)
            sorted_items.append((eid_str, canonical_name, kind))
    return sorted_items


async def lock_existing_entity_ids(
    conn: Any,
    table: str,
    sorted_ids: Sequence[str],
    in_list_limit: int,
) -> set[str]:
    """Lock existing entity rows in deterministic id chunks and return the locked id set."""
    locked_ids: set[str] = set()
    for start in range(0, len(sorted_ids), in_list_limit):
        locked_rows = await conn.fetch(
            f"SELECT id FROM {table} WHERE id = ANY($1::uuid[]) ORDER BY id FOR UPDATE",
            sorted_ids[start : start + in_list_limit],
        )
        locked_ids.update(str(row["id"]) for row in locked_rows)
    return locked_ids


def build_temporal_neighbor_payload(
    unit_ids: Sequence[Any],
    event_dates: Sequence[datetime | str],
    fact_types: Sequence[str],
) -> list[dict[str, Any]]:
    """Serialize a batch of temporal neighbor query seeds into JSON_TABLE rows."""
    payload: list[dict[str, Any]] = []
    for uid, edate, ftype in zip(unit_ids, event_dates, fact_types):
        dt = datetime.fromisoformat(edate) if isinstance(edate, str) else edate
        utc_dt = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        payload.append(
            {
                "id": str(uid),
                "edate": utc_dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00"),
                "ftype": ftype,
            }
        )
    return payload


def build_temporal_neighbors_sql(mu_table: str) -> str:
    """Return the batched JSON_TABLE + CROSS APPLY query for temporal neighbors."""
    return f"""
                WITH src AS (
                    SELECT jt.unit_id AS from_id,
                           HEXTORAW(REPLACE(jt.unit_id, '-', '')) AS unit_raw,
                           TO_TIMESTAMP_TZ(jt.event_date_str, 'YYYY-MM-DD"T"HH24:MI:SS.FFTZH:TZM') AS event_date,
                           jt.fact_type AS fact_type
                    FROM JSON_TABLE(
                        $1, '$[*]' COLUMNS (
                            unit_id VARCHAR2(36) PATH '$.id',
                            event_date_str VARCHAR2(64) PATH '$.edate',
                            fact_type VARCHAR2(64) PATH '$.ftype'
                        )
                    ) jt
                ),
                combined AS (
                    SELECT src.from_id, bwd.id, bwd.event_date, bwd.time_diff_hours
                    FROM src
                    CROSS APPLY (
                        SELECT mu.id, mu.event_date,
                               ABS(EXTRACT(DAY FROM (mu.event_date - src.event_date)) * 24
                                   + EXTRACT(HOUR FROM (mu.event_date - src.event_date))) AS time_diff_hours
                        FROM {mu_table} mu
                        WHERE mu.bank_id = $2
                          AND mu.fact_type = src.fact_type
                          AND mu.event_date <= src.event_date
                          AND mu.id != src.unit_raw
                        ORDER BY mu.event_date DESC
                        FETCH FIRST $3 ROWS ONLY
                    ) bwd
                    UNION ALL
                    SELECT src.from_id, fwd.id, fwd.event_date, fwd.time_diff_hours
                    FROM src
                    CROSS APPLY (
                        SELECT mu.id, mu.event_date,
                               ABS(EXTRACT(DAY FROM (mu.event_date - src.event_date)) * 24
                                   + EXTRACT(HOUR FROM (mu.event_date - src.event_date))) AS time_diff_hours
                        FROM {mu_table} mu
                        WHERE mu.bank_id = $2
                          AND mu.fact_type = src.fact_type
                          AND mu.event_date > src.event_date
                          AND mu.id != src.unit_raw
                        ORDER BY mu.event_date ASC
                        FETCH FIRST $3 ROWS ONLY
                    ) fwd
                )
                SELECT from_id, id, event_date, time_diff_hours FROM (
                    SELECT combined.*,
                           ROW_NUMBER() OVER (
                               PARTITION BY combined.from_id
                               ORDER BY combined.time_diff_hours
                           ) AS rn
                    FROM combined
                ) ranked
                WHERE rn <= $3
                """
