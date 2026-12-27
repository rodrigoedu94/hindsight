"""Internal helpers shared by ``oracle.py`` for timeout, cancellation, and session cleanup."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid as _uuid_mod
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar, overload

from ._oracle_tag_predicates import OracleScalarVarchar, expand_tag_array_predicates

logger = logging.getLogger(__name__)

ORACLE_TIMEOUT_CODES = ("DPY-4024", "ORA-03156")
_EQ_TRUE_RE = re.compile(r"(?<![<>:=])=\s*TRUE\b", re.IGNORECASE)
_EQ_FALSE_RE = re.compile(r"(?<![<>:=])=\s*FALSE\b", re.IGNORECASE)
_UUID_STR_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_SQL_PROTECTED_SPAN_RE = re.compile(
    r"(?<![\w$#])[nN]?[qQ]'(?:\[.*?\]|\{.*?\}|\(.*?\)|<.*?>|([^\s\[{(<]).*?\1)'"
    r"|'(?:''|[^'])*'"
    r'|"(?:""|[^"])*"'
    r"|--[^\n]*"
    r"|/\*.*?\*/",
    re.DOTALL,
)
# $N placeholders, or one protected span: group 2 is the placeholder number.
_PG_PARAM_OR_SPAN_RE = re.compile(_SQL_PROTECTED_SPAN_RE.pattern + r"|\$(\d+)", re.DOTALL)

__all__ = ["OracleScalarVarchar", "expand_tag_array_predicates"]


class OracleLiteralList(str):
    """JSON-serialized list whose string elements stay VARCHAR2 during ANY() expansion."""


def rewrite_boolean_eq_literals(query: str) -> str:
    """Rewrite ``= TRUE`` / ``= FALSE`` to ``= 1`` / ``= 0`` outside literals, quoted identifiers and comments."""
    lowered = query.lower()
    if "true" not in lowered and "false" not in lowered:
        return query
    parts: list[str] = []
    pos = 0
    for match in _SQL_PROTECTED_SPAN_RE.finditer(query):
        segment = query[pos : match.start()]
        if segment:
            parts.append(_EQ_FALSE_RE.sub("= 0", _EQ_TRUE_RE.sub("= 1", segment)))
        parts.append(match.group(0))
        pos = match.end()
    tail = query[pos:]
    if tail:
        parts.append(_EQ_FALSE_RE.sub("= 0", _EQ_TRUE_RE.sub("= 1", tail)))
    return "".join(parts)


def _pg_param_or_span(match: re.Match[str]) -> str:
    if match.group(2) is not None:
        return f":{match.group(2)}"
    return match.group(0)


def rewrite_pg_params(query: str) -> str:
    """Rewrite ``$N`` placeholders to ``:N`` outside literals, quoted identifiers and comments.

    A blind ``$N`` rewrite turned the valid owner ``"OTHER$1"`` into ``"OTHER:1"`` and the
    literal ``'cost is $1'`` into ``'cost is :1'``. Scanning every protected span in one
    left-to-right pass also keeps an apostrophe in a comment from opening a fake literal.
    """
    return _PG_PARAM_OR_SPAN_RE.sub(_pg_param_or_span, query) if "$" in query else query


def serialize_oracle_list_arg(
    value: list[Any] | tuple[Any, ...], *, literal_str_type: type[str], json_encoder: type[json.JSONEncoder]
) -> str:
    """Serialize a Python list bind to JSON, preserving ``OracleLiteralStr`` elements for ANY() expansion."""
    if value and any(isinstance(v, literal_str_type) for v in value):
        return OracleLiteralList(json.dumps([None if v is None else str(v) for v in value]))
    if value and (isinstance(value[0], _uuid_mod.UUID) or (isinstance(value[0], str) and _UUID_STR_RE.match(value[0]))):
        return json.dumps([None if v is None else str(v) for v in value])
    return json.dumps(value, cls=json_encoder)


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


_T = TypeVar("_T")


@overload
def ensure_utc_datetime(value: datetime) -> datetime: ...


@overload
def ensure_utc_datetime(value: None) -> None: ...


@overload
def ensure_utc_datetime(value: _T) -> _T: ...


def ensure_utc_datetime(value: Any) -> Any:
    """Attach UTC tzinfo to naive ``datetime`` values returned by Oracle.

    ``python-oracledb`` strips timezone metadata when fetching ``TIMESTAMP WITH
    TIME ZONE``, ``TIMESTAMP``, and ``SYS_EXTRACT_UTC(...)`` columns, yielding
    offset-naive ``datetime`` objects even though Hindsight stores UTC instants
    and PostgreSQL (``asyncpg``) returns offset-aware UTC datetimes. Already-aware
    datetimes, ``date`` values, ``None``, and non-datetime scalars pass through
    unchanged.
    """
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def coerce_oracle_scalar(val: Any) -> Any:
    """Coerce a scalar returned by ``OracleConnection.fetchval`` to PG-parity Python types."""
    return ensure_utc_datetime(coerce_uuid_value(val))


def is_blob_column(cursor: Any, column: int) -> bool:
    """Whether a result column is a BLOB; the driver may describe one it fetches inline as LONG RAW."""
    db_type = cursor.description[column][1]
    return getattr(db_type, "name", None) in ("DB_TYPE_BLOB", "DB_TYPE_LONG_RAW")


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
    """Execute a dup-ignoring INSERT; return False when ORA-00001 or zero rowcount suppresses the row."""
    try:
        await cursor.execute(query, params)
        rowcount = getattr(cursor, "rowcount", None)
        return True if rowcount is None else bool(rowcount)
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
        # DBMS_STATS only serves the table owner or a user with ANALYZE ANY. A least-privilege runtime
        # user is neither, and leaves statistics to the database's own collection.
        "    IF v_owner <> SYS_CONTEXT('USERENV', 'SESSION_USER') THEN\n"
        "        SELECT COUNT(*) INTO v_exists FROM session_privs WHERE privilege = 'ANALYZE ANY';\n"
        "        IF v_exists = 0 THEN RETURN; END IF;\n"
        "    END IF;\n"
        f"    {body}\n"
        "END;"
    )


ORACLE_POST_LOAD_STATS_MIN_ROWS = 100
ORACLE_POST_LOAD_STATS_TIMEOUT_S = 30.0
ORACLE_POST_LOAD_STATS_COOLDOWN_S = 300.0


@dataclass(frozen=True, slots=True)
class PostLoadStatsConfig:
    """Thresholds for best-effort post-load Oracle ``DBMS_STATS`` gathering."""

    min_rows: int = ORACLE_POST_LOAD_STATS_MIN_ROWS
    timeout: float = ORACLE_POST_LOAD_STATS_TIMEOUT_S
    cooldown_s: float = ORACLE_POST_LOAD_STATS_COOLDOWN_S


DEFAULT_POST_LOAD_STATS_CONFIG = PostLoadStatsConfig()

_LAST_POST_LOAD_STATS_AT: weakref.WeakKeyDictionary[Any, dict[str, float]] = weakref.WeakKeyDictionary()
_INFLIGHT_POST_LOAD_STATS: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()
_BACKGROUND_POST_LOAD_STATS_TASKS: weakref.WeakKeyDictionary[Any, set[asyncio.Task[bool]]] = weakref.WeakKeyDictionary()
_CANCELLED_STATS_GRACE_S = 5.0
_NIL_UUID_STR = "00000000-0000-0000-0000-000000000000"


def _current_stats_schema() -> str:
    from ..memory_engine import get_current_schema

    return get_current_schema() or "public"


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


def _can_start_post_load_stats(backend: Any, row_count: int, config: PostLoadStatsConfig, schema: str) -> bool:
    """Return True when post-load DBMS_STATS should run for *(backend, schema)*."""
    if getattr(backend, "backend_type", None) != "oracle" or row_count < config.min_rows:
        return False
    inflight = _INFLIGHT_POST_LOAD_STATS.get(backend)
    if inflight is not None and schema in inflight:
        return False
    last_by_schema = _LAST_POST_LOAD_STATS_AT.get(backend)
    last_run = last_by_schema.get(schema) if last_by_schema is not None else None
    return last_run is None or (time.monotonic() - last_run) >= config.cooldown_s


async def maybe_gather_oracle_post_load_stats(
    backend: Any,
    row_count: int,
    *,
    config: PostLoadStatsConfig = DEFAULT_POST_LOAD_STATS_CONFIG,
) -> bool:
    """Gather Oracle optimizer stats post-commit when a bulk load meets *config.min_rows*.

    No-op on non-Oracle backends, small writes below *config.min_rows*, concurrent
    in-flight gathers on the same *(backend, schema)*, or calls within *config.cooldown_s*
    of the previous attempt (including failed or timed-out attempts).
    """
    schema = _current_stats_schema()
    if not _can_start_post_load_stats(backend, row_count, config, schema):
        return False
    inflight = _INFLIGHT_POST_LOAD_STATS.setdefault(backend, set())
    inflight.add(schema)
    try:
        async with backend.acquire() as conn:
            await gather_oracle_table_stats(conn, timeout=config.timeout)
        return True
    except Exception:
        logger.warning(
            "Oracle post-load DBMS_STATS gathering failed after %d rows",
            row_count,
            exc_info=True,
        )
        return False
    finally:
        # Record cooldown even on error/timeout so repeated retains do not pile up 30s timeouts.
        _LAST_POST_LOAD_STATS_AT.setdefault(backend, {})[schema] = time.monotonic()
        inflight.discard(schema)


async def finish_oracle_post_load_stats(backend: Any, timeout: float = DEFAULT_POST_LOAD_STATS_CONFIG.timeout) -> bool:
    """Wait for the background gathers of ``backend`` before its pool closes; cancel those past ``timeout``.

    A gather still on its connection when the pool goes away crashes the interpreter. Returns False
    when a cancelled one has not let go of its connection yet.
    """
    loop = asyncio.get_running_loop()
    tasks = [task for task in _BACKGROUND_POST_LOAD_STATS_TASKS.get(backend, ()) if task.get_loop() is loop]
    if not tasks:
        return True
    _, late = await asyncio.wait(tasks, timeout=timeout)
    for task in late:
        task.cancel()
    if late:
        _, late = await asyncio.wait(late, timeout=_CANCELLED_STATS_GRACE_S)
    return not late


def schedule_oracle_post_load_stats(
    backend: Any,
    row_count: int,
    *,
    config: PostLoadStatsConfig = DEFAULT_POST_LOAD_STATS_CONFIG,
) -> asyncio.Task[bool] | None:
    """Schedule post-load DBMS_STATS in the background without blocking request latency."""
    schema = _current_stats_schema()
    if not _can_start_post_load_stats(backend, row_count, config, schema):
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    task = loop.create_task(maybe_gather_oracle_post_load_stats(backend, row_count, config=config))
    tasks = _BACKGROUND_POST_LOAD_STATS_TASKS.setdefault(backend, set())
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return task


_BATCH_INSERT_CHUNK_SIZE = 5000


@dataclass(frozen=True, slots=True)
class ReassertEntityRecord:
    """Named record for deterministic entity reassertion."""

    entity_id: str
    canonical_name: str
    entity_kind: str


@dataclass(frozen=True, slots=True)
class TemporalNeighborSeed:
    """Typed seed row serialized to JSON_TABLE for Oracle temporal neighbor lookup."""

    id: str
    edate: str
    ftype: str

    def to_json_dict(self) -> dict[str, str]:
        return {"id": self.id, "edate": self.edate, "ftype": self.ftype}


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
) -> list[ReassertEntityRecord]:
    """Deduplicate and sort entity reassertion rows ascending by id for deterministic locking."""
    seen_ids: set[str] = set()
    sorted_items: list[ReassertEntityRecord] = []
    for entity_id, canonical_name, kind in sorted(
        zip(entity_ids, canonical_names, entity_kinds),
        key=lambda item: str(item[0]),
    ):
        eid_str = str(entity_id)
        if eid_str not in seen_ids:
            seen_ids.add(eid_str)
            sorted_items.append(
                ReassertEntityRecord(entity_id=eid_str, canonical_name=canonical_name, entity_kind=kind)
            )
    return sorted_items


def build_reassert_entity_plsql(table: str) -> str:
    """Return a single-row PL/SQL block that locks an entity by id or re-inserts it."""
    return (
        f"DECLARE\n"
        f"    v_id {table}.id%TYPE;\n"
        f"BEGIN\n"
        f"    SELECT id INTO v_id FROM {table} WHERE id = $1 FOR UPDATE;\n"
        f"EXCEPTION\n"
        f"    WHEN NO_DATA_FOUND THEN\n"
        f"        BEGIN\n"
        f"            INSERT INTO {table} (id, bank_id, canonical_name, entity_kind)\n"
        f"            VALUES ($1, $2, $3, $4);\n"
        f"        EXCEPTION\n"
        f"            WHEN DUP_VAL_ON_INDEX THEN\n"
        f"                BEGIN\n"
        f"                    SELECT id INTO v_id FROM {table} WHERE id = $1 FOR UPDATE;\n"
        f"                EXCEPTION\n"
        f"                    WHEN NO_DATA_FOUND THEN NULL;\n"
        f"                END;\n"
        f"        END;\n"
        f"END;"
    )


async def lock_rows_in_id_order(
    conn: Any,
    table: str,
    sorted_ids: Sequence[str],
    chunk_size: int = _BATCH_INSERT_CHUNK_SIZE,
) -> None:
    """Lock rows one-by-one in strict *sorted_ids* order via PL/SQL ``executemany``.

    Oracle acquires row locks during scan before sorting ``ORDER BY ... FOR UPDATE``,
    so a multi-row ``FOR UPDATE`` cannot guarantee lock order. Executing a single-row
    ``SELECT ... WHERE id = $1 FOR UPDATE`` per array element in ``executemany`` keeps
    round trips bounded per chunk while enforcing strict deterministic lock ordering.
    """
    if not sorted_ids:
        return
    plsql = (
        f"DECLARE\n"
        f"    v_id {table}.id%TYPE;\n"
        f"BEGIN\n"
        f"    SELECT id INTO v_id FROM {table} WHERE id = $1 FOR UPDATE;\n"
        f"EXCEPTION\n"
        f"    WHEN NO_DATA_FOUND THEN NULL;\n"
        f"END;"
    )
    step = max(1, chunk_size)
    for start in range(0, len(sorted_ids), step):
        chunk = sorted_ids[start : start + step]
        await conn.executemany(plsql, [(row_id,) for row_id in chunk])


@dataclass(frozen=True, slots=True)
class LinkDeleteSpec:
    """Parameters for ordered Oracle ``memory_links`` deletion."""

    table: str
    lit_bank_id: Any
    unit_ids: Sequence[Any]
    keep_link_types: list[str] | None
    in_list_limit: int


def _canonical_link_sort_key(row: Any) -> tuple[str, str, str, str, str]:
    from_id = str(row["from_unit_id"])
    to_id = str(row["to_unit_id"])
    lo, hi = (from_id, to_id) if from_id <= to_id else (to_id, from_id)
    entity_val = row.get("entity_id") if isinstance(row, dict) else row["entity_id"]
    entity_key = str(entity_val) if entity_val is not None else _NIL_UUID_STR
    return (lo, hi, str(row["link_type"]), entity_key, from_id)


async def delete_unit_links_in_order(conn: Any, spec: LinkDeleteSpec) -> None:
    """Delete Oracle ``memory_links`` rows in global canonical pair order to prevent ORA-00060."""
    keep = " AND NOT (link_type = ANY($3::text[]))" if spec.keep_link_types else ""
    sorted_unit_ids = sorted({str(uid) for uid in spec.unit_ids})
    collected: list[tuple[tuple[str, str, str, str, str], tuple[str, Any, Any, Any, Any]]] = []
    seen_rids: set[str] = set()
    select_sql = f"""
        SELECT ROWIDTOCHAR(ROWID) AS rid, from_unit_id, to_unit_id, link_type, entity_id
        FROM {spec.table}
        WHERE bank_id = $2
          AND (from_unit_id = ANY($1::uuid[]) OR to_unit_id = ANY($1::uuid[])){keep}
        ORDER BY
            LEAST(from_unit_id, to_unit_id),
            GREATEST(from_unit_id, to_unit_id),
            link_type,
            COALESCE(entity_id, HEXTORAW('00000000000000000000000000000000')),
            from_unit_id
    """
    extra_args: tuple[Any, ...] = (spec.keep_link_types,) if spec.keep_link_types else ()
    for start in range(0, len(sorted_unit_ids), spec.in_list_limit):
        chunk = sorted_unit_ids[start : start + spec.in_list_limit]
        rows = await conn.fetch(select_sql, chunk, spec.lit_bank_id, *extra_args)
        for row in rows:
            rid = str(row["rid"])
            if rid not in seen_rids:
                seen_rids.add(rid)
                delete_tuple = (rid, spec.lit_bank_id, row["from_unit_id"], row["to_unit_id"], row["link_type"])
                collected.append((_canonical_link_sort_key(row), delete_tuple))
    collected.sort(key=lambda item: item[0])
    ordered_rows = [item[1] for item in collected]
    delete_sql = (
        f"DELETE FROM {spec.table} "
        "WHERE ROWID = CHARTOROWID($1) "
        "AND bank_id = $2 "
        "AND from_unit_id = $3 "
        "AND to_unit_id = $4 "
        "AND link_type = $5"
    )
    for start in range(0, len(ordered_rows), _BATCH_INSERT_CHUNK_SIZE):
        row_chunk = ordered_rows[start : start + _BATCH_INSERT_CHUNK_SIZE]
        await conn.executemany(delete_sql, row_chunk)


def build_temporal_neighbor_payload(
    unit_ids: Sequence[Any],
    event_dates: Sequence[datetime | str],
    fact_types: Sequence[str],
) -> list[TemporalNeighborSeed]:
    """Validate and normalize temporal neighbor seeds into typed records."""
    payload: list[TemporalNeighborSeed] = []
    for uid, edate, ftype in zip(unit_ids, event_dates, fact_types):
        dt = datetime.fromisoformat(edate) if isinstance(edate, str) else edate
        utc_dt = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        payload.append(
            TemporalNeighborSeed(
                id=str(uid),
                edate=utc_dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00"),
                ftype=str(ftype),
            )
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
