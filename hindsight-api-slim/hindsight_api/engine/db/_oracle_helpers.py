"""Internal helpers shared by ``oracle.py`` for timeout, cancellation, and session cleanup."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
import time
import uuid as _uuid_mod
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

ORACLE_TIMEOUT_CODES = ("DPY-4024", "ORA-03156")
_MAX_MULTIVALUE_TAG_BINDS = 64
_MAX_MULTIVALUE_TAG_BYTES = 4000


class OracleScalarVarchar(str):
    """Scalar string bound explicitly as ``VARCHAR2`` (bypassing JSON/CLOB coercion)."""


_REWRITTEN_TAG_OVERLAP_RE = re.compile(
    r"EXISTS\s*\(\s*SELECT\s+1\s+FROM\s+JSON_TABLE\(:(\w+),\s*'\$\[\*\]'\s+COLUMNS\s+\(val\s+VARCHAR2\(256\)\s+PATH\s+'\$'\)\)\s+jt\s+"
    r'WHERE\s+JSON_EXISTS\(([\w.]+),\s*\'\$\[\*\]\?\(@ == \$v\)\'\s+PASSING\s+jt\.val\s+AS\s+"v"\)\)',
)
_REWRITTEN_TAG_CONTAINS_RE = re.compile(
    r"\(\s*SELECT\s+COUNT\(\*\)\s+FROM\s+JSON_TABLE\(:(\w+),\s*'\$\[\*\]'\s+COLUMNS\s+\(val\s+VARCHAR2\(256\)\s+PATH\s+'\$'\)\)\s+jt\s+"
    r'WHERE\s+JSON_EXISTS\(([\w.]+),\s*\'\$\[\*\]\?\(@ == \$v\)\'\s+PASSING\s+jt\.val\s+AS\s+"v"\)\)\s*=\s*'
    r"JSON_VALUE\(:(\w+),\s*'\$\.size\(\)'\s+RETURNING\s+NUMBER\)",
)


def _decode_raw_tag_sequence(raw: Any) -> list[Any] | None:
    if isinstance(raw, (list, tuple)):
        return list(raw)
    if not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, list) else None


def _extract_tag_list(raw: Any) -> list[str] | None:
    items = _decode_raw_tag_sequence(raw)
    if items is None or len(items) > _MAX_MULTIVALUE_TAG_BINDS:
        return None
    if not all(isinstance(v, str) for v in items):
        return None
    if any(len(v.encode("utf-8")) > _MAX_MULTIVALUE_TAG_BYTES for v in items):
        return None
    return list(dict.fromkeys(items))


def _needs_tag_expansion(query: str, params: dict[str, Any] | None) -> bool:
    if params is None:
        return False
    return "JSON_TABLE(" in query and "JSON_EXISTS(" in query


def expand_tag_array_predicates(
    query: str,
    params: dict[str, Any] | None,
) -> tuple[str, dict[str, Any] | None]:
    """Rewrite bounded ``JSON_TABLE`` tag array predicates into ``MULTIVALUE``-indexable ``JSON_EXISTS``.

    Oracle 26ai's ``MULTIVALUE INDEX`` requires direct ``JSON_EXISTS(col, '$[*]?(@.string() in (...))')``
    (for overlap / ``&&``) or ``AND``-joined ``JSON_EXISTS(col, '$[*]?(@.string() == $t)')``
    (for containment / ``@>``) predicates instead of correlated ``JSON_TABLE`` subqueries.
    The expanded SQL also executes cleanly against legacy ``CLOB`` JSON columns.
    """
    if not _needs_tag_expansion(query, params):
        return query, params
    assert params is not None

    slot_counter = itertools.count(0)
    consumed_keys: set[str] = set()

    def _replace_overlap(match: re.Match[str]) -> str:
        param_key, col = match.group(1), match.group(2)
        tags = _extract_tag_list(params.get(param_key))
        if tags is None:
            return match.group(0)
        consumed_keys.add(param_key)
        if not tags:
            return "1=0"
        slot = next(slot_counter)
        var_names = [f"$t{i}" for i in range(len(tags))]
        passing_parts: list[str] = []
        for i, tag in enumerate(tags):
            bind_name = f"tag{slot}_{i}"
            params[bind_name] = OracleScalarVarchar(tag)
            passing_parts.append(f':{bind_name} AS "t{i}"')
        return f"JSON_EXISTS({col}, '$[*]?(@.string() in ({', '.join(var_names)}))' PASSING {', '.join(passing_parts)})"

    def _replace_contains(match: re.Match[str]) -> str:
        param_key, col, size_key = match.group(1), match.group(2), match.group(3)
        if param_key != size_key:
            return match.group(0)
        tags = _extract_tag_list(params.get(param_key))
        if tags is None:
            return match.group(0)
        consumed_keys.add(param_key)
        if not tags:
            return "1=1"
        slot = next(slot_counter)
        clauses: list[str] = []
        for i, tag in enumerate(tags):
            bind_name = f"tag{slot}_{i}"
            params[bind_name] = OracleScalarVarchar(tag)
            clauses.append(f"JSON_EXISTS({col}, '$[*]?(@.string() == $t0)' PASSING :{bind_name} AS \"t0\")")
        return "(" + " AND ".join(clauses) + ")"

    updated = _REWRITTEN_TAG_OVERLAP_RE.sub(_replace_overlap, query)
    updated = _REWRITTEN_TAG_CONTAINS_RE.sub(_replace_contains, updated)
    for key in consumed_keys:
        if not re.search(rf":{re.escape(key)}\b", updated):
            params.pop(key, None)
    return updated, params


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

_LAST_POST_LOAD_STATS_AT: weakref.WeakKeyDictionary[Any, float] = weakref.WeakKeyDictionary()
_INFLIGHT_POST_LOAD_STATS: weakref.WeakSet[Any] = weakref.WeakSet()
_BACKGROUND_POST_LOAD_STATS_TASKS: set[asyncio.Task[bool]] = set()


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


def _can_start_post_load_stats(backend: Any, row_count: int, config: PostLoadStatsConfig) -> bool:
    """Return True when post-load DBMS_STATS should run for *backend*."""
    if getattr(backend, "backend_type", None) != "oracle" or row_count < config.min_rows:
        return False
    if backend in _INFLIGHT_POST_LOAD_STATS:
        return False
    last_run = _LAST_POST_LOAD_STATS_AT.get(backend)
    return last_run is None or (time.monotonic() - last_run) >= config.cooldown_s


async def maybe_gather_oracle_post_load_stats(
    backend: Any,
    row_count: int,
    *,
    config: PostLoadStatsConfig = DEFAULT_POST_LOAD_STATS_CONFIG,
) -> bool:
    """Gather Oracle optimizer stats post-commit when a bulk load meets *config.min_rows*.

    No-op on non-Oracle backends, small writes below *config.min_rows*, concurrent
    in-flight gathers on the same backend, or calls within *config.cooldown_s*.
    Runs best-effort on a fresh connection so stats collection never fails a write.
    """
    if not _can_start_post_load_stats(backend, row_count, config):
        return False
    _INFLIGHT_POST_LOAD_STATS.add(backend)
    try:
        async with backend.acquire() as conn:
            await gather_oracle_table_stats(conn, timeout=config.timeout)
        _LAST_POST_LOAD_STATS_AT[backend] = time.monotonic()
        return True
    except Exception:
        logger.warning(
            "Oracle post-load DBMS_STATS gathering failed after %d rows",
            row_count,
            exc_info=True,
        )
        return False
    finally:
        _INFLIGHT_POST_LOAD_STATS.discard(backend)


def schedule_oracle_post_load_stats(
    backend: Any,
    row_count: int,
    *,
    config: PostLoadStatsConfig = DEFAULT_POST_LOAD_STATS_CONFIG,
) -> asyncio.Task[bool] | None:
    """Schedule post-load DBMS_STATS in the background without blocking request latency."""
    if not _can_start_post_load_stats(backend, row_count, config):
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    task = loop.create_task(maybe_gather_oracle_post_load_stats(backend, row_count, config=config))
    _BACKGROUND_POST_LOAD_STATS_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_POST_LOAD_STATS_TASKS.discard)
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


async def delete_unit_links_in_order(conn: Any, spec: LinkDeleteSpec) -> None:
    """Delete Oracle ``memory_links`` rows in canonical pair order to prevent ORA-00060 deadlocks."""
    keep = " AND NOT (link_type = ANY($3::text[]))" if spec.keep_link_types else ""
    sorted_unit_ids = sorted({str(uid) for uid in spec.unit_ids})
    ordered_rows: list[tuple[str, Any, Any, Any, Any]] = []
    seen_rids: set[str] = set()
    select_sql = f"""
        SELECT ROWIDTOCHAR(ROWID) AS rid, from_unit_id, to_unit_id, link_type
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
                ordered_rows.append((rid, spec.lit_bank_id, row["from_unit_id"], row["to_unit_id"], row["link_type"]))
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
