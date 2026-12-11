"""Shared Oracle helper utilities for batch operations and post-load optimizer stats."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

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
_BATCH_INSERT_CHUNK_SIZE = 5000
_NIL_UUID_STR = "00000000-0000-0000-0000-000000000000"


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
