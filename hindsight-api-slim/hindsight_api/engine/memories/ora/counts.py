"""Oracle-compatible count queries for memory scopes."""

import json
from collections import Counter
from collections.abc import Callable
from typing import Any

from ...db.oracle import OracleLiteralStr
from ...search.tags import TagGroup, build_tag_groups_where_clause

# Exact expression indexed by ``idx_mu_unconsolidated`` (a9c3e5f7b1d2).
# Oracle B-trees omit 100%-NULL keys, so matching this expression yields 0 leaf
# blocks when drained and sub-millisecond INDEX RANGE/FULL SCAN when pending.
ORACLE_UNCONSOLIDATED_FBI_EXPR = (
    "CASE WHEN consolidated_at IS NULL AND consolidation_failed_at IS NULL "
    "AND fact_type IN ('experience', 'world') THEN bank_id END"
)


async def has_pending_consolidation_ora(*, conn: Any, fq_table: Callable[[str], str], bank_id: str) -> bool:
    """Whether ``bank_id`` has an unconsolidated fact, probing ``idx_mu_unconsolidated``."""
    found = await conn.fetchval(
        f"SELECT 1 FROM {fq_table('memory_units')} WHERE {ORACLE_UNCONSOLIDATED_FBI_EXPR} = $1 FETCH FIRST 1 ROW ONLY",
        OracleLiteralStr(bank_id),
    )
    return found is not None


def _quote_oracle_identifier(identifier: str) -> str:
    """Safely double-quote an Oracle schema/object identifier, escaping embedded quotes."""
    if not identifier or "\x00" in identifier:
        raise ValueError(f"Invalid Oracle identifier: {identifier!r}")
    return f'"{identifier.replace(chr(34), chr(34) * 2)}"'


async def count_consolidation_backlog_ora(*, conn: Any, schema: str, per_bank: bool) -> dict[str | None, int]:
    """Unconsolidated experience/world counts across ``schema`` via ``idx_mu_unconsolidated``."""
    table = f"{_quote_oracle_identifier(schema)}.memory_units"
    if per_bank:
        rows = await conn.fetch(
            f"SELECT {ORACLE_UNCONSOLIDATED_FBI_EXPR} AS bank_id, COUNT(*) AS count "
            f"FROM {table} "
            f"WHERE {ORACLE_UNCONSOLIDATED_FBI_EXPR} IS NOT NULL "
            f"GROUP BY {ORACLE_UNCONSOLIDATED_FBI_EXPR}"
        )
        return {row["bank_id"]: int(row["count"]) for row in rows}
    total = await conn.fetchval(f"SELECT COUNT(*) FROM {table} WHERE {ORACLE_UNCONSOLIDATED_FBI_EXPR} IS NOT NULL")
    return {None: int(total or 0)}


def _tags_list(value: Any) -> list[str]:
    """Normalize an Oracle JSON CLOB (or a decoded JSON value) into sorted tags."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            value = []
    if not isinstance(value, (list, tuple)):
        return []
    return sorted(tag for tag in value if isinstance(tag, str))


async def observation_scope_counts(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    limit: int = 100,
    offset: int = 0,
    tag_groups: list[TagGroup] | None = None,
) -> dict[str, Any]:
    """Return a sorted, paged histogram of observation tag scopes.

    Oracle stores ``tags`` as native ``JSON`` (or legacy JSON ``CLOB``), which
    cannot be grouped directly. ``JSON_SERIALIZE(... RETURNING CLOB)`` normalizes
    both storage types; compact values are hash-aggregated through a bounded
    VARCHAR2 projection while longer values are fetched individually so no
    truncated key can merge distinct scopes.
    """
    if limit < 0 or offset < 0:
        raise ValueError("limit and offset must be non-negative")

    groups = build_tag_groups_where_clause(tag_groups, 2)
    table = fq_table("memory_units")
    # 900 characters fit within 3600 bytes even with a 4-byte UTF-8 charset.
    rows = await conn.fetch(
        f"""
        WITH filtered AS (
            SELECT JSON_SERIALIZE(tags RETURNING CLOB) AS tags
            FROM {table}
            WHERE bank_id = $1 AND fact_type = 'observation' {groups.sql}
        ),
        compact_groups AS (
            SELECT DBMS_LOB.SUBSTR(tags, 900, 1) AS short_tags, COUNT(*) AS cnt
            FROM filtered
            WHERE tags IS NULL OR DBMS_LOB.GETLENGTH(tags) <= 900
            GROUP BY DBMS_LOB.SUBSTR(tags, 900, 1)
        ),
        raw_counts AS (
            SELECT TO_CLOB(short_tags) AS tags, cnt
            FROM compact_groups
            UNION ALL
            SELECT tags AS tags, 1 AS cnt
            FROM filtered
            WHERE DBMS_LOB.GETLENGTH(tags) > 900
        )
        SELECT tags, cnt FROM raw_counts
        """,
        bank_id,
        *groups.params,
    )

    counts: Counter[tuple[str, ...]] = Counter()
    for row in rows:
        counts[tuple(_tags_list(row["tags"]))] += int(row["cnt"])

    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    page = ordered[offset : offset + limit]
    return {
        "scopes": [{"tags": list(tags), "count": count} for tags, count in page],
        "total": len(ordered),
        "limit": limit,
        "offset": offset,
    }
