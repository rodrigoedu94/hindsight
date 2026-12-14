"""Oracle slim retrieval context and single-roundtrip post-trim hydration.

Keeps wide Oracle recall arms (semantic, BM25, SQL/PGQ) free of CLOB column reads
and defers payload materialization until ``PostgresMemories.hydrate_results()``
runs once over the ``<= max_candidates`` survivors after fusion/trim.
"""

from __future__ import annotations

import json
import uuid
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any

from ...db.ops import memory_unit_columns
from ...db.oracle import OracleLiteralStr
from ...db_utils import acquire_with_retry
from ...schema import fq_store_table as fq_table
from ...search.tags import (
    TagGroup,
    TagsMatch,
    build_tag_groups_where_clause,
    build_tags_where_clause_simple,
)
from ...search.types import RetrievalResult

SLIM_RECALL_COLS = "id, fact_type"
_FULL_RECALL_COLS = (
    "id, text, context, event_date, occurred_start, occurred_end, mentioned_at, "
    "fact_type, document_id, chunk_id, tags, metadata, proof_count"
)
_HYDRATE_COLS = f"{_FULL_RECALL_COLS}, source_memory_ids"


@dataclass(frozen=True, slots=True)
class PgqProjection:
    """Column projection mode for Oracle SQL/PGQ expansion CTEs."""

    slim: bool = False
    include_tags: bool = False

    @property
    def is_id_only(self) -> bool:
        return self.slim and not self.include_tags


@dataclass(frozen=True, slots=True)
class PgqExpandedCteSpec:
    """Specification for a PGQ arm's final projection CTE."""

    cte_name: str
    top_cte: str
    top_alias: str
    id_col: str
    mu_table: str
    fact_type_sql: str
    source_label: str
    projection: PgqProjection
    bank_id_bind: str | None = None


def build_pgq_expanded_cte(spec: PgqExpandedCteSpec) -> str:
    """Build the final projection CTE for a PGQ arm (full rows vs slim post-trim hydration)."""
    if spec.projection.is_id_only:
        return f"""{spec.cte_name} AS (
                SELECT {spec.top_alias}.{spec.id_col} AS id, {spec.fact_type_sql} AS fact_type,
                       {spec.top_alias}.score, '{spec.source_label}' AS source
                FROM {spec.top_cte} {spec.top_alias}
                ORDER BY {spec.top_alias}.score DESC
            )"""
    cols = "mu.id, mu.fact_type, mu.tags" if spec.projection.slim else memory_unit_columns("mu", indent=23)
    bank_where = f"\n                WHERE mu.bank_id = {spec.bank_id_bind}" if spec.bank_id_bind else ""
    return f"""{spec.cte_name} AS (
                SELECT /*+ LEADING({spec.top_alias}) USE_NL(mu) */ {cols},
                       {spec.top_alias}.score, '{spec.source_label}' AS source
                FROM {spec.top_cte} {spec.top_alias}
                JOIN {spec.mu_table} mu ON mu.id = {spec.top_alias}.{spec.id_col}{bank_where}
                ORDER BY {spec.top_alias}.score DESC
            )"""


@dataclass(slots=True)
class OracleSlimRecallContext:
    """Per-task slim-recall state shared between Oracle recall arms and ``hydrate_results``."""

    pool: Any
    include_tags: bool = False
    tags: list[str] | None = None
    tag_groups: list[TagGroup] | None = None
    tags_match: TagsMatch = "any"


_ORACLE_SLIM_RECALL_CTX: ContextVar[OracleSlimRecallContext | None] = ContextVar("oracle_slim_recall_ctx", default=None)
_DEFAULT_PGQ_PROJECTION = PgqProjection()


def get_oracle_slim_recall_context() -> OracleSlimRecallContext | None:
    """Return the active Oracle slim-recall context for the current task, or ``None``."""
    return _ORACLE_SLIM_RECALL_CTX.get()


def active_pgq_projection() -> PgqProjection:
    """Return the active PGQ projection for this task (defaults to full rows)."""
    slim_ctx = _ORACLE_SLIM_RECALL_CTX.get()
    if slim_ctx is None:
        return _DEFAULT_PGQ_PROJECTION
    return PgqProjection(slim=True, include_tags=slim_ctx.include_tags)


def configure_oracle_slim_recall(
    pool: Any,
    *,
    tags: list[str] | None,
    tag_groups: list[TagGroup] | None,
    tags_match: TagsMatch,
) -> bool:
    """Return True when slim Oracle recall applies, updating tag projection and hydration scope."""
    slim_ctx = _ORACLE_SLIM_RECALL_CTX.get()
    if slim_ctx is None or getattr(pool, "backend_type", None) != "oracle":
        return False
    slim_ctx.include_tags = bool(tags or tag_groups or tags_match == "exact")
    slim_ctx.tags = list(tags) if tags else None
    slim_ctx.tag_groups = list(tag_groups) if tag_groups else None
    slim_ctx.tags_match = tags_match
    return True


def enter_oracle_slim_recall(pool: Any) -> Token[OracleSlimRecallContext | None] | None:
    """Enable slim Oracle recall for this task when ``pool`` targets Oracle; return reset token."""
    if getattr(pool, "backend_type", None) != "oracle":
        return None
    return _ORACLE_SLIM_RECALL_CTX.set(OracleSlimRecallContext(pool=pool))


def exit_oracle_slim_recall(token: Token[OracleSlimRecallContext | None] | None) -> None:
    """Restore the previous slim-recall context."""
    if token is not None:
        _ORACLE_SLIM_RECALL_CTX.reset(token)


def _decode_json_field(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def _normalize_source_ids(value: Any) -> list[str]:
    decoded = _decode_json_field(value)
    if not isinstance(decoded, (list, tuple)):
        return []
    return [str(item) for item in decoded if item is not None]


def _parse_hydrate_uuids(unit_ids: list[str]) -> list[uuid.UUID]:
    parsed: list[uuid.UUID] = []
    for unit_id in unit_ids:
        try:
            parsed.append(uuid.UUID(str(unit_id)))
        except (ValueError, AttributeError, TypeError):
            continue
    return parsed


def _apply_hydrated_row(result: RetrievalResult, row: dict[str, Any]) -> None:
    result.text = row["text"]
    result.context = row.get("context")
    result.event_date = row.get("event_date")
    result.occurred_start = row.get("occurred_start")
    result.occurred_end = row.get("occurred_end")
    result.mentioned_at = row.get("mentioned_at")
    result.fact_type = row.get("fact_type") or result.fact_type
    result.document_id = row.get("document_id")
    result.chunk_id = row.get("chunk_id")
    result.tags = _decode_json_field(row.get("tags"))
    result.metadata = _decode_json_field(row.get("metadata"))
    result.proof_count = row.get("proof_count")
    if result.fact_type == "observation" and "source_memory_ids" in row:
        result.source_memory_ids = _normalize_source_ids(row.get("source_memory_ids"))
    result.hydrated = True


def _apply_hydrated_rows(unhydrated: list[RetrievalResult], rows: list[Any]) -> None:
    rows_by_id = {str(r["id"]): dict(r) for r in rows}
    for result in unhydrated:
        row = rows_by_id.get(result.id)
        if row is not None:
            _apply_hydrated_row(result, row)


def _build_hydrate_scope_sql(
    tags: list[str] | None,
    tags_match: TagsMatch,
    tag_groups: list[TagGroup] | None,
) -> tuple[str, list[Any]]:
    tags_clause = build_tags_where_clause_simple(tags, 3, match=tags_match)
    groups_offset = 3 + (1 if tags else 0)
    built_groups = build_tag_groups_where_clause(tag_groups, groups_offset)
    params: list[Any] = []
    if tags:
        params.append(list(tags))
    params.extend(built_groups.params)
    clauses = " ".join(part for part in (tags_clause, built_groups.sql) if part)
    return clauses, params


async def hydrate_results_ora(
    slim_ctx: OracleSlimRecallContext,
    *,
    bank_id: str,
    results: list[RetrievalResult],
) -> None:
    """Hydrate unhydrated Oracle slim ``RetrievalResult`` rows in place, re-enforcing tag scope.

    Rows deleted or retagged outside the active scope between the slim arm scan and hydration
    are excluded from SQL and pruned from ``results`` rather than retained with empty text.
    """
    unhydrated = [r for r in results if not getattr(r, "hydrated", True)]
    if not unhydrated:
        return
    uuids = _parse_hydrate_uuids(list(dict.fromkeys(r.id for r in unhydrated)))
    if not uuids:
        results[:] = [r for r in results if getattr(r, "hydrated", True)]
        return
    scope_sql, scope_params = _build_hydrate_scope_sql(slim_ctx.tags, slim_ctx.tags_match, slim_ctx.tag_groups)
    sql = (
        f"SELECT {_HYDRATE_COLS} FROM {fq_table('memory_units')} "
        f"WHERE bank_id = $1 AND id = ANY($2::uuid[]) {scope_sql}"
    )
    async with acquire_with_retry(slim_ctx.pool) as conn:
        rows = await conn.fetch(sql, OracleLiteralStr(bank_id), uuids, *scope_params)
    _apply_hydrated_rows(unhydrated, list(rows))
    results[:] = [r for r in results if getattr(r, "hydrated", True)]
