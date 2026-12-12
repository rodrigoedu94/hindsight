"""Vector search mode and target accuracy resolution for OracleKnowledgeStore."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class OracleVectorSearchOptions:
    """Validated vector search settings for OracleKnowledgeStore."""

    mode: str
    target_accuracy: int


def _lookup_in_source(source: Any, keys: tuple[str, ...]) -> Any:
    if source is None:
        return None
    for key in keys:
        val = getattr(source, key, None)
        if val is None and isinstance(source, Mapping):
            val = source.get(key)
        if val is not None:
            return val
    return None


def _read_config_value(config: Any, *keys: str, fallback: Any | None = None) -> Any:
    val = _lookup_in_source(config, keys)
    return val if val is not None else _lookup_in_source(fallback, keys)


def _parse_vector_mode(config: Any, fallback: Any | None = None) -> str:
    raw = _read_config_value(config, "vector_mode", "oracle_vector_search", fallback=fallback)
    mode = str(raw).strip().lower() if raw is not None else ""
    mode = mode or "exact"
    if mode not in ("exact", "approx"):
        raise ValueError(f"Invalid OracleKnowledgeStore vector_mode {mode!r}; expected 'exact' or 'approx'.")
    return mode


def _parse_target_accuracy(config: Any, fallback: Any | None = None) -> int:
    raw = _read_config_value(
        config,
        "vector_target_accuracy",
        "oracle_vector_target_accuracy",
        "target_accuracy",
        fallback=fallback,
    )
    if raw is None:
        return 95
    if isinstance(raw, str) and not raw.strip():
        return 95
    accuracy = int(raw)
    if not 1 <= accuracy <= 100:
        raise ValueError(f"Invalid OracleKnowledgeStore vector_target_accuracy {accuracy!r}; expected 1..100.")
    return accuracy


def resolve_vector_search_options(config: Any, fallback: Any | None = None) -> OracleVectorSearchOptions:
    """Validate and return named vector search options for OracleKnowledgeStore."""
    return OracleVectorSearchOptions(
        mode=_parse_vector_mode(config, fallback=fallback),
        target_accuracy=_parse_target_accuracy(config, fallback=fallback),
    )


def format_vector_fetch_clause(vector_mode: str, target_accuracy: int, pool_size: int) -> str:
    """Build the Oracle ``FETCH EXACT|APPROX FIRST`` clause."""
    if vector_mode == "approx":
        return f"FETCH APPROX FIRST {pool_size} ROWS ONLY WITH TARGET ACCURACY {target_accuracy}"
    return f"FETCH EXACT FIRST {pool_size} ROWS ONLY"


@dataclass(frozen=True, slots=True)
class ExtraVectorsQuerySpec:
    """SQL fragments for the Arm 2 extra-role-vectors search query."""

    vectors_table: str
    join_docs: str
    p_where: str
    extra_roles_sql: str


def build_extra_vectors_search_sql(
    spec: ExtraVectorsQuerySpec,
    options: OracleVectorSearchOptions,
    pool_size: int,
) -> str:
    """Build the Arm 2 extra-role-vectors SQL, preserving exact grouping before top-k."""
    if options.mode == "approx":
        fetch_clause = format_vector_fetch_clause(options.mode, options.target_accuracy, pool_size)
        return (
            f"SELECT v.document_id, v.idx, MAX(v.arm_score) AS arm_score "
            f"FROM ("
            f"SELECT x.document_id, x.idx, 1 - VECTOR_DISTANCE(x.embedding, $1, COSINE) AS arm_score "
            f"FROM {spec.vectors_table} x "
            f"{spec.join_docs}"
            f"WHERE x.bank_id = $2{spec.p_where} AND {spec.extra_roles_sql} "
            f"ORDER BY VECTOR_DISTANCE(x.embedding, $1, COSINE), x.document_id ASC, x.idx ASC "
            f"{fetch_clause}"
            f") v "
            f"GROUP BY v.document_id, v.idx "
            f"ORDER BY MAX(v.arm_score) DESC, v.document_id ASC, v.idx ASC "
            f"FETCH FIRST {pool_size} ROWS ONLY"
        )
    return (
        f"SELECT x.document_id, x.idx, MAX(1 - VECTOR_DISTANCE(x.embedding, $1, COSINE)) AS arm_score "
        f"FROM {spec.vectors_table} x "
        f"{spec.join_docs}"
        f"WHERE x.bank_id = $2{spec.p_where} AND {spec.extra_roles_sql} "
        f"GROUP BY x.document_id, x.idx "
        f"ORDER BY MAX(1 - VECTOR_DISTANCE(x.embedding, $1, COSINE)) DESC, x.document_id ASC, x.idx ASC "
        f"FETCH FIRST {pool_size} ROWS ONLY"
    )
