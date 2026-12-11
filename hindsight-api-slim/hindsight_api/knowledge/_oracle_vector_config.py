"""Vector search mode and target accuracy resolution for OracleKnowledgeStore."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _read_config_value(config: Any, *keys: str) -> Any:
    for key in keys:
        val = getattr(config, key, None)
        if val is None and isinstance(config, Mapping):
            val = config.get(key)
        if val is not None:
            return val
    return None


def _parse_vector_mode(config: Any) -> str:
    raw = _read_config_value(config, "vector_mode")
    mode = str(raw).strip().lower() if raw is not None else ""
    mode = mode or "exact"
    if mode not in ("exact", "approx"):
        raise ValueError(f"Invalid OracleKnowledgeStore vector_mode {mode!r}; expected 'exact' or 'approx'.")
    return mode


def _parse_target_accuracy(config: Any) -> int:
    raw = _read_config_value(config, "vector_target_accuracy", "target_accuracy")
    if raw is None:
        return 95
    if isinstance(raw, str) and not raw.strip():
        return 95
    accuracy = int(raw)
    if not 1 <= accuracy <= 100:
        raise ValueError(f"Invalid OracleKnowledgeStore vector_target_accuracy {accuracy!r}; expected 1..100.")
    return accuracy


def resolve_vector_search_options(config: Any) -> tuple[str, int]:
    """Validate and return ``(vector_mode, target_accuracy)`` for OracleKnowledgeStore."""
    return _parse_vector_mode(config), _parse_target_accuracy(config)


def format_vector_fetch_clause(vector_mode: str, target_accuracy: int, pool_size: int) -> str:
    """Build the Oracle ``FETCH EXACT|APPROX FIRST`` clause."""
    if vector_mode == "approx":
        return f"FETCH APPROX FIRST {pool_size} ROWS ONLY WITH TARGET ACCURACY {target_accuracy}"
    return f"FETCH EXACT FIRST {pool_size} ROWS ONLY"
