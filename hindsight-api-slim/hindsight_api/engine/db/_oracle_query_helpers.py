"""Focused SQL rewrite and bind-typing helpers for ``oracle.py``."""

from __future__ import annotations

import json
import re
import uuid as _uuid_mod
from typing import Any

_MATERIALIZED_CTE_RE = re.compile(r"\bAS\s+MATERIALIZED\s*\(", re.IGNORECASE)
_RECURSIVE_CTE_RE = re.compile(r"\bWITH\s+RECURSIVE\b", re.IGNORECASE)
_UUID_STR_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_COALESCE_TS_NAMES = frozenset(
    {"systimestamp", "occurred_start", "occurred_end", "mentioned_at", "last_seen", "event_date"}
)


def rewrite_cte_clauses(query: str) -> str:
    """Normalize PostgreSQL CTE modifiers (``AS MATERIALIZED``, ``WITH RECURSIVE``) for Oracle."""
    query = _MATERIALIZED_CTE_RE.sub("AS (", query)
    return _RECURSIVE_CTE_RE.sub("WITH", query)


def decode_expand_list(val: str, *, literal: bool) -> list[Any] | None:
    """Decode a JSON-encoded list bind for ``/*EXPAND:N*/``, preserving literal UUID strings when requested."""
    try:
        parsed = json.loads(val)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, list):
        return None
    if literal:
        return parsed
    return [
        _uuid_mod.UUID(item).bytes if isinstance(item, str) and _UUID_STR_RE.match(item) else item for item in parsed
    ]


def is_coalesce_timestamp_bind(query: str, key: str) -> bool:
    """Return True when ``:key`` appears as the first argument of ``COALESCE(:key, <timestamp_col>)``."""
    match = re.search(rf"COALESCE\s*\(:{key}\s*,\s*(\w+)\)", query, re.IGNORECASE)
    if match is None:
        return False
    fallback = match.group(1).lower()
    return fallback in _COALESCE_TS_NAMES or fallback.endswith("_at")


def find_batch_null_timestamp_keys(rows: list[dict[str, Any]], skip_keys: set[str], query: str) -> list[str]:
    """Return bind keys that are NULL in every batch row and feed a timestamp ``COALESCE``."""
    if not query or not rows:
        return []
    return [
        key
        for key in rows[0]
        if key not in skip_keys and is_coalesce_timestamp_bind(query, key) and all(row.get(key) is None for row in rows)
    ]
