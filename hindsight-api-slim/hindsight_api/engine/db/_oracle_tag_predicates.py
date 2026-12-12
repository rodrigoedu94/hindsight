"""Oracle tag-array predicate expansion for MULTIVALUE-indexed JSON_EXISTS and oversized CLOB fallback."""

from __future__ import annotations

import itertools
import json
import re
from typing import Any

_MAX_MULTIVALUE_TAG_BINDS = 64
_MAX_MULTIVALUE_TAG_BYTES = 4000


class OracleScalarVarchar(str):
    """Scalar string bound explicitly as ``VARCHAR2`` (bypassing JSON/CLOB coercion)."""


_REWRITTEN_TAG_OVERLAP_RE = re.compile(
    r"EXISTS\s*\(\s*SELECT\s+1\s+FROM\s+JSON_TABLE\(:(\w+),\s*'\$\[\*\]'\s+COLUMNS\s+\(val\s+VARCHAR2\((?:256|4000)\)\s+PATH\s+'\$'\)\)\s+jt\s+"
    r'WHERE\s+JSON_EXISTS\(([\w.]+),\s*\'\$\[\*\]\?\(@ == \$v\)\'\s+PASSING\s+jt\.val\s+AS\s+"v"\)\)',
)
_REWRITTEN_TAG_CONTAINS_RE = re.compile(
    r"\(\s*SELECT\s+COUNT\(\*\)\s+FROM\s+JSON_TABLE\(:(\w+),\s*'\$\[\*\]'\s+COLUMNS\s+\(val\s+VARCHAR2\((?:256|4000)\)\s+PATH\s+'\$'\)\)\s+jt\s+"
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
    return list(dict.fromkeys(items))


def _is_scalar_tag(tag: str) -> bool:
    return len(tag.encode("utf-8")) <= _MAX_MULTIVALUE_TAG_BYTES


def _oversized_clob_exists(col: str, bind_name: str) -> str:
    return (
        f"EXISTS (SELECT 1 FROM JSON_TABLE({col}, '$[*]' COLUMNS (val CLOB PATH '$')) jto "
        f"WHERE DBMS_LOB.COMPARE(jto.val, TO_CLOB(:{bind_name})) = 0)"
    )


def _build_overlap_clause(col: str, tags: list[str], slot: int, params: dict[str, Any]) -> str:
    scalar_tags = [t for t in tags if _is_scalar_tag(t)]
    oversized_tags = [t for t in tags if not _is_scalar_tag(t)]
    parts: list[str] = []
    bind_idx = 0
    if scalar_tags:
        var_names = [f"$t{i}" for i in range(len(scalar_tags))]
        passing_parts: list[str] = []
        for i, tag in enumerate(scalar_tags):
            bind_name = f"tag{slot}_{bind_idx}"
            bind_idx += 1
            params[bind_name] = OracleScalarVarchar(tag)
            passing_parts.append(f':{bind_name} AS "t{i}"')
        parts.append(
            f"JSON_EXISTS({col}, '$[*]?(@.string() in ({', '.join(var_names)}))' PASSING {', '.join(passing_parts)})"
        )
    for tag in oversized_tags:
        bind_name = f"tag{slot}_{bind_idx}"
        bind_idx += 1
        params[bind_name] = tag
        parts.append(_oversized_clob_exists(col, bind_name))
    return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"


def _build_contains_clause(col: str, tags: list[str], slot: int, params: dict[str, Any]) -> str:
    clauses: list[str] = []
    for i, tag in enumerate(tags):
        bind_name = f"tag{slot}_{i}"
        if _is_scalar_tag(tag):
            params[bind_name] = OracleScalarVarchar(tag)
            clauses.append(f"JSON_EXISTS({col}, '$[*]?(@.string() == $t0)' PASSING :{bind_name} AS \"t0\")")
        else:
            params[bind_name] = tag
            clauses.append(_oversized_clob_exists(col, bind_name))
    return "(" + " AND ".join(clauses) + ")"


def expand_tag_array_predicates(
    query: str,
    params: dict[str, Any] | None,
) -> tuple[str, dict[str, Any] | None]:
    """Rewrite bounded ``JSON_TABLE`` tag array predicates into ``MULTIVALUE``-indexable ``JSON_EXISTS``.

    Oracle 26ai's ``MULTIVALUE INDEX`` requires direct ``JSON_EXISTS(col, '$[*]?(@.string() in (...))')``
    (for overlap / ``&&``) or ``AND``-joined ``JSON_EXISTS(col, '$[*]?(@.string() == $t)')``
    (for containment / ``@>``) predicates instead of correlated ``JSON_TABLE`` subqueries.
    Tags within SQL ``VARCHAR2`` limits bind as ``OracleScalarVarchar``; oversized tags (``> 4000`` bytes)
    keep full-precision matching via ``CLOB`` projection and ``DBMS_LOB.COMPARE``.
    """
    if params is None:
        return query, params
    if "JSON_TABLE(" not in query:
        return query, params
    if "JSON_EXISTS(" not in query:
        return query, params

    slot_counter = itertools.count(0)
    consumed_keys: set[str] = set()

    def _replace_overlap(match: re.Match[str]) -> str:
        param_key, col = match.group(1), match.group(2)
        tags = _extract_tag_list(params.get(param_key))
        if tags is None:
            return match.group(0)
        consumed_keys.add(param_key)
        return _build_overlap_clause(col, tags, next(slot_counter), params) if tags else "1=0"

    def _replace_contains(match: re.Match[str]) -> str:
        param_key, col, size_key = match.group(1), match.group(2), match.group(3)
        if param_key != size_key:
            return match.group(0)
        tags = _extract_tag_list(params.get(param_key))
        if tags is None:
            return match.group(0)
        consumed_keys.add(param_key)
        return _build_contains_clause(col, tags, next(slot_counter), params) if tags else "1=1"

    updated = _REWRITTEN_TAG_OVERLAP_RE.sub(_replace_overlap, query)
    updated = _REWRITTEN_TAG_CONTAINS_RE.sub(_replace_contains, updated)
    for key in consumed_keys:
        if not re.search(rf":{re.escape(key)}\b", updated):
            params.pop(key, None)
    return updated, params
