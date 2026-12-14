"""Focused SQL rewrite and bind-typing helpers for ``oracle.py``."""

from __future__ import annotations

import json
import re
import uuid as _uuid_mod
from typing import Any

_SQL_TOKEN_RE = re.compile(
    r"(?P<squote>'(?:''|[^'])*')"
    r'|(?P<dquote>"(?:""|[^"])*")'
    r"|(?P<lcomment>--[^\n]*)"
    r"|(?P<bcomment>/\*[\s\S]*?\*/)"
    r"|(?P<ws>\s+)"
    r"|(?P<word>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<other>.)",
    re.DOTALL,
)
_TRIVIA_KINDS = frozenset({"ws", "lcomment", "bcomment"})
_UUID_STR_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_COALESCE_TS_NAMES = frozenset(
    {"systimestamp", "occurred_start", "occurred_end", "mentioned_at", "last_seen", "event_date"}
)


def _next_significant(tokens: list[tuple[str, str]], start: int) -> int:
    """Return index of the first non-trivia token at or after ``start``."""
    for idx in range(start, len(tokens)):
        if tokens[idx][0] not in _TRIVIA_KINDS:
            return idx
    return len(tokens)


def _is_ws(token: tuple[str, str] | None) -> bool:
    return token is not None and token[0] == "ws"


def _has_newline(token: tuple[str, str]) -> bool:
    return "\n" in token[1]


def _word_at(tokens: list[tuple[str, str]], idx: int) -> str:
    if idx < len(tokens) and tokens[idx][0] == "word":
        return tokens[idx][1].upper()
    return ""


def _match_materialized(tokens: list[tuple[str, str]], mod: int) -> tuple[str, int] | None:
    if _word_at(tokens, mod) != "MATERIALIZED":
        return None
    after = _next_significant(tokens, mod + 1)
    return ("AS", mod) if after < len(tokens) and tokens[after] == ("other", "(") else None


def _match_cte_modifier(tokens: list[tuple[str, str]], i: int) -> tuple[str, int] | None:
    """Return ``(canonical_keyword, modifier_idx)`` for ``WITH RECURSIVE`` or ``AS MATERIALIZED (``."""
    word = _word_at(tokens, i)
    if word == "WITH":
        mod = _next_significant(tokens, i + 1)
        return ("WITH", mod) if _word_at(tokens, mod) == "RECURSIVE" else None
    if word == "AS":
        return _match_materialized(tokens, _next_significant(tokens, i + 1))
    return None


def _has_comment(trivia: list[tuple[str, str]]) -> bool:
    return any(kind != "ws" for kind, _ in trivia)


def _keep_comment_trivia(trivia: list[tuple[str, str]], next_is_ws: bool) -> list[tuple[str, str]]:
    if not next_is_ws:
        return trivia
    last = trivia[-1]
    return trivia[:-1] if last[0] == "ws" and not _has_newline(last) else trivia


def _should_skip_following_ws(kept: list[tuple[str, str]], following: tuple[str, str] | None) -> bool:
    if not kept or not _is_ws(following):
        return False
    assert following is not None
    return kept[-1][0] == "ws" and _has_newline(kept[-1]) and not _has_newline(following)


def _emit_without_modifier(
    out: list[str],
    keyword: str,
    trivia: list[tuple[str, str]],
    following: tuple[str, str] | None,
) -> int:
    """Emit ``keyword`` plus preserved comments, returning how many following tokens to skip."""
    out.append(keyword)
    next_is_ws = _is_ws(following)
    if not _has_comment(trivia):
        if not next_is_ws:
            out.append(" ")
        return 0
    kept = _keep_comment_trivia(trivia, next_is_ws)
    out.extend(text for _, text in kept)
    return int(_should_skip_following_ws(kept, following))


def rewrite_cte_clauses(query: str) -> str:
    """Normalize PostgreSQL CTE modifiers (``AS MATERIALIZED``, ``WITH RECURSIVE``) for Oracle.

    Token-aware so single-quoted literals (including ``''`` escapes), double-quoted identifiers,
    and ``--`` / ``/* ... */`` comments are preserved verbatim, while comments or whitespace
    between ``WITH`` and ``RECURSIVE`` (or ``AS`` and ``MATERIALIZED``) still match.
    """
    upper = query.upper()
    if "RECURSIVE" not in upper and "MATERIALIZED" not in upper:
        return query

    tokens = [(m.lastgroup or "other", m.group(0)) for m in _SQL_TOKEN_RE.finditer(query)]
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        matched = _match_cte_modifier(tokens, i)
        if matched is None:
            out.append(tokens[i][1])
            i += 1
            continue
        keyword, mod = matched
        following = tokens[mod + 1] if mod + 1 < n else None
        skip = _emit_without_modifier(out, keyword, tokens[i + 1 : mod], following)
        i = mod + 1 + skip
    return "".join(out)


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
