"""Shared Oracle SQL/binding helpers for :mod:`hindsight_api.knowledge.store_oracle`."""

from __future__ import annotations

import array
import asyncio
import json
import logging
import re
from collections.abc import Sequence
from typing import Any, cast

from ..engine.db.oracle import OracleLiteralStr
from ..engine.search.tags import TagGroup, TagGroupAnd, TagGroupLeaf, TagGroupNot, TagGroupOr, TagsMatch
from .store import DocumentStatus, KnowledgeDocument, MediaType

logger = logging.getLogger(__name__)

_ORACLE_IN_CHUNK = 900
_MAX_KEYWORD_TERMS = 16
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _vec(values: Sequence[float]) -> array.array:
    """Bind a float sequence natively as Oracle ``DB_TYPE_VECTOR`` (FLOAT32)."""
    return array.array("f", values)


def _in_chunks(values: Sequence[Any], chunk_size: int = _ORACLE_IN_CHUNK) -> list[list[Any]]:
    return [list(values[i : i + chunk_size]) for i in range(0, len(values), chunk_size)]


def _lit(value: str) -> OracleLiteralStr:
    """Wrap a VARCHAR2 string so ``OracleConnection`` never converts UUID-shaped IDs to RAW(16)."""
    return OracleLiteralStr(value)


def _lit_opt(value: str | None) -> OracleLiteralStr | None:
    return OracleLiteralStr(value) if value is not None else None


def _parse_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if not isinstance(raw, str):
        return list(raw)
    text = raw.strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        return [str(x) for x in parsed] if isinstance(parsed, list) else []
    except ValueError:
        logger.warning("Malformed JSON in kb_documents.tags; returning empty tags list")
        return []


def _oracle_document(row: Any) -> KnowledgeDocument:
    return KnowledgeDocument(
        document_id=row["document_id"],
        filename=row["filename"],
        content_type=row["content_type"],
        media_type=cast(MediaType, row["media_type"]),
        size_bytes=int(row["size_bytes"] or 0),
        storage_key=row["storage_key"],
        content_hash=row["content_hash"],
        status=cast(DocumentStatus, row["status"]),
        error=row["error"],
        passage_count=int(row["passage_count"] or 0),
        tags=_parse_tags(row["tags"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        source_document_id=row["source_document_id"],
        content_tokens=int(row["content_tokens"] or 0),
    )


def _escape_oracle_text_term(term: str) -> str:
    """Escape a plain token for Oracle Text ``CONTAINS``."""
    return "{" + term.replace("}", "}}") + "}"


def _tag_exists_clauses(col: str, tags: Sequence[str], params: list[Any]) -> list[str]:
    clauses = []
    for tag in tags:
        params.append(_lit(tag))
        clauses.append(f"JSON_EXISTS({col}, '$[*]?(@ == $t)' PASSING ${len(params)} AS \"t\")")
    return clauses


def _oracle_exact_tags_predicate(col: str, tags: Sequence[str], params: list[Any]) -> str:
    if not tags:
        return f"AND ({col} IS NULL OR NOT JSON_EXISTS({col}, '$[*]'))"
    unique_tags = list(dict.fromkeys(tags))
    and_clauses = _tag_exists_clauses(col, unique_tags, params)
    params.append(len(unique_tags))
    count_expr = (
        f"(SELECT COUNT(DISTINCT jt.tag) FROM JSON_TABLE({col}, '$[*]' COLUMNS (tag VARCHAR2(4000) PATH '$')) jt)"
    )
    return "AND (" + " AND ".join(and_clauses) + f" AND {count_expr} = ${len(params)})"


def _oracle_tags_predicate(tags: Sequence[str], params: list[Any], alias: str, match: TagsMatch) -> str:
    """Build an Oracle JSON predicate over ``<alias>tags`` matching PostgreSQL semantics."""
    col = f"{alias}tags"
    if match == "exact":
        return _oracle_exact_tags_predicate(col, tags, params)
    if not tags:
        return ""
    clauses = _tag_exists_clauses(col, tags, params)
    joiner = " OR " if match in ("any", "any_strict") else " AND "
    combined = joiner.join(clauses)
    if match in ("any", "all"):
        return f"AND (({col} IS NULL OR NOT JSON_EXISTS({col}, '$[*]')) OR ({combined}))"
    return f"AND ({combined})"


def _oracle_tag_group_expr(group: TagGroup, params: list[Any], alias: str) -> str:
    """Compile a recursive ``TagGroup`` filter tree into Oracle SQL."""
    if isinstance(group, TagGroupLeaf):
        pred = _oracle_tags_predicate(group.tags, params, alias, group.match)
        return pred.removeprefix("AND ") if pred else "1=1"
    if isinstance(group, TagGroupAnd):
        parts = [_oracle_tag_group_expr(child, params, alias) for child in group.filters]
        return "(" + " AND ".join(parts) + ")" if parts else "1=1"
    if isinstance(group, TagGroupOr):
        parts = [_oracle_tag_group_expr(child, params, alias) for child in group.filters]
        return "(" + " OR ".join(parts) + ")" if parts else "1=0"
    if isinstance(group, TagGroupNot):
        return f"NOT ({_oracle_tag_group_expr(group.filter, params, alias)})"
    return "1=1"


def _oracle_in_clause(col: str, values: Sequence[str], params: list[Any], *, literal_str: bool = False) -> str:
    """Build a chunked ``col IN (...)`` clause safe for >1000 elements."""
    groups: list[str] = []
    for chunk in _in_chunks(values):
        placeholders = []
        for val in chunk:
            params.append(_lit(val) if literal_str else val)
            placeholders.append(f"${len(params)}")
        groups.append(f"{col} IN ({', '.join(placeholders)})")
    return "(" + " OR ".join(groups) + ")" if groups else "1=0"


async def _cancel_and_await(tasks: list[asyncio.Task[Any]]) -> None:
    pending = [t for t in tasks if not t.done()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    for task in tasks:
        if task.done() and not task.cancelled():
            task.exception()


async def _await_all_or_cancel(tasks: list[asyncio.Task[Any]]) -> None:
    """Await all tasks; cancel and await siblings immediately on error or cancellation."""
    try:
        for fut in asyncio.as_completed(tasks):
            await fut
    except BaseException:
        await _cancel_and_await(tasks)
        raise


def _passage_insert_rows(bank_id: str, items: Sequence[Any]) -> list[tuple[Any, ...]]:
    lit_bank = _lit(bank_id)
    rows: list[tuple[Any, ...]] = []
    for item in items:
        lit_doc = _lit(item.document_id)
        for p in item.passages:
            rows.append(
                (
                    lit_bank,
                    lit_doc,
                    p.index,
                    p.modality,
                    p.text,
                    p.page,
                    p.start_ms,
                    p.end_ms,
                    p.media_key,
                    _lit_opt(p.view_of),
                    _vec(p.embedding or []),
                )
            )
    return rows


def _extra_vector_rows(bank_id: str, items: Sequence[Any]) -> list[tuple[Any, ...]]:
    lit_bank = _lit(bank_id)
    rows: list[tuple[Any, ...]] = []
    for item in items:
        lit_doc = _lit(item.document_id)
        for p in item.passages:
            for v in p.extra_vectors:
                rows.append((lit_bank, lit_doc, p.index, v.role, v.n, _vec(v.embedding)))
    return rows


def _status_update_rows(bank_id: str, updates: Sequence[Any]) -> list[tuple[Any, ...]]:
    lit_bank = _lit(bank_id)
    return [(u.status, u.error, 1 if u.drop_file else 0, lit_bank, _lit(u.document_id)) for u in updates]


def _ready_doc_rows(bank_id: str, kept: Sequence[Any], moved_count: dict[str, int]) -> list[tuple[Any, ...]]:
    lit_bank = _lit(bank_id)
    return [(moved_count.get(i.document_id, 0) + len(i.passages), lit_bank, _lit(i.document_id)) for i in kept]


def _build_ranges_where_batch(bank_id: str, batch: Sequence[tuple[str, int, int]]) -> tuple[list[str], list[Any]]:
    params: list[Any] = [_lit(bank_id)]
    conds: list[str] = []
    for doc_id, first, last in batch:
        params.extend([_lit(doc_id), first, last])
        b = len(params)
        conds.append(f"(document_id = ${b - 2} AND idx BETWEEN ${b - 1} AND ${b})")
    return conds, params


def _collect_matched_ranges(rows: Sequence[Any], batch: Sequence[tuple[str, int, int]]) -> list[dict[str, Any]]:
    by_doc: dict[str, list[Any]] = {}
    for r in rows:
        by_doc.setdefault(r["document_id"], []).append(r)
    out: list[dict[str, Any]] = []
    for doc_id, first, last in batch:
        for r in by_doc.get(doc_id, []):
            if first <= r["idx"] <= last:
                out.append({**dict(r), "range_document_id": doc_id, "first": first, "last": last})
    return out


def _compute_stale_media_keys(kept: Sequence[Any], moved_keys: set[str], old_keys: Sequence[str]) -> list[str]:
    new_keys: set[str] = set(moved_keys)
    for item in kept:
        for passage in item.passages:
            if passage.media_key:
                new_keys.add(passage.media_key)
    return [k for k in old_keys if k not in new_keys]
