"""Oracle AI Database 26ai implementation of :class:`KnowledgeStore`."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from ..engine.db_utils import acquire_with_retry
from ..engine.schema import fq_table
from ..schema_context import get_current_schema
from ._oracle_kb_common import (
    _WORD_RE,
    _build_ranges_where_batch,
    _collect_matched_ranges,
    _compute_stale_media_keys,
    _escape_oracle_text_term,
    _extra_vector_rows,
    _in_chunks,
    _lit,
    _lit_opt,
    _oracle_document,
    _oracle_in_clause,
    _passage_insert_rows,
    _ready_doc_rows,
    _status_update_rows,
)
from ._oracle_kb_search import _KbSearchRequest, execute_kb_search
from ._oracle_vector_config import resolve_vector_search_options
from .store import (
    _DOC_COLUMNS,
    _MOVE_WINDOW,
    _PASSAGE_COLUMNS,
    BankStats,
    DocumentPage,
    KnowledgeDocument,
    KnowledgePassage,
    KnowledgeStore,
    PassageReplacement,
    PassagesReplaced,
    PassageStage,
    StatusUpdate,
    StoreSearchResult,
    TagCount,
    TagPage,
    TimeBucket,
    _chunks,
    _passage,
)

__all__ = ["OracleKnowledgeStore", "_WORD_RE", "_escape_oracle_text_term", "_lit"]

_MERGE_DOCUMENTS_SQL_TEMPLATE = (
    "MERGE INTO {table} target "
    "USING (SELECT $1 AS bank_id, $2 AS document_id, $3 AS filename, $4 AS content_type, "
    "$5 AS media_type, $6 AS size_bytes, $7 AS storage_key, $8 AS content_hash, "
    "$9 AS status, $10 AS tags, $11 AS source_document_id, $12 AS content_tokens FROM DUAL) src "
    "ON (target.bank_id = src.bank_id AND target.document_id = src.document_id) "
    "WHEN MATCHED THEN UPDATE SET "
    "target.filename = src.filename, target.content_type = src.content_type, "
    "target.media_type = src.media_type, target.size_bytes = src.size_bytes, "
    "target.storage_key = src.storage_key, target.content_hash = src.content_hash, "
    "target.status = src.status, target.error = NULL, target.tags = src.tags, "
    "target.source_document_id = src.source_document_id, target.content_tokens = src.content_tokens, "
    "target.updated_at = SYSTIMESTAMP "
    "WHEN NOT MATCHED THEN INSERT "
    "(bank_id, document_id, filename, content_type, media_type, size_bytes, storage_key, "
    "content_hash, status, error, tags, source_document_id, content_tokens) "
    "VALUES (src.bank_id, src.document_id, src.filename, src.content_type, src.media_type, "
    "src.size_bytes, src.storage_key, src.content_hash, src.status, NULL, src.tags, "
    "src.source_document_id, src.content_tokens)"
)


def _item_matches_held(item: Any, held: dict[str, str | None]) -> bool:
    if item.document_id not in held:
        return False
    if item.storage_key is None:
        return True
    return held[item.document_id] == item.storage_key


def _partition_held_items(items: Sequence[Any], held: dict[str, str | None]) -> tuple[list[Any], list[str]]:
    kept: list[Any] = []
    skipped: list[str] = []
    for item in items:
        if _item_matches_held(item, held):
            kept.append(item)
        else:
            skipped.append(item.document_id)
    return kept, skipped


def _merge_batch_rows(bank_id: str, ordered: list[KnowledgeDocument]) -> list[tuple[Any, ...]]:
    return [
        (
            _lit(bank_id),
            _lit(d.document_id),
            d.filename,
            d.content_type,
            d.media_type,
            d.size_bytes,
            d.storage_key,
            d.content_hash,
            d.status,
            json.dumps(d.tags),
            _lit_opt(d.source_document_id),
            d.content_tokens,
        )
        for d in ordered
    ]


def _maybe_advance_last_at(stats: BankStats, last_at: Any) -> None:
    if last_at is None:
        return
    if stats.last_document_at is None or last_at > stats.last_document_at:
        stats.last_document_at = last_at


def _accumulate_stat_row(stats: dict[str, BankStats], row: Any) -> None:
    s = stats[row["bank_id"]]
    n = int(row["documents"])
    s.document_count += n
    s.passage_count += int(row["passages"])
    s.content_tokens += int(row["content_tokens"])
    s.by_media_type[row["media_type"]] = s.by_media_type.get(row["media_type"], 0) + n
    _maybe_advance_last_at(s, row["last_at"])
    status = row["status"]
    if status == "ready":
        s.ready_count += n
    elif status == "failed":
        s.failed_count += n
    else:
        s.pending_count += n


def _build_list_docs_where(bank_id: str, opts: dict[str, Any]) -> tuple[str, list[Any]]:
    params: list[Any] = [_lit(bank_id)]
    where = "bank_id = $1"
    if opts.get("query"):
        params.append(f"%{opts['query']}%")
        where += f" AND (UPPER(document_id) LIKE UPPER(${len(params)}) OR UPPER(filename) LIKE UPPER(${len(params)}))"
    if opts.get("status"):
        params.append(opts["status"])
        where += f" AND status = ${len(params)}"
    if opts.get("media_type"):
        params.append(opts["media_type"])
        where += f" AND media_type = ${len(params)}"
    if opts.get("tags"):
        or_parts = []
        for tag in opts["tags"]:
            params.append(_lit(tag))
            or_parts.append(f"JSON_EXISTS(tags, '$[*]?(@ == $t)' PASSING ${len(params)} AS \"t\")")
        where += " AND (" + " OR ".join(or_parts) + ")"
    return where, params


class OracleKnowledgeStore(KnowledgeStore):
    """Oracle AI Database 26ai implementation of :class:`KnowledgeStore`."""

    def __init__(self, backend_provider: Any, config: Any | None = None) -> None:
        self._backend_provider = backend_provider
        fallback_config: Any | None = None
        if config is None:
            from ..config import get_config

            effective_config: Any = get_config()
        elif isinstance(config, Mapping):
            from ..config import get_config

            effective_config = dict(config)
            fallback_config = get_config()
        else:
            effective_config = config
        self._config: Any = effective_config
        self._ready: dict[str, int] = {}
        options = resolve_vector_search_options(self._config, fallback=fallback_config)
        self._vector_mode = options.mode
        self._vector_target_accuracy = options.target_accuracy

    @classmethod
    def from_backend_provider(cls, backend_provider: Any, config: dict[str, str] | None = None) -> OracleKnowledgeStore:
        return cls(backend_provider, config=config)

    async def _pool(self) -> Any:
        return await self._backend_provider()

    async def ensure_ready(self, dimension: int) -> None:
        schema = get_current_schema() or "default"
        if self._ready.get(schema) == dimension:
            return
        async with acquire_with_retry(await self._pool()) as conn:
            rows = await conn.fetch(
                "SELECT DISTINCT dim FROM ("
                f"SELECT VECTOR_DIMENSION_COUNT(embedding) AS dim FROM {fq_table('kb_passages')} "
                f"UNION SELECT VECTOR_DIMENSION_COUNT(embedding) AS dim FROM {fq_table('kb_passage_vectors')}"
                ") dims WHERE dim IS NOT NULL FETCH FIRST 2 ROWS ONLY"
            )
            dims = {int(r["dim"]) for r in rows if r["dim"] is not None}
            if dims and dims != {dimension}:
                raise RuntimeError(
                    f"Knowledge passages already store vectors of dimension {sorted(dims)}, "
                    f"which does not match configured dimension {dimension}."
                )
        self._ready[schema] = dimension

    async def get_documents(self, bank_id: str, document_ids: list[str]) -> dict[str, KnowledgeDocument]:
        if not document_ids:
            return {}
        out: dict[str, KnowledgeDocument] = {}
        table = fq_table("kb_documents")
        async with acquire_with_retry(await self._pool()) as conn:
            for chunk in _in_chunks(document_ids):
                params: list[Any] = [_lit(bank_id)]
                in_sql = _oracle_in_clause("document_id", chunk, params, literal_str=True)
                rows = await conn.fetch(f"SELECT {_DOC_COLUMNS} FROM {table} WHERE bank_id = $1 AND {in_sql}", *params)
                for r in rows:
                    doc = _oracle_document(r)
                    out[doc.document_id] = doc
        return out

    async def _put_documents_attempt(
        self, bank_id: str, ordered: list[KnowledgeDocument], documents: list[KnowledgeDocument]
    ) -> dict[str, str | None]:
        table = fq_table("kb_documents")
        merge_sql = _MERGE_DOCUMENTS_SQL_TEMPLATE.format(table=table)
        doc_ids = [d.document_id for d in ordered]
        batch = _merge_batch_rows(bank_id, ordered)
        async with acquire_with_retry(await self._pool()) as conn, conn.transaction():
            found = await self._held(conn, bank_id, doc_ids)
            for chunk in _chunks(batch):
                await conn.executemany(merge_sql, chunk)
        return {d.document_id: found.get(d.document_id) for d in documents}

    async def put_documents(self, bank_id: str, documents: list[KnowledgeDocument]) -> dict[str, str | None]:
        if not documents:
            return {}
        ordered = sorted(documents, key=lambda d: d.document_id)
        try:
            return await self._put_documents_attempt(bank_id, ordered, documents)
        except Exception as exc:
            if "ORA-00001" not in str(exc):
                raise
            return await self._put_documents_attempt(bank_id, ordered, documents)

    async def list_documents(self, bank_id: str, **kwargs: Any) -> DocumentPage:
        limit, offset = kwargs["limit"], kwargs["offset"]
        where, params = _build_list_docs_where(bank_id, kwargs)
        table = fq_table("kb_documents")
        async with acquire_with_retry(await self._pool()) as conn:
            total = await conn.fetchval(f"SELECT COUNT(*) FROM {table} WHERE {where}", *params)
            rows = await conn.fetch(
                f"SELECT {_DOC_COLUMNS} FROM {table} WHERE {where} "
                f"ORDER BY updated_at DESC, document_id OFFSET ${len(params) + 1} ROWS FETCH NEXT ${len(params) + 2} ROWS ONLY",
                *params,
                offset,
                limit,
            )
        return DocumentPage(documents=[_oracle_document(r) for r in rows], total=int(total or 0))

    @staticmethod
    async def _delete_doc_chunks(conn: Any, table: str, bank_id: str, doc_ids: list[str]) -> None:
        for chunk in _in_chunks(doc_ids):
            params: list[Any] = [_lit(bank_id)]
            in_sql = _oracle_in_clause("document_id", chunk, params, literal_str=True)
            await conn.execute(f"DELETE FROM {table} WHERE bank_id = $1 AND {in_sql}", *params)

    @staticmethod
    async def _apply_status_batch(conn: Any, bank_id: str, to_update: list[StatusUpdate]) -> None:
        table = fq_table("kb_documents")
        batch = _status_update_rows(bank_id, to_update)
        for chunk in _chunks(batch):
            await conn.executemany(
                f"UPDATE {table} SET status = $1, error = $2, updated_at = SYSTIMESTAMP, "
                "storage_key = CASE WHEN $3 = 1 THEN NULL ELSE storage_key END "
                "WHERE bank_id = $4 AND document_id = $5",
                chunk,
            )
        failed_ids = [u.document_id for u in to_update if u.status == "failed"]
        if failed_ids:
            await OracleKnowledgeStore._delete_doc_chunks(conn, fq_table("kb_staged_passages"), bank_id, failed_ids)

    async def set_statuses(self, bank_id: str, updates: list[StatusUpdate]) -> list[str]:
        if not updates:
            return []
        ordered = sorted(updates, key=lambda u: u.document_id)
        async with acquire_with_retry(await self._pool()) as conn, conn.transaction():
            held = await self._held(conn, bank_id, [u.document_id for u in ordered])
            to_update, _ = _partition_held_items(ordered, held)
            if to_update:
                await self._apply_status_batch(conn, bank_id, to_update)
        return [u.document_id for u in to_update]

    async def _held(self, conn: Any, bank_id: str, document_ids: list[str]) -> dict[str, str | None]:
        if not document_ids:
            return {}
        table = fq_table("kb_documents")
        out: dict[str, str | None] = {}
        for chunk in _in_chunks(sorted(set(document_ids))):
            params: list[Any] = [_lit(bank_id)]
            in_sql = _oracle_in_clause("document_id", chunk, params, literal_str=True)
            rows = await conn.fetch(
                f"SELECT document_id, storage_key FROM {table} WHERE bank_id = $1 AND {in_sql} ORDER BY document_id FOR UPDATE",
                *params,
            )
            for r in rows:
                out[r["document_id"]] = r["storage_key"]
        return out

    @staticmethod
    async def _insert_passages(
        conn: Any, bank_id: str, items: Sequence[PassageStage | PassageReplacement], tables: tuple[str, str]
    ) -> None:
        table, vectors_table = tables
        rows = _passage_insert_rows(bank_id, items)
        columns = "bank_id, document_id, idx, modality, text, page, start_ms, end_ms, media_key, view_of, embedding"
        values = "$1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11"
        for chunk in _chunks(rows):
            await conn.executemany(f"INSERT INTO {table} ({columns}) VALUES ({values})", chunk)
        extras = _extra_vector_rows(bank_id, items)
        for chunk in _chunks(extras):
            await conn.executemany(
                f"INSERT INTO {vectors_table} (bank_id, document_id, idx, role, n, embedding) VALUES ($1, $2, $3, $4, $5, $6)",
                chunk,
            )

    async def stage_passages(self, bank_id: str, items: list[PassageStage]) -> list[str]:
        if not items:
            return []
        staged = fq_table("kb_staged_passages")
        async with acquire_with_retry(await self._pool()) as conn, conn.transaction():
            held = await self._held(conn, bank_id, [i.document_id for i in items])
            kept, skipped = _partition_held_items(items, held)
            reset_ids = [i.document_id for i in kept if i.staged == 0]
            if reset_ids:
                await self._delete_doc_chunks(conn, staged, bank_id, reset_ids)
            await self._insert_passages(conn, bank_id, kept, (staged, fq_table("kb_staged_passage_vectors")))
        return skipped

    @staticmethod
    async def _move_staged_passages(
        conn: Any, bank_id: str, with_staged: list[PassageReplacement]
    ) -> tuple[dict[str, int], set[str]]:
        moved_count: dict[str, int] = {}
        moved_keys: set[str] = set()
        if not with_staged:
            return moved_count, moved_keys
        staged_table = fq_table("kb_staged_passages")
        lit_bank_id = _lit(bank_id)
        max_staged = max(i.staged for i in with_staged)
        staged_payload = json.dumps([{"document_id": i.document_id, "staged": i.staged} for i in with_staged])
        staged_join = (
            "JOIN JSON_TABLE($2, '$[*]' COLUMNS (document_id VARCHAR2(512) PATH '$.document_id', "
            "staged NUMBER(10) PATH '$.staged')) u ON {alias}.document_id = u.document_id AND {alias}.idx < u.staged"
        )
        default_doc = with_staged[0].document_id
        for lo in range(0, max_staged, _MOVE_WINDOW):
            hi = min(max_staged, lo + _MOVE_WINDOW)
            staged_rows = await conn.fetch(
                f"SELECT s.document_id, s.media_key FROM {staged_table} s {staged_join.format(alias='s')} WHERE s.bank_id = $1 AND s.idx >= $3 AND s.idx < $4",
                lit_bank_id,
                staged_payload,
                lo,
                hi,
            )
            for r in staged_rows:
                doc_id = r.get("document_id") or default_doc
                moved_count[doc_id] = moved_count.get(doc_id, 0) + 1
                if r["media_key"]:
                    moved_keys.add(r["media_key"])
            await conn.execute(
                f"INSERT INTO {fq_table('kb_passages')} (bank_id, document_id, idx, modality, text, page, start_ms, end_ms, media_key, view_of, embedding) "
                f"SELECT s.bank_id, s.document_id, s.idx, s.modality, s.text, s.page, s.start_ms, s.end_ms, s.media_key, s.view_of, s.embedding "
                f"FROM {staged_table} s {staged_join.format(alias='s')} WHERE s.bank_id = $1 AND s.idx >= $3 AND s.idx < $4",
                lit_bank_id,
                staged_payload,
                lo,
                hi,
            )
            await conn.execute(
                f"INSERT INTO {fq_table('kb_passage_vectors')} (bank_id, document_id, idx, role, n, embedding) "
                f"SELECT v.bank_id, v.document_id, v.idx, v.role, v.n, v.embedding "
                f"FROM {fq_table('kb_staged_passage_vectors')} v {staged_join.format(alias='v')} WHERE v.bank_id = $1 AND v.idx >= $3 AND v.idx < $4",
                lit_bank_id,
                staged_payload,
                lo,
                hi,
            )
        return moved_count, moved_keys

    @staticmethod
    async def _collect_and_clear_old_passages(conn: Any, bank_id: str, doc_ids: list[str]) -> list[str]:
        table = fq_table("kb_passages")
        old_keys: list[str] = []
        for chunk in _in_chunks(doc_ids):
            params: list[Any] = [_lit(bank_id)]
            in_sql = _oracle_in_clause("document_id", chunk, params, literal_str=True)
            old_rows = await conn.fetch(
                f"SELECT media_key FROM {table} WHERE bank_id = $1 AND {in_sql} AND media_key IS NOT NULL", *params
            )
            old_keys.extend(r["media_key"] for r in old_rows)
            await conn.execute(f"DELETE FROM {table} WHERE bank_id = $1 AND {in_sql}", *params)
        return old_keys

    @staticmethod
    async def _mark_docs_ready(
        conn: Any, bank_id: str, kept: list[PassageReplacement], moved_count: dict[str, int]
    ) -> None:
        docs_table = fq_table("kb_documents")
        for chunk in _chunks(_ready_doc_rows(bank_id, kept, moved_count)):
            await conn.executemany(
                f"UPDATE {docs_table} SET status = 'ready', error = NULL, passage_count = $1, "
                "updated_at = SYSTIMESTAMP WHERE bank_id = $2 AND document_id = $3",
                chunk,
            )

    async def replace_passages(self, bank_id: str, items: list[PassageReplacement]) -> PassagesReplaced:
        if not items:
            return PassagesReplaced()
        table, staged_table = fq_table("kb_passages"), fq_table("kb_staged_passages")
        async with acquire_with_retry(await self._pool()) as conn, conn.transaction():
            held = await self._held(conn, bank_id, [i.document_id for i in items])
            kept, skipped = _partition_held_items(items, held)
            if not kept:
                return PassagesReplaced(skipped_document_ids=skipped)
            kept_ids = [i.document_id for i in kept]
            old_keys = await self._collect_and_clear_old_passages(conn, bank_id, kept_ids)
            moved_count, moved_keys = await self._move_staged_passages(conn, bank_id, [i for i in kept if i.staged])
            await self._delete_doc_chunks(conn, staged_table, bank_id, kept_ids)
            await self._insert_passages(conn, bank_id, kept, (table, fq_table("kb_passage_vectors")))
            await self._mark_docs_ready(conn, bank_id, kept, moved_count)
        stale = _compute_stale_media_keys(kept, moved_keys, old_keys)
        return PassagesReplaced(stale_media_keys=stale, skipped_document_ids=skipped)

    async def list_passages(self, bank_id: str, document_ids: list[str]) -> dict[str, list[KnowledgePassage]]:
        out: dict[str, list[KnowledgePassage]] = {d: [] for d in document_ids}
        if not document_ids:
            return out
        table = fq_table("kb_passages")
        async with acquire_with_retry(await self._pool()) as conn:
            for chunk in _in_chunks(document_ids):
                params: list[Any] = [_lit(bank_id)]
                in_sql = _oracle_in_clause("document_id", chunk, params, literal_str=True)
                rows = await conn.fetch(
                    f"SELECT document_id, {_PASSAGE_COLUMNS} FROM {table} WHERE bank_id = $1 AND {in_sql} ORDER BY document_id, idx",
                    *params,
                )
                for r in rows:
                    out[r["document_id"]].append(_passage(r))
        return out

    async def _fetch_ranges(self, conn: Any, bank_id: str, ranges: list[tuple[str, int, int]]) -> list[dict[str, Any]]:
        if not ranges:
            return []
        table = fq_table("kb_passages")
        out: list[dict[str, Any]] = []
        for batch in _in_chunks(ranges, 200):
            conds, params = _build_ranges_where_batch(bank_id, batch)
            rows = await conn.fetch(
                f"SELECT document_id, {_PASSAGE_COLUMNS} FROM {table} WHERE bank_id = $1 AND ("
                + " OR ".join(conds)
                + ") ORDER BY document_id, idx",
                *params,
            )
            out.extend(_collect_matched_ranges(rows, batch))
        return out

    async def passage_ranges(
        self, bank_id: str, ranges: list[tuple[str, int, int]]
    ) -> dict[tuple[str, int, int], list[KnowledgePassage]]:
        ranges = list(dict.fromkeys(ranges))
        out: dict[tuple[str, int, int], list[KnowledgePassage]] = {r: [] for r in ranges}
        if not ranges:
            return out
        async with acquire_with_retry(await self._pool()) as conn:
            for r in await self._fetch_ranges(conn, bank_id, ranges):
                out[(r["range_document_id"], r["first"], r["last"])].append(_passage(r))
        return out

    async def media_keys(self, bank_id: str, document_ids: list[str]) -> list[str]:
        if not document_ids:
            return []
        table, out = fq_table("kb_passages"), []
        async with acquire_with_retry(await self._pool()) as conn:
            for chunk in _in_chunks(document_ids):
                params: list[Any] = [_lit(bank_id)]
                in_sql = _oracle_in_clause("document_id", chunk, params, literal_str=True)
                rows = await conn.fetch(
                    f"SELECT media_key FROM {table} WHERE bank_id = $1 AND {in_sql} AND media_key IS NOT NULL", *params
                )
                out.extend(r["media_key"] for r in rows)
        return out

    async def derived_documents(self, bank_id: str, document_ids: list[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {d: [] for d in document_ids}
        if not document_ids:
            return out
        table = fq_table("kb_documents")
        async with acquire_with_retry(await self._pool()) as conn:
            for chunk in _in_chunks(document_ids):
                params: list[Any] = [_lit(bank_id)]
                in_sql = _oracle_in_clause("source_document_id", chunk, params, literal_str=True)
                rows = await conn.fetch(
                    f"SELECT source_document_id, document_id FROM {table} WHERE bank_id = $1 AND {in_sql} ORDER BY document_id",
                    *params,
                )
                for r in rows:
                    out[r["source_document_id"]].append(r["document_id"])
        return out

    async def delete_documents(self, bank_id: str, document_ids: list[str]) -> list[KnowledgeDocument]:
        if not document_ids:
            return []
        table, deleted = fq_table("kb_documents"), []
        async with acquire_with_retry(await self._pool()) as conn, conn.transaction():
            for chunk in _in_chunks(sorted(set(document_ids))):
                params: list[Any] = [_lit(bank_id)]
                in_sql = _oracle_in_clause("document_id", chunk, params, literal_str=True)
                rows = await conn.fetch(
                    f"SELECT {_DOC_COLUMNS} FROM {table} WHERE bank_id = $1 AND {in_sql} ORDER BY document_id FOR UPDATE",
                    *params,
                )
                if rows:
                    deleted.extend(_oracle_document(r) for r in rows)
                    await conn.execute(f"DELETE FROM {table} WHERE bank_id = $1 AND {in_sql}", *params)
        return deleted

    async def delete_some_documents(self, bank_id: str, limit: int) -> int:
        if limit <= 0:
            return 0
        table = fq_table("kb_documents")
        async with acquire_with_retry(await self._pool()) as conn, conn.transaction():
            rows = await conn.fetch(
                f"SELECT document_id FROM {table} WHERE bank_id = $1 AND ROWNUM <= $2 FOR UPDATE SKIP LOCKED",
                _lit(bank_id),
                limit,
            )
            picked = [r["document_id"] for r in rows]
            if not picked:
                return 0
            for chunk in _in_chunks(picked):
                params: list[Any] = [_lit(bank_id)]
                in_sql = _oracle_in_clause("document_id", chunk, params, literal_str=True)
                await conn.execute(f"DELETE FROM {table} WHERE bank_id = $1 AND {in_sql}", *params)
            return len(picked)

    async def search(self, bank_id: str, vector: list[float], **kwargs: Any) -> StoreSearchResult:
        req = _KbSearchRequest(
            bank_id=bank_id,
            vector=vector,
            top_k=kwargs["top_k"],
            filters=kwargs["filters"],
            text_weight=kwargs.get("text_weight", 0.6),
            query_text=kwargs.get("query_text"),
            keyword_weight=kwargs.get("keyword_weight", 0.2),
            around=kwargs.get("around", 0),
            trace=kwargs.get("trace"),
            vector_mode=self._vector_mode,
            vector_target_accuracy=self._vector_target_accuracy,
        )
        return await execute_kb_search(await self._pool(), req, self._fetch_ranges)

    async def list_tags(self, bank_id: str, *, pattern: str | None, limit: int, offset: int) -> TagPage:
        like = pattern.replace("*", "%") if pattern else None
        table = fq_table("kb_documents")
        base_sql = (
            f"SELECT jt.tag AS tag FROM {table} d, "
            "JSON_TABLE(d.tags, '$[*]' COLUMNS (tag VARCHAR2(4000) PATH '$')) jt WHERE d.bank_id = $1"
        )
        params: list[Any] = [_lit(bank_id)]
        match = ""
        if like is not None:
            params.append(like)
            match = f" WHERE UPPER(t.tag) LIKE UPPER(${len(params)})"
        async with acquire_with_retry(await self._pool()) as conn:
            total = await conn.fetchval(f"SELECT COUNT(DISTINCT t.tag) FROM ({base_sql}) t{match}", *params)
            rows = await conn.fetch(
                f"SELECT t.tag, COUNT(*) AS documents FROM ({base_sql}) t{match} "
                f"GROUP BY t.tag ORDER BY documents DESC, t.tag ASC "
                f"OFFSET ${len(params) + 1} ROWS FETCH NEXT ${len(params) + 2} ROWS ONLY",
                *params,
                offset,
                limit,
            )
        return TagPage(
            tags=[TagCount(tag=r["tag"], documents=int(r["documents"])) for r in rows], total=int(total or 0)
        )

    async def bank_stats(self, bank_ids: list[str]) -> dict[str, BankStats]:
        if not bank_ids:
            return {}
        stats = {b: BankStats() for b in bank_ids}
        table = fq_table("kb_documents")
        async with acquire_with_retry(await self._pool()) as conn:
            for chunk in _in_chunks(bank_ids):
                params: list[Any] = []
                in_sql = _oracle_in_clause("bank_id", chunk, params, literal_str=True)
                rows = await conn.fetch(
                    "SELECT bank_id, media_type, status, COUNT(*) AS documents, "
                    "COALESCE(SUM(passage_count), 0) AS passages, "
                    "COALESCE(SUM(CASE WHEN passage_count > 0 THEN content_tokens ELSE 0 END), 0) AS content_tokens, "
                    f"MAX(updated_at) AS last_at FROM {table} WHERE {in_sql} GROUP BY bank_id, media_type, status",
                    *params,
                )
                for r in rows:
                    _accumulate_stat_row(stats, r)
        return stats

    async def timeseries(self, bank_id: str, **kwargs: Any) -> list[TimeBucket]:
        since, trunc = kwargs["since"], kwargs["trunc"]
        media_type = kwargs.get("media_type")
        if trunc not in ("hour", "day"):
            raise ValueError("trunc must be 'hour' or 'day'")
        ora_fmt = "HH24" if trunc == "hour" else "DD"
        params: list[Any] = [_lit(bank_id), since]
        media_sql = ""
        if media_type is not None:
            params.append(media_type)
            media_sql = f" AND media_type = ${len(params)}"
        async with acquire_with_retry(await self._pool()) as conn:
            rows = await conn.fetch(
                f"SELECT TRUNC(SYS_EXTRACT_UTC(created_at), '{ora_fmt}') AS t, COUNT(*) AS documents, "
                f"COALESCE(SUM(passage_count), 0) AS passages "
                f"FROM {fq_table('kb_documents')} WHERE bank_id = $1 AND created_at >= $2{media_sql} "
                f"GROUP BY TRUNC(SYS_EXTRACT_UTC(created_at), '{ora_fmt}') ORDER BY t",
                *params,
            )
        buckets: list[TimeBucket] = []
        for r in rows:
            ts = r["t"]
            if isinstance(ts, datetime) and ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            buckets.append(TimeBucket(time=ts, documents=int(r["documents"]), passages=int(r["passages"])))
        return buckets
