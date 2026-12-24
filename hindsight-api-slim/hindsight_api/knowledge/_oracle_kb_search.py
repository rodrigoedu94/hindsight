"""Wave-2 parallel and SDATA-accelerated search execution for :class:`OracleKnowledgeStore`."""

from __future__ import annotations

import array
import asyncio
import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from ..engine.db_utils import acquire_with_retry
from ..engine.schema import fq_table
from ..engine.sql.oracle import ORACLE_KB_SDATA_MARKER, append_sdata_bank_filter
from ._oracle_kb_common import (
    _MAX_KEYWORD_TERMS,
    _WORD_RE,
    _await_all_or_cancel,
    _cancel_and_await,
    _escape_oracle_text_term,
    _lit,
    _oracle_document,
    _oracle_in_clause,
    _oracle_tag_group_expr,
    _oracle_tags_predicate,
    _vec,
)
from ._oracle_vector_config import (
    ExtraVectorsQuerySpec,
    OracleVectorSearchOptions,
    build_extra_vectors_search_sql,
    format_vector_fetch_clause,
)
from .store import (
    _DOC_COLUMNS,
    _PASSAGE_COLUMNS,
    CANDIDATE_POOL_CAP,
    CANDIDATE_ROLES_SQL,
    KEYWORD_IDF_SHARE,
    RESCORE_ONLY_ROLES,
    RESCORE_POOL,
    ArmHit,
    ArmName,
    KnowledgeBankNotFound,
    KnowledgePassage,
    ScoreExplain,
    SearchFilters,
    SearchHit,
    StoreSearchResult,
    StoreSearchTrace,
    _merged_ranges,
    _passage,
    fuse_keyword,
    page_score,
    with_document_prior,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _KbSearchRequest:
    bank_id: str
    vector: list[float]
    top_k: int
    filters: SearchFilters
    text_weight: float = 0.6
    query_text: str | None = None
    keyword_weight: float = 0.2
    around: int = 0
    trace: StoreSearchTrace | None = None
    vector_mode: str = "approx"
    vector_target_accuracy: int = 95


@dataclass(frozen=True, slots=True)
class _KbSearchContext:
    bank_id: str
    qvec: array.array
    pool_size: int
    top_k: int
    text_weight: float
    query_text: str | None
    keyword_weight: float
    around: int
    docs_table: str
    passages_table: str
    vectors_table: str
    banks_table: str
    filter_params: tuple[Any, ...]
    where: str
    p_where: str
    join_docs: str
    raw_terms: tuple[str, ...]
    keywords_enabled: bool
    vector_mode: str
    vector_target_accuracy: int


def _compile_tag_filters_where(filters: SearchFilters, filter_params: list[Any]) -> str:
    where = ""
    if filters.tags or filters.tags_match == "exact":
        where += " " + _oracle_tags_predicate(filters.tags or [], filter_params, "d.", filters.tags_match)
    if filters.tag_groups:
        for grp in filters.tag_groups:
            where += " AND " + _oracle_tag_group_expr(grp, filter_params, "d.")
    return where


def _compile_filters_where(filters: SearchFilters, filter_params: list[Any]) -> str:
    where = ""
    if filters.document_ids:
        where += " AND " + _oracle_in_clause("x.document_id", filters.document_ids, filter_params, literal_str=True)
    if filters.media_types:
        where += " AND " + _oracle_in_clause("d.media_type", filters.media_types, filter_params)
    return where + _compile_tag_filters_where(filters, filter_params)


def _needs_doc_join(filters: SearchFilters) -> bool:
    if filters.media_types:
        return True
    if filters.tags:
        return True
    if filters.tag_groups:
        return True
    return filters.tags_match == "exact"


def _extract_raw_terms(query_text: str | None, keyword_weight: float) -> tuple[str, ...]:
    if not query_text or keyword_weight <= 0:
        return ()
    tokens = (w.lower() for w in _WORD_RE.findall(query_text))
    return tuple(list(dict.fromkeys(tokens))[:_MAX_KEYWORD_TERMS])


def _docs_join_clause(docs_table: str, filters: SearchFilters) -> str:
    if not _needs_doc_join(filters):
        return ""
    return f"JOIN {docs_table} d ON d.bank_id = x.bank_id AND d.document_id = x.document_id "


def _build_kb_search_context(req: _KbSearchRequest) -> _KbSearchContext:
    docs_table = fq_table("kb_documents")
    passages_table = fq_table("kb_passages")
    vectors_table = fq_table("kb_passage_vectors")
    banks_table = fq_table("banks")
    pool_size = max(100, min(req.top_k * 10, CANDIDATE_POOL_CAP), req.top_k)

    filter_params: list[Any] = [_lit(req.bank_id)]
    where = _compile_filters_where(req.filters, filter_params)
    join_docs = _docs_join_clause(docs_table, req.filters)
    p_where = re.sub(r"\$(\d+)", lambda m: f"${int(m.group(1)) + 1}", where)
    raw_terms = _extract_raw_terms(req.query_text, req.keyword_weight)
    return _KbSearchContext(
        bank_id=req.bank_id,
        qvec=_vec(req.vector),
        pool_size=pool_size,
        top_k=req.top_k,
        text_weight=req.text_weight,
        query_text=req.query_text,
        keyword_weight=req.keyword_weight,
        around=req.around,
        docs_table=docs_table,
        passages_table=passages_table,
        vectors_table=vectors_table,
        banks_table=banks_table,
        filter_params=tuple(filter_params),
        where=where,
        p_where=p_where,
        join_docs=join_docs,
        raw_terms=raw_terms,
        keywords_enabled=bool(raw_terms),
        vector_mode=req.vector_mode,
        vector_target_accuracy=req.vector_target_accuracy,
    )


def _all_vector_roles_filter() -> str:
    extra_filter = CANDIDATE_ROLES_SQL.replace("role", "v.role")
    rescore_roles = ", ".join(f"'{r}'" for r in RESCORE_ONLY_ROLES)
    return f"({extra_filter} OR v.role IN ({rescore_roles}))"


def _apply_kb_sdata_if_enabled(expr: str, bank_id: str, use_sdata: bool) -> str:
    return append_sdata_bank_filter(expr, bank_id) if use_sdata else expr


def _build_kb_arm1_sql(ctx: _KbSearchContext) -> str:
    vector_fetch_clause = format_vector_fetch_clause(ctx.vector_mode, ctx.vector_target_accuracy, ctx.pool_size)
    return (
        f"SELECT x.document_id, x.idx, 1 - VECTOR_DISTANCE(x.embedding, $1, COSINE) AS arm_score "
        f"FROM {ctx.passages_table} x "
        f"{ctx.join_docs}"
        f"WHERE x.bank_id = $2{ctx.p_where} "
        f"ORDER BY VECTOR_DISTANCE(x.embedding, $1, COSINE), x.document_id ASC, x.idx ASC "
        f"{vector_fetch_clause}"
    )


def _build_kb_arm2_sql(ctx: _KbSearchContext) -> str:
    extra_roles_sql = CANDIDATE_ROLES_SQL.replace("role", "x.role")
    return build_extra_vectors_search_sql(
        ExtraVectorsQuerySpec(
            vectors_table=ctx.vectors_table,
            join_docs=ctx.join_docs,
            p_where=ctx.p_where,
            extra_roles_sql=extra_roles_sql,
        ),
        OracleVectorSearchOptions(mode=ctx.vector_mode, target_accuracy=ctx.vector_target_accuracy),
        ctx.pool_size,
    )


def _build_stage2_sqls(ctx: _KbSearchContext) -> tuple[str, str]:
    # With empty-table statistics Oracle can multiply documents by every key before visiting passages.
    # Drive the joins from the candidate keys and probe each bank-scoped primary key.
    keys = (
        "JSON_TABLE($3, '$[*]' COLUMNS (document_id VARCHAR2(512) PATH '$.document_id', idx NUMBER(10) PATH '$.idx')) k"
    )
    doc_cols = ", ".join(f"d.{col.strip()}" for col in _DOC_COLUMNS.split(",") if col.strip() != "document_id")
    passage_cols = ", ".join(f"p.{col.strip()}" for col in _PASSAGE_COLUMNS.split(","))
    hyd_sql = (
        "SELECT /*+ ORDERED USE_NL(p d) INDEX(p (bank_id document_id idx)) INDEX(d (bank_id document_id)) */ "
        f"{passage_cols}, {doc_cols}, p.document_id, "
        f"1 - VECTOR_DISTANCE(p.embedding, $1, COSINE) AS score "
        f"FROM {keys} JOIN {ctx.passages_table} p ON k.document_id = p.document_id AND k.idx = p.idx "
        f"JOIN {ctx.docs_table} d ON d.bank_id = p.bank_id AND d.document_id = p.document_id "
        f"WHERE p.bank_id = $2"
    )
    extra_roles_sql = (
        "SELECT /*+ ORDERED USE_NL(v) INDEX(v (bank_id document_id idx role n)) */ v.document_id, v.idx, v.role, "
        f"1 - VECTOR_DISTANCE(v.embedding, $1, COSINE) AS sim "
        f"FROM {keys} JOIN {ctx.vectors_table} v ON k.document_id = v.document_id AND k.idx = v.idx "
        f"WHERE v.bank_id = $2 AND {_all_vector_roles_filter()}"
    )
    return hyd_sql, extra_roles_sql


async def _kb_has_sdata_index(conn: Any, pool: Any) -> bool:
    ops = getattr(pool, "ops", None)
    if ops is None or not callable(getattr(ops, "has_text_sdata_index", None)):
        return False
    return bool(await ops.has_text_sdata_index(conn, "IDX_KB_PASSAGES_TEXT", ORACLE_KB_SDATA_MARKER))


def _build_df_union_sql(passages_table: str, term_count: int) -> str:
    return " UNION ALL ".join(
        f"SELECT {i} AS term_idx, COUNT(*) AS df FROM {passages_table} "
        f"WHERE bank_id = $1 AND CONTAINS(text, ${i + 2}, {i + 1}) > 0"
        for i in range(term_count)
    )


def _parse_df_rows(df_rows: Sequence[Any], raw_terms: tuple[str, ...]) -> dict[str, float]:
    df_map: dict[str, float] = {}
    for row in df_rows:
        idx_val = int(row["term_idx"])
        df_val = row["df"]
        if 0 <= idx_val < len(raw_terms) and df_val:
            parsed_df = float(df_val)
            if parsed_df > 0:
                df_map[raw_terms[idx_val]] = parsed_df
    return df_map


async def _fetch_df_batched(conn: Any, ctx: _KbSearchContext, use_sdata: bool) -> dict[str, float] | None:
    escaped_terms = [
        _apply_kb_sdata_if_enabled(_escape_oracle_text_term(t), ctx.bank_id, use_sdata) for t in ctx.raw_terms
    ]
    union_sql = _build_df_union_sql(ctx.passages_table, len(escaped_terms))
    try:
        df_rows = await conn.fetch(union_sql, _lit(ctx.bank_id), *escaped_terms)
    except Exception:
        logger.debug("Batched Oracle Text df probe failed; falling back to per-term probes", exc_info=True)
        return None
    return _parse_df_rows(df_rows, ctx.raw_terms)


async def _fetch_df_per_term(conn: Any, ctx: _KbSearchContext) -> dict[str, float]:
    df_map: dict[str, float] = {}
    for term in ctx.raw_terms:
        escaped = _escape_oracle_text_term(term)
        try:
            df = await conn.fetchval(
                f"SELECT COUNT(*) FROM {ctx.passages_table} WHERE bank_id = $1 AND CONTAINS(text, $2) > 0",
                _lit(ctx.bank_id),
                escaped,
            )
            if df and float(df) > 0:
                df_map[term] = float(df)
        except Exception:
            logger.debug("Oracle Text term df probe skipped for %r", term, exc_info=True)
    return df_map


async def _fetch_kb_df_map(conn: Any, ctx: _KbSearchContext, use_sdata: bool) -> dict[str, float]:
    if len(ctx.raw_terms) > 1:
        batched = await _fetch_df_batched(conn, ctx, use_sdata)
        if batched is not None:
            return batched
    return await _fetch_df_per_term(conn, ctx)


def _compute_kb_terms_idf(df_map: dict[str, float], total_n: float) -> dict[str, float]:
    if not df_map:
        return {}
    raw_idf = {t: math.log(1.0 + max(total_n - df, 0.0) / (df + 0.5) + 0.5 / (df + 0.5)) for t, df in df_map.items()}
    max_idf = max(raw_idf.values())
    return {t: val for t, val in raw_idf.items() if val >= KEYWORD_IDF_SHARE * max_idf}


async def _fetch_kb_keyword_rows(
    conn: Any, ctx: _KbSearchContext, terms_idf: dict[str, float], use_sdata: bool
) -> list[Any]:
    if not terms_idf:
        return []
    plain_expr = " ACCUM ".join(_escape_oracle_text_term(t) for t in terms_idf)
    effective_expr = _apply_kb_sdata_if_enabled(plain_expr, ctx.bank_id, use_sdata)
    kw_pos = len(ctx.filter_params) + 1
    kw_sql = (
        f"SELECT /*+ FIRST_ROWS({ctx.pool_size}) DOMAIN_INDEX_SORT INDEX(x idx_kb_passages_text) */ "
        f"x.document_id, x.idx, SCORE(1) AS arm_score "
        f"FROM {ctx.passages_table} x "
        f"{ctx.join_docs}"
        f"WHERE x.bank_id = $1{ctx.where} AND CONTAINS(x.text, ${kw_pos}, 1) > 0 "
        f"ORDER BY SCORE(1) DESC, x.document_id ASC, x.idx ASC "
        f"FETCH FIRST {ctx.pool_size} ROWS ONLY"
    )
    try:
        return list(await conn.fetch(kw_sql, *ctx.filter_params, effective_expr))
    except Exception:
        if effective_expr != plain_expr:
            try:
                return list(await conn.fetch(kw_sql, *ctx.filter_params, plain_expr))
            except Exception:
                logger.debug("Oracle Text keyword arm failed for query %r", plain_expr, exc_info=True)
                return []
        logger.debug("Oracle Text keyword arm failed for query %r", plain_expr, exc_info=True)
        return []


async def _fetch_bank_exists(conn: Any, banks_table: str, bank_id: str) -> None:
    found = await conn.fetchval(f"SELECT 1 FROM {banks_table} WHERE bank_id = $1 AND kind = 'knowledge'", _lit(bank_id))
    if not found:
        raise KnowledgeBankNotFound(bank_id)


async def _check_kb_bank_and_total(pool: Any, ctx: _KbSearchContext) -> float:
    async with acquire_with_retry(pool) as c:
        if not ctx.keywords_enabled:
            await _fetch_bank_exists(c, ctx.banks_table, ctx.bank_id)
            return 0.0
        row = await c.fetchrow(
            f"SELECT (SELECT 1 FROM {ctx.banks_table} WHERE bank_id = $1 AND kind = 'knowledge') AS found_bank, "
            f"COALESCE((SELECT SUM(passage_count) FROM {ctx.docs_table} WHERE bank_id = $1), 0) AS total_n FROM DUAL",
            _lit(ctx.bank_id),
        )
        if not row or not row["found_bank"]:
            raise KnowledgeBankNotFound(ctx.bank_id)
        return float(row["total_n"] or 0.0)


async def _run_kb_stage1_kw_arm(
    pool: Any, ctx: _KbSearchContext, bank_task: asyncio.Task[float]
) -> tuple[list[Any], dict[str, float]]:
    async with acquire_with_retry(pool) as c:
        use_sdata = await _kb_has_sdata_index(c, pool)
        df_map = await _fetch_kb_df_map(c, ctx, use_sdata)
    if not df_map:
        return [], {}
    # Release the connection before awaiting bank_task so a 1-connection pool cannot deadlock.
    total_n = await bank_task
    terms_idf = _compute_kb_terms_idf(df_map, total_n)
    if not terms_idf:
        return [], {}
    async with acquire_with_retry(pool) as c:
        kw_rows = await _fetch_kb_keyword_rows(c, ctx, terms_idf, use_sdata)
    return kw_rows, terms_idf


def _split_kb_role_scores(
    vrows: Sequence[Any],
) -> tuple[dict[tuple[str, int], dict[str, list[float]]], dict[tuple[str, int], float]]:
    """Split all-role vector rows into candidate role scores and best rescore-only scores."""
    rescore_set = set(RESCORE_ONLY_ROLES)
    role_scores: dict[tuple[str, int], dict[str, list[float]]] = {}
    sentence_best: dict[tuple[str, int], float] = {}
    for vr in vrows:
        key = (vr["document_id"], int(vr["idx"]))
        role = vr["role"]
        sim = float(vr["sim"] or 0.0)
        if role in rescore_set:
            prev = sentence_best.get(key)
            if prev is None or sim > prev:
                sentence_best[key] = sim
        else:
            role_scores.setdefault(key, {}).setdefault(role, []).append(sim)
    return role_scores, sentence_best


async def _run_stage1_parallel(
    pool: Any, ctx: _KbSearchContext
) -> tuple[list[Any], list[Any], list[Any], dict[str, float]]:
    vec_params = [ctx.qvec, *ctx.filter_params]

    async def _run_vec_arm(sql: str) -> list[Any]:
        async with acquire_with_retry(pool) as c:
            return list(await c.fetch(sql, *vec_params))

    bank_task = asyncio.create_task(_check_kb_bank_and_total(pool, ctx))
    arm1_task = asyncio.create_task(_run_vec_arm(_build_kb_arm1_sql(ctx)))
    arm2_task = asyncio.create_task(_run_vec_arm(_build_kb_arm2_sql(ctx)))
    kw_task = asyncio.create_task(_run_kb_stage1_kw_arm(pool, ctx, bank_task)) if ctx.keywords_enabled else None
    tasks = [t for t in (bank_task, arm1_task, arm2_task, kw_task) if t is not None]
    try:
        await _await_all_or_cancel(tasks)
    except BaseException:
        await _cancel_and_await(tasks)
        raise
    kw_rows, terms_idf = kw_task.result() if kw_task is not None else ([], {})
    return arm1_task.result(), arm2_task.result(), kw_rows, terms_idf


async def _run_stage1_sequential(
    pool: Any, ctx: _KbSearchContext
) -> tuple[list[Any], list[Any], list[Any], dict[str, float]]:
    async with acquire_with_retry(pool) as conn:
        found_bank = await conn.fetchval(
            f"SELECT 1 FROM {ctx.banks_table} WHERE bank_id = $1 AND kind = 'knowledge'",
            _lit(ctx.bank_id),
        )
        if not found_bank:
            raise KnowledgeBankNotFound(ctx.bank_id)
        vec_params = [ctx.qvec, *ctx.filter_params]
        primary_rows = list(await conn.fetch(_build_kb_arm1_sql(ctx), *vec_params))
        extra_rows = list(await conn.fetch(_build_kb_arm2_sql(ctx), *vec_params))
        if not ctx.keywords_enabled:
            return primary_rows, extra_rows, [], {}
        total_n = float(
            await conn.fetchval(
                f"SELECT COALESCE(SUM(passage_count), 0) FROM {ctx.docs_table} WHERE bank_id = $1", _lit(ctx.bank_id)
            )
            or 0.0
        )
        use_sdata = await _kb_has_sdata_index(conn, pool)
        df_map = await _fetch_kb_df_map(conn, ctx, use_sdata)
        terms_idf = _compute_kb_terms_idf(df_map, total_n)
        keyword_rows = await _fetch_kb_keyword_rows(conn, ctx, terms_idf, use_sdata)
        return primary_rows, extra_rows, keyword_rows, terms_idf


async def _run_stage2_parallel(
    pool: Any, ctx: _KbSearchContext, candidate_payload: str, sqls: tuple[str, str]
) -> tuple[list[Any], list[Any]]:
    hyd_sql, extra_sql = sqls

    async def _fetch(sql: str) -> list[Any]:
        async with acquire_with_retry(pool) as c:
            return list(await c.fetch(sql, ctx.qvec, _lit(ctx.bank_id), candidate_payload))

    hyd_task = asyncio.create_task(_fetch(hyd_sql))
    extra_task = asyncio.create_task(_fetch(extra_sql))
    await _await_all_or_cancel([hyd_task, extra_task])
    return hyd_task.result(), extra_task.result()


async def _run_stage2_sequential(
    pool: Any, ctx: _KbSearchContext, candidate_payload: str, sqls: tuple[str, str]
) -> tuple[list[Any], list[Any]]:
    hyd_sql, extra_sql = sqls
    async with acquire_with_retry(pool) as conn:
        rows = list(await conn.fetch(hyd_sql, ctx.qvec, _lit(ctx.bank_id), candidate_payload))
        vrows = list(await conn.fetch(extra_sql, ctx.qvec, _lit(ctx.bank_id), candidate_payload)) if rows else []
    return rows, vrows


def _record_trace_arms(
    found_by: dict[tuple[str, int], list[tuple[str, float]]],
    terms_idf: dict[str, float],
    keyword_weight: float,
    trace: StoreSearchTrace | None,
) -> None:
    if trace is None:
        return
    trace.keyword_terms = terms_idf
    trace.candidates = len(found_by)
    trace.keyword_weight = keyword_weight
    for (doc_id, idx), arm_list in found_by.items():
        for arm_name, score in arm_list:
            trace.arms.setdefault(cast(ArmName, arm_name), []).append(ArmHit(doc_id, idx, score))
    for arm_hits in trace.arms.values():
        arm_hits.sort(key=lambda a: a.score, reverse=True)


def _maybe_rescore_sentence(
    row: Any, role_map: dict[str, list[float]], sentence_best: dict[tuple[str, int], float], text_weight: float
) -> float | None:
    if row["page"] is None:
        return None
    sentence = sentence_best.get((row["document_id"], int(row["idx"])))
    if sentence is None:
        return None
    role_map["sentence"] = [sentence]
    return page_score(float(row["score"] or 0.0), role_map, text_weight)


def _apply_rescore_roles(
    rows: list[Any], vrows: list[Any], ctx: _KbSearchContext
) -> tuple[list[dict[str, list[float]]], list[float]]:
    role_scores, sentence_best = _split_kb_role_scores(vrows)
    roles = [role_scores.get((r["document_id"], int(r["idx"])), {}) for r in rows]
    first = [page_score(float(r["score"] or 0.0), ro, ctx.text_weight) for r, ro in zip(rows, roles, strict=True)]
    top_indices = sorted(range(len(rows)), key=lambda i: first[i], reverse=True)[: max(ctx.top_k, RESCORE_POOL)]
    for i in top_indices:
        updated = _maybe_rescore_sentence(rows[i], roles[i], sentence_best, ctx.text_weight)
        if updated is not None:
            first[i] = updated
    return roles, first


def _passage_keyword_score(text: str | None, terms_idf: dict[str, float]) -> float:
    if not terms_idf or not text:
        return 0.0
    words = {w.lower() for w in _WORD_RE.findall(text)}
    return sum(idf for term, idf in terms_idf.items() if term in words)


@dataclass(frozen=True, slots=True)
class _ScoredRowInputs:
    roles: dict[str, list[float]]
    passage_score: float
    dense_score: float
    keyword_score: float
    final_score: float
    arms: list[tuple[str, float]]


def _build_scored_hit(row: Any, inputs: _ScoredRowInputs) -> SearchHit:
    return SearchHit(
        passage=_passage(row),
        document=_oracle_document(row),
        score=inputs.final_score,
        explain=ScoreExplain(
            found_by=sorted({arm for arm, _ in inputs.arms}),
            similarity=float(row["score"] or 0.0),
            roles={role: max(values) for role, values in inputs.roles.items() if values},
            passage_score=inputs.passage_score,
            with_document=inputs.dense_score,
            keyword=inputs.keyword_score,
        ),
    )


def _score_hits(
    ctx: _KbSearchContext,
    rows: list[Any],
    vrows: list[Any],
    terms_and_found: tuple[dict[str, float], dict[tuple[str, int], list[tuple[str, float]]]],
) -> list[SearchHit]:
    terms_idf, found_by = terms_and_found
    roles, first = _apply_rescore_roles(rows, vrows, ctx)
    dense = with_document_prior([r["document_id"] for r in rows], first)
    keyword_scores = [_passage_keyword_score(r["text"], terms_idf) for r in rows]
    has_text = [bool((r["text"] or "").strip()) for r in rows]
    scores = fuse_keyword(dense, keyword_scores, ctx.keyword_weight, has_text)
    hits = [
        _build_scored_hit(
            r,
            _ScoredRowInputs(
                roles=roles[i],
                passage_score=first[i],
                dense_score=dense[i],
                keyword_score=keyword_scores[i],
                final_score=scores[i],
                arms=found_by[(r["document_id"], int(r["idx"]))],
            ),
        )
        for i, r in enumerate(rows)
    ]
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits


def _collect_arm_hits(
    found_by: dict[tuple[str, int], list[tuple[str, float]]], arm_name: str, arm_rows: list[Any]
) -> None:
    for r in arm_rows:
        found_by.setdefault((r["document_id"], int(r["idx"])), []).append((arm_name, float(r["arm_score"] or 0.0)))


def _collect_found_by(
    arm1: list[Any], arm2: list[Any], kw_rows: list[Any]
) -> dict[tuple[str, int], list[tuple[str, float]]]:
    found_by: dict[tuple[str, int], list[tuple[str, float]]] = {}
    _collect_arm_hits(found_by, "vector", arm1)
    _collect_arm_hits(found_by, "extra_vectors", arm2)
    _collect_arm_hits(found_by, "keyword", kw_rows)
    return found_by


async def _fetch_nearby_passages(
    pool: Any, fetch_ranges_fn: Any, ctx: _KbSearchContext, hits: list[SearchHit]
) -> dict[tuple[str, int], KnowledgePassage]:
    if ctx.around <= 0:
        return {}
    spans = [
        (h.document.document_id, max(0, h.passage.index - ctx.around), h.passage.index + ctx.around)
        for h in hits
        if h.passage.modality == "text"
    ]
    if not spans:
        return {}
    nearby: dict[tuple[str, int], KnowledgePassage] = {}
    async with acquire_with_retry(pool) as conn:
        for r in await fetch_ranges_fn(conn, ctx.bank_id, _merged_ranges(spans)):
            nearby[(r["range_document_id"], r["idx"])] = _passage(r)
    return nearby


async def _run_stage1(pool: Any, ctx: _KbSearchContext) -> tuple[list[Any], list[Any], list[Any], dict[str, float]]:
    if getattr(pool, "supports_parallel_queries", False):
        return await _run_stage1_parallel(pool, ctx)
    return await _run_stage1_sequential(pool, ctx)


async def _run_stage2(
    pool: Any, ctx: _KbSearchContext, candidate_payload: str, sqls: tuple[str, str]
) -> tuple[list[Any], list[Any]]:
    if getattr(pool, "supports_parallel_queries", False):
        return await _run_stage2_parallel(pool, ctx, candidate_payload, sqls)
    return await _run_stage2_sequential(pool, ctx, candidate_payload, sqls)


async def execute_kb_search(
    pool: Any,
    req: _KbSearchRequest,
    fetch_ranges_fn: Any,
) -> StoreSearchResult:
    """Run the 2-stage Wave-2 KnowledgeStore search on Oracle and hydrate nearby passages."""
    ctx = _build_kb_search_context(req)
    arm1, arm2, kw_rows, terms_idf = await _run_stage1(pool, ctx)
    found_by = _collect_found_by(arm1, arm2, kw_rows)
    _record_trace_arms(found_by, terms_idf, ctx.keyword_weight, req.trace)
    if not found_by:
        return StoreSearchResult([])

    candidate_payload = json.dumps([{"document_id": doc_id, "idx": idx} for doc_id, idx in found_by])
    rows, vrows = await _run_stage2(pool, ctx, candidate_payload, _build_stage2_sqls(ctx))
    if not rows:
        return StoreSearchResult([])
    rows.sort(key=lambda r: (r["document_id"], int(r["idx"])))
    hits = _score_hits(ctx, rows, vrows, (terms_idf, found_by))
    if req.trace is not None:
        req.trace.scored = hits
    top_hits = hits[: ctx.top_k]
    nearby = await _fetch_nearby_passages(pool, fetch_ranges_fn, ctx, top_hits)
    return StoreSearchResult(top_hits, nearby)
