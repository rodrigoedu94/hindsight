"""Oracle-specific semantic + BM25 recall arm."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from ....config import get_config
from ...db.oracle import OracleLiteralStr
from ...db_utils import acquire_with_retry
from ...schema import fq_store_table as fq_table
from ...search.bm25_term_selection import build_bm25_query_text
from ...search.retrieval import tokenize_query
from ...search.tags import TagGroup, TagsMatch, build_tag_groups_where_clause, build_tags_where_clause_simple
from ...search.types import RetrievalResult
from ...sql import create_sql_dialect
from ...sql.oracle import ORACLE_MU_SDATA_MARKER, append_sdata_bank_filter
from ..base import GRAPH_SEED_LIMIT, SemanticBm25Result
from .slim_recall import SLIM_RECALL_COLS as _SLIM_RECALL_COLS

logger = logging.getLogger(__name__)

_ORACLE_TEXT_FALLBACK_CODES = ("DRG-10599", "ORA-30600", "ORA-29902")
_RECALL_COLS = (
    "id, text, context, event_date, occurred_start, occurred_end, mentioned_at, "
    "fact_type, document_id, chunk_id, tags, metadata, proof_count"
)


@dataclass(frozen=True, slots=True)
class OracleTemporalPoolSpec:
    """Parameters for building the single-pass Oracle temporal entry-point query."""

    table: str
    pool_cols: str
    fact_types: list[str]
    pool_size: int
    tags_clause: str = ""
    groups_clause: str = ""
    updated_range_clause: str = ""


def build_oracle_temporal_pool_sql(spec: OracleTemporalPoolSpec) -> str:
    """Rank all requested fact_types in one Oracle partition scan via ROW_NUMBER()."""
    ft_list = ", ".join(f"'{ft}'" for ft in spec.fact_types)
    return f"""
        SELECT {spec.pool_cols}, similarity FROM (
            SELECT {spec.pool_cols},
                   1 - VECTOR_DISTANCE(embedding, $1, COSINE) AS similarity,
                   ROW_NUMBER() OVER (
                       PARTITION BY fact_type
                       ORDER BY VECTOR_DISTANCE(embedding, $1, COSINE)
                   ) AS rn_
            FROM {spec.table}
            WHERE bank_id = $2
              AND fact_type IN ({ft_list})
              AND embedding IS NOT NULL
              AND (
                  (occurred_start IS NOT NULL AND occurred_end IS NOT NULL
                   AND occurred_start <= $4 AND occurred_end >= $3)
                  OR (mentioned_at IS NOT NULL AND mentioned_at BETWEEN $3 AND $4)
                  OR (occurred_start IS NOT NULL AND occurred_start BETWEEN $3 AND $4)
                  OR (occurred_end IS NOT NULL AND occurred_end BETWEEN $3 AND $4)
              )
              AND VECTOR_DISTANCE(embedding, $1, COSINE) <= (1 - $5)
              {spec.tags_clause}
              {spec.groups_clause}
              {spec.updated_range_clause}
        )
        WHERE rn_ <= {spec.pool_size}
        ORDER BY fact_type, rn_
    """


@dataclass(frozen=True, slots=True)
class _RecallFilterSpec:
    """Filter criteria shared across Oracle semantic, BM25, and fallback recall arms."""

    tags: list[str] | None = None
    tags_match: TagsMatch = "any"
    tag_groups: list[TagGroup] | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None


@dataclass(frozen=True, slots=True)
class _RecallFilterClauses:
    tags_clause: str
    groups_clause: str
    updated_range_clause: str
    filter_params: list[Any]


def _build_filter_clauses(spec: _RecallFilterSpec, tags_param_idx: int) -> _RecallFilterClauses:
    tags_clause = build_tags_where_clause_simple(spec.tags, tags_param_idx, match=spec.tags_match)
    tag_groups_param_start = tags_param_idx + (1 if spec.tags else 0)
    built = build_tag_groups_where_clause(spec.tag_groups, tag_groups_param_start)
    groups_clause = built.sql
    groups_params = built.params

    next_idx = tag_groups_param_start + len(groups_params)
    updated_range_clause = ""
    updated_range_params: list[Any] = []
    if spec.created_after is not None:
        updated_range_params.append(spec.created_after)
        updated_range_clause += f" AND updated_at > ${next_idx}"
        next_idx += 1
    if spec.created_before is not None:
        updated_range_params.append(spec.created_before)
        updated_range_clause += f" AND updated_at < ${next_idx}"
        next_idx += 1

    filter_params: list[Any] = []
    if spec.tags:
        filter_params.append(spec.tags)
    filter_params.extend(groups_params)
    filter_params.extend(updated_range_params)
    return _RecallFilterClauses(
        tags_clause=tags_clause,
        groups_clause=groups_clause,
        updated_range_clause=updated_range_clause,
        filter_params=filter_params,
    )


@dataclass(frozen=True, slots=True)
class _SemanticArmSpec:
    """Parameters for building Oracle semantic recall SQL arms."""

    config: Any
    table: str
    cols: str
    fact_types: list[str]
    fetch_limit: int
    min_similarity: float
    filters: _RecallFilterClauses


def _build_semantic_arms(dialect: Any, spec: _SemanticArmSpec) -> list[str]:
    # Exact mode: the dialect's own build_semantic_arms (upstream #6771) ranks every fact type
    # in one partition scan. APPROX keeps one arm per type: each needs its own FETCH APPROX
    # against the vector index, which a ROW_NUMBER window over all types cannot use.
    if getattr(spec.config, "oracle_vector_search", "exact") != "approx":
        return dialect.build_semantic_arms(
            table=spec.table,
            cols=spec.cols,
            fact_types=spec.fact_types,
            embedding_param="$1",
            bank_id_param="$2",
            fetch_limit=spec.fetch_limit,
            min_similarity=spec.min_similarity,
            tags_clause=spec.filters.tags_clause,
            groups_clause=spec.filters.groups_clause,
            extra_where=spec.filters.updated_range_clause,
        )
    return [
        dialect.build_semantic_arm(
            table=spec.table,
            cols=spec.cols,
            fact_type=ft,
            embedding_param="$1",
            bank_id_param="$2",
            fetch_limit=spec.fetch_limit,
            min_similarity=spec.min_similarity,
            tags_clause=spec.filters.tags_clause,
            groups_clause=spec.filters.groups_clause,
            extra_where=spec.filters.updated_range_clause,
        )
        for ft in spec.fact_types
    ]


async def retrieve_semantic_bm25_combined_sql(
    conn,
    query_emb_str: str,
    query_text: str,
    bank_id: str,
    fact_types: list[str],
    limit: int,
    tags: list[str] | None = None,
    tags_match: TagsMatch = "any",
    tag_groups: list[TagGroup] | None = None,
    created_after: datetime | None = None,
    created_before: datetime | None = None,
    min_semantic: float | None = None,
    min_keyword: float | None = None,
    graph_seed_min_similarity: float | None = None,
    enable_text_search: bool = True,
    slim: bool = False,
) -> dict[str, SemanticBm25Result]:
    """Oracle dense + Oracle Text BM25 retrieval with single-pass exact scan and DRG fallback."""
    config = get_config()
    tokens = tokenize_query(query_text) if enable_text_search else []

    sem_min = min_semantic if min_semantic is not None else config.semantic_min_similarity
    bm25_min = min_keyword if min_keyword is not None else config.bm25_min_score

    graph_seed_threshold = (
        graph_seed_min_similarity
        if graph_seed_min_similarity is not None and sem_min <= graph_seed_min_similarity
        else None
    )
    semantic_fetch = max(limit, GRAPH_SEED_LIMIT if graph_seed_threshold is not None else 0)

    cols = _SLIM_RECALL_COLS if slim else _RECALL_COLS
    table = fq_table("memory_units")
    dialect = create_sql_dialect(getattr(conn, "backend_type", "oracle"))

    bm25_text_param = ""
    if tokens:
        bm25_text_param = await build_bm25_query_text(
            conn,
            dialect,
            tokens=tokens,
            query_text=query_text,
            table="memory_units",
            language=config.text_search_extension_native_language,
            config=config,
        )
    _include_bm25 = bool(bm25_text_param)
    filter_spec = _RecallFilterSpec(
        tags=tags,
        tags_match=tags_match,
        tag_groups=tag_groups,
        created_after=created_after,
        created_before=created_before,
    )
    filters = _build_filter_clauses(filter_spec, 5 if _include_bm25 else 3)
    arms = _build_semantic_arms(
        dialect,
        _SemanticArmSpec(
            config=config,
            table=table,
            cols=cols,
            fact_types=fact_types,
            fetch_limit=semantic_fetch,
            min_similarity=sem_min,
            filters=filters,
        ),
    )

    if _include_bm25:
        arms.extend(
            _build_bm25_arms_for_dialect(
                dialect,
                _Bm25ArmSpec(
                    table=table,
                    cols=cols,
                    fact_types=fact_types,
                    bank_id_param="$2",
                    limit_param="$3",
                    text_param="$4",
                    filters=filters,
                    config=config,
                    bm25_min=bm25_min,
                ),
            )
        )

    query = "\nUNION ALL\n".join(arms)
    lit_bank_id = OracleLiteralStr(bank_id)
    params: list[Any] = [query_emb_str, lit_bank_id]
    if _include_bm25:
        params.append(limit)
        params.append(bm25_text_param)
    params.extend(filters.filter_params)

    try:
        rows = await conn.fetch(query, *params)
    except Exception as e:
        err_str = str(e)
        if _include_bm25 and any(code in err_str for code in _ORACLE_TEXT_FALLBACK_CODES):
            logger.warning("Oracle Text CONTAINS failed (%s), falling back to semantic-only search", err_str[:120])
            fb_filters = _build_filter_clauses(filter_spec, 3)
            fb_arms = _build_semantic_arms(
                dialect,
                _SemanticArmSpec(
                    config=config,
                    table=table,
                    cols=cols,
                    fact_types=fact_types,
                    fetch_limit=semantic_fetch,
                    min_similarity=sem_min,
                    filters=fb_filters,
                ),
            )
            rows = await conn.fetch(
                "\nUNION ALL\n".join(fb_arms), query_emb_str, lit_bank_id, *fb_filters.filter_params
            )
        else:
            raise

    spec = _ResultAssemblySpec(
        fact_types=fact_types,
        limit=limit,
        semantic_fetch=semantic_fetch,
        graph_seed_threshold=graph_seed_threshold,
    )
    return _assemble_semantic_bm25_results(rows, spec)


@dataclass(frozen=True, slots=True)
class _Bm25ArmSpec:
    table: str
    cols: str
    fact_types: list[str]
    bank_id_param: str
    limit_param: str
    text_param: str
    filters: _RecallFilterClauses
    config: Any
    bm25_min: float


def _build_bm25_arms_for_dialect(dialect: Any, spec: _Bm25ArmSpec) -> list[str]:
    bm25_arms_builder = getattr(dialect, "build_bm25_arms", None)
    if callable(bm25_arms_builder):
        return list(
            bm25_arms_builder(
                table=spec.table,
                cols=spec.cols,
                fact_types=spec.fact_types,
                bank_id_param=spec.bank_id_param,
                limit_param=spec.limit_param,
                text_param=spec.text_param,
                tags_clause=spec.filters.tags_clause,
                groups_clause=spec.filters.groups_clause,
                text_search_extension=spec.config.text_search_extension,
                bm25_language=spec.config.text_search_extension_native_language,
                bm25_min_score=spec.bm25_min,
                pg_search_function_schema=spec.config.text_search_extension_pg_search_function_schema,
                pg_search_tokenizer=spec.config.text_search_extension_pg_search_tokenizer,
                max_query_terms=spec.config.bm25_max_query_terms,
                extra_where=spec.filters.updated_range_clause,
            )
        )
    return [
        dialect.build_bm25_arm(
            table=spec.table,
            cols=spec.cols,
            fact_type=ft,
            bank_id_param=spec.bank_id_param,
            limit_param=spec.limit_param,
            text_param=spec.text_param,
            tags_clause=spec.filters.tags_clause,
            groups_clause=spec.filters.groups_clause,
            arm_index=i,
            text_search_extension=spec.config.text_search_extension,
            bm25_language=spec.config.text_search_extension_native_language,
            bm25_min_score=spec.bm25_min,
            pg_search_function_schema=spec.config.text_search_extension_pg_search_function_schema,
            pg_search_tokenizer=spec.config.text_search_extension_pg_search_tokenizer,
            max_query_terms=spec.config.bm25_max_query_terms,
            extra_where=spec.filters.updated_range_clause,
        )
        for i, ft in enumerate(spec.fact_types)
    ]


@dataclass(frozen=True, slots=True)
class _ResultAssemblySpec:
    fact_types: list[str]
    limit: int
    semantic_fetch: int
    graph_seed_threshold: float | None


def _select_graph_seeds(candidates: list[RetrievalResult], threshold: float | None) -> list[RetrievalResult] | None:
    if threshold is None:
        return None
    return [c for c in candidates if c.similarity is not None and c.similarity >= threshold][:GRAPH_SEED_LIMIT]


def _assemble_semantic_bm25_results(rows: list[Any], spec: _ResultAssemblySpec) -> dict[str, SemanticBm25Result]:
    result_dict = {ft: SemanticBm25Result(semantic=[], bm25=[], graph_seeds=None) for ft in spec.fact_types}
    semantic_candidates: dict[str, list[RetrievalResult]] = {ft: [] for ft in spec.fact_types}
    for r in rows:
        row = dict(r)
        source = row.pop("source")
        ft = row.get("fact_type")
        if ft not in result_dict:
            continue
        if source != "semantic":
            result_dict[ft].bm25.append(RetrievalResult.from_db_row(row))
            continue
        if len(semantic_candidates[ft]) < spec.semantic_fetch:
            semantic_candidates[ft].append(RetrievalResult.from_db_row(row))

    for ft, candidates in semantic_candidates.items():
        result_dict[ft].semantic.extend(candidates[: spec.limit])
        result_dict[ft].graph_seeds = _select_graph_seeds(candidates, spec.graph_seed_threshold)
    return result_dict


@dataclass(frozen=True, slots=True)
class OracleParallelRecallRequest:
    """Parameters for parallel Oracle semantic + BM25 + temporal recall."""

    bank_id: str
    fact_types: list[str]
    query_embedding: str
    query_text: str
    limit: int
    temporal_window: tuple[datetime, datetime] | None = None
    temporal_semantic_threshold: float = 0.1
    tags: list[str] | None = None
    tags_match: TagsMatch = "any"
    tag_groups: list[TagGroup] | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None
    min_semantic: float | None = None
    min_keyword: float | None = None
    graph_seed_min_similarity: float | None = None
    enable_text_search: bool = True
    slim: bool = False

    def filter_spec(self) -> _RecallFilterSpec:
        """Build the shared filter specification for this parallel recall request."""
        return _RecallFilterSpec(
            tags=self.tags,
            tags_match=self.tags_match,
            tag_groups=self.tag_groups,
            created_after=self.created_after,
            created_before=self.created_before,
        )


@dataclass(frozen=True, slots=True)
class OracleParallelRecallResult:
    """Combined outputs from concurrent Oracle semantic, BM25, and temporal arms."""

    semantic_bm25: dict[str, SemanticBm25Result]
    temporal_by_ft: dict[str, list[RetrievalResult]]


async def _fetch_semantic_arm_ora(
    pool: Any,
    req: OracleParallelRecallRequest,
    semantic_fetch: int,
    sem_min: float,
) -> list[Any]:
    config = get_config()
    dialect = create_sql_dialect("oracle")
    filters = _build_filter_clauses(req.filter_spec(), 3)
    arms = _build_semantic_arms(
        dialect,
        _SemanticArmSpec(
            config=config,
            table=fq_table("memory_units"),
            cols=_SLIM_RECALL_COLS if req.slim else _RECALL_COLS,
            fact_types=req.fact_types,
            fetch_limit=semantic_fetch,
            min_similarity=sem_min,
            filters=filters,
        ),
    )
    params: list[Any] = [req.query_embedding, OracleLiteralStr(req.bank_id), *filters.filter_params]
    async with acquire_with_retry(pool) as conn:
        return list(await conn.fetch("\nUNION ALL\n".join(arms), *params))


async def _maybe_apply_mu_sdata_filter(conn: Any, ops: Any, bm25_text: str, bank_id: str) -> str:
    """Append ``SDATA(bank_key = ...)`` when ``idx_mu_content_text`` exposes the section group."""
    if not bm25_text or ops is None:
        return bm25_text
    checker = getattr(ops, "has_text_sdata_index", None)
    if not callable(checker):
        return bm25_text
    if await checker(conn, "IDX_MU_CONTENT_TEXT", ORACLE_MU_SDATA_MARKER):
        return append_sdata_bank_filter(bm25_text, bank_id)
    return bm25_text


def _is_oracle_text_fallback_error(err: BaseException) -> bool:
    err_str = str(err)
    return any(code in err_str for code in _ORACLE_TEXT_FALLBACK_CODES)


async def _fetch_bm25_with_sdata_retry(
    conn: Any,
    query_sql: str,
    params: list[Any],
    plain_bm25_text: str,
) -> list[Any]:
    try:
        return list(await conn.fetch(query_sql, *params))
    except Exception as err:
        if not _is_oracle_text_fallback_error(err):
            raise
        if params[2] == plain_bm25_text:
            logger.warning("Oracle Text CONTAINS failed (%s), skipping BM25 arm", str(err)[:120])
            return []
        plain_params = [params[0], params[1], plain_bm25_text, *params[3:]]
        try:
            return list(await conn.fetch(query_sql, *plain_params))
        except Exception as retry_err:
            if _is_oracle_text_fallback_error(retry_err):
                logger.warning("Oracle Text CONTAINS failed (%s), skipping BM25 arm", str(retry_err)[:120])
                return []
            raise


async def _fetch_bm25_arm_ora(
    pool: Any,
    req: OracleParallelRecallRequest,
    tokens: list[str],
    bm25_min: float,
) -> list[Any]:
    config = get_config()
    dialect = create_sql_dialect("oracle")
    filters = _build_filter_clauses(req.filter_spec(), 4)
    ops = getattr(pool, "ops", None)
    async with acquire_with_retry(pool) as conn:
        bm25_text = await build_bm25_query_text(
            conn,
            dialect,
            tokens=tokens,
            query_text=req.query_text,
            table="memory_units",
            language=config.text_search_extension_native_language,
            config=config,
        )
        if not bm25_text:
            return []
        effective_bm25_text = await _maybe_apply_mu_sdata_filter(conn, ops, bm25_text, req.bank_id)
        arms = dialect.build_bm25_arms(
            table=fq_table("memory_units"),
            cols=_SLIM_RECALL_COLS if req.slim else _RECALL_COLS,
            fact_types=req.fact_types,
            bank_id_param="$1",
            limit_param="$2",
            text_param="$3",
            tags_clause=filters.tags_clause,
            groups_clause=filters.groups_clause,
            text_search_extension=config.text_search_extension,
            bm25_language=config.text_search_extension_native_language,
            bm25_min_score=bm25_min,
            max_query_terms=config.bm25_max_query_terms,
            extra_where=filters.updated_range_clause,
        )
        query_sql = "\nUNION ALL\n".join(arms)
        params: list[Any] = [OracleLiteralStr(req.bank_id), req.limit, effective_bm25_text, *filters.filter_params]
        return await _fetch_bm25_with_sdata_retry(conn, query_sql, params, bm25_text)


async def _fetch_temporal_arm_ora(
    pool: Any,
    req: OracleParallelRecallRequest,
) -> dict[str, list[RetrievalResult]]:
    if req.temporal_window is None:
        return {}
    from ..pg.recall import retrieve_temporal_combined_sql

    start_date, end_date = req.temporal_window
    async with acquire_with_retry(pool) as conn:
        return await retrieve_temporal_combined_sql(
            conn,
            req.query_embedding,
            req.bank_id,
            req.fact_types,
            start_date,
            end_date,
            req.limit,
            semantic_threshold=req.temporal_semantic_threshold,
            tags=req.tags,
            tags_match=req.tags_match,
            tag_groups=req.tag_groups,
            created_after=req.created_after,
            created_before=req.created_before,
        )


async def _cancel_and_await(tasks: Any) -> None:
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


@dataclass(frozen=True, slots=True)
class OracleFullRecallResult:
    """Combined outputs from overlapped Oracle semantic, BM25, temporal, and graph arms."""

    semantic_bm25: dict[str, SemanticBm25Result]
    temporal_by_ft: dict[str, list[RetrievalResult]]
    graph_by_ft: dict[str, list[Any]]


def _resolve_parallel_thresholds(
    req: OracleParallelRecallRequest,
) -> tuple[list[str], float, float, float | None, int]:
    config = get_config()
    tokens = tokenize_query(req.query_text) if req.enable_text_search else []
    sem_min = req.min_semantic if req.min_semantic is not None else config.semantic_min_similarity
    bm25_min = req.min_keyword if req.min_keyword is not None else config.bm25_min_score
    graph_seed_threshold = (
        req.graph_seed_min_similarity
        if req.graph_seed_min_similarity is not None and sem_min <= req.graph_seed_min_similarity
        else None
    )
    semantic_fetch = max(req.limit, GRAPH_SEED_LIMIT if graph_seed_threshold is not None else 0)
    return tokens, sem_min, bm25_min, graph_seed_threshold, semantic_fetch


def _dedupe_request_fact_types(req: OracleParallelRecallRequest) -> OracleParallelRecallRequest:
    unique = list(dict.fromkeys(req.fact_types))
    return req if len(unique) == len(req.fact_types) else replace(req, fact_types=unique)


async def retrieve_recall_arms_parallel_ora(
    pool: Any,
    req: OracleParallelRecallRequest,
) -> OracleParallelRecallResult:
    """Run Oracle semantic, BM25, and temporal recall arms concurrently on pooled connections."""
    norm_req = _dedupe_request_fact_types(req)
    tokens, sem_min, bm25_min, graph_seed_threshold, semantic_fetch = _resolve_parallel_thresholds(norm_req)

    sem_task = asyncio.create_task(_fetch_semantic_arm_ora(pool, norm_req, semantic_fetch, sem_min))
    bm25_task = asyncio.create_task(_fetch_bm25_arm_ora(pool, norm_req, tokens, bm25_min)) if tokens else None
    temp_task = asyncio.create_task(_fetch_temporal_arm_ora(pool, norm_req)) if norm_req.temporal_window else None

    active_tasks = [t for t in (sem_task, bm25_task, temp_task) if t is not None]
    await _await_all_or_cancel(active_tasks)

    sem_rows = sem_task.result()
    bm25_rows = bm25_task.result() if bm25_task is not None else []
    temporal_by_ft = temp_task.result() if temp_task is not None else {}

    combined_rows = [*sem_rows, *bm25_rows]
    spec = _ResultAssemblySpec(
        fact_types=norm_req.fact_types,
        limit=norm_req.limit,
        semantic_fetch=semantic_fetch,
        graph_seed_threshold=graph_seed_threshold,
    )
    semantic_bm25 = _assemble_semantic_bm25_results(combined_rows, spec)
    return OracleParallelRecallResult(semantic_bm25=semantic_bm25, temporal_by_ft=temporal_by_ft)


def _spawn_graph_tasks(
    sem_rows: list[Any],
    spec: _ResultAssemblySpec,
    run_graph: Callable[[str, list[RetrievalResult] | None], Coroutine[Any, Any, list[Any]]],
) -> dict[str, asyncio.Task[list[Any]]]:
    sem_only = _assemble_semantic_bm25_results(sem_rows, spec)
    return {ft: asyncio.create_task(run_graph(ft, sem_only[ft].graph_seeds)) for ft in spec.fact_types}


async def retrieve_recall_arms_with_graph_ora(
    pool: Any,
    req: OracleParallelRecallRequest,
    run_graph: Callable[[str, list[RetrievalResult] | None], Coroutine[Any, Any, list[Any]]],
) -> OracleFullRecallResult:
    """Run Oracle recall arms and launch graph expansion as soon as semantic seeds land.

    Monitors all active tasks concurrently via ``FIRST_COMPLETED`` so an early failure
    in BM25 or temporal cancels ``sem_task`` immediately without blocking, and
    deduplicates ``fact_types`` before scheduling so no duplicate graph task can be
    orphaned on cancellation.
    """
    norm_req = _dedupe_request_fact_types(req)
    tokens, sem_min, bm25_min, graph_seed_threshold, semantic_fetch = _resolve_parallel_thresholds(norm_req)
    spec = _ResultAssemblySpec(
        fact_types=norm_req.fact_types,
        limit=norm_req.limit,
        semantic_fetch=semantic_fetch,
        graph_seed_threshold=graph_seed_threshold,
    )

    sem_task = asyncio.create_task(_fetch_semantic_arm_ora(pool, norm_req, semantic_fetch, sem_min))
    bm25_task = asyncio.create_task(_fetch_bm25_arm_ora(pool, norm_req, tokens, bm25_min)) if tokens else None
    temp_task = asyncio.create_task(_fetch_temporal_arm_ora(pool, norm_req)) if norm_req.temporal_window else None

    all_tasks: list[asyncio.Task[Any]] = [t for t in (sem_task, bm25_task, temp_task) if t is not None]
    pending: set[asyncio.Task[Any]] = set(all_tasks)
    graph_tasks: dict[str, asyncio.Task[list[Any]]] = {}
    sem_rows: list[Any] = []
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                result = task.result()
                if task is sem_task:
                    sem_rows = result
                    graph_tasks = _spawn_graph_tasks(sem_rows, spec, run_graph)
                    all_tasks.extend(graph_tasks.values())
                    pending.update(graph_tasks.values())
    except BaseException:
        await _cancel_and_await(all_tasks)
        raise

    bm25_rows = bm25_task.result() if bm25_task is not None else []
    temporal_by_ft = temp_task.result() if temp_task is not None else {}
    graph_by_ft = {ft: graph_tasks[ft].result() for ft in norm_req.fact_types}

    semantic_bm25 = _assemble_semantic_bm25_results([*sem_rows, *bm25_rows], spec)
    return OracleFullRecallResult(
        semantic_bm25=semantic_bm25,
        temporal_by_ft=temporal_by_ft,
        graph_by_ft=graph_by_ft,
    )


async def fetch_temporal_spreading_neighbors_ora(
    conn,
    params: list[Any],
    extra_where: str = "",
) -> list[Any]:
    """Fetch one BFS hop of temporal/causal spreading neighbors via Oracle JSON_TABLE + CROSS APPLY."""
    if not params[1]:
        return []
    ora_params = list(params)
    ora_params[5] = OracleLiteralStr(ora_params[5])
    return await conn.fetch(
        f"""
        SELECT src.from_unit_id, mu.id, mu.text, mu.context, mu.event_date,
               mu.occurred_start, mu.occurred_end, mu.mentioned_at, mu.fact_type,
               mu.document_id, mu.chunk_id, mu.tags, mu.metadata, mu.proof_count,
               l.weight, l.link_type,
               1 - VECTOR_DISTANCE(mu.embedding, $1, COSINE) AS similarity
        FROM (
            SELECT HEXTORAW(REPLACE(jt.from_unit_id, '-', '')) AS from_unit_id
            FROM JSON_TABLE($2, '$[*]' COLUMNS (from_unit_id VARCHAR2(64) PATH '$')) jt
            WHERE jt.from_unit_id IS NOT NULL
        ) src
        CROSS APPLY (
            SELECT ml.to_unit_id, ml.weight, ml.link_type
            FROM {fq_table("memory_links")} ml
            WHERE ml.from_unit_id = src.from_unit_id
              AND ml.link_type IN ('temporal', 'causes', 'caused_by', 'enables', 'prevents')
              AND ml.weight >= 0.1
            ORDER BY ml.weight DESC
            FETCH FIRST $5 ROWS ONLY
        ) l
        JOIN {fq_table("memory_units")} mu ON mu.id = l.to_unit_id
        WHERE mu.bank_id = $6
          AND mu.fact_type = $3
          AND mu.embedding IS NOT NULL
          AND (1 - VECTOR_DISTANCE(mu.embedding, $1, COSINE)) >= $4
          {extra_where}
        """,
        *ora_params,
    )
