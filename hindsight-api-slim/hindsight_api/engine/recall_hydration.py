"""Post-recall enrichment hydration (chunks, source facts, entities).

Extracted from ``MemoryEngine._recall_internal`` so the three independent
enrichment lookups run concurrently on pooled connections when multiple
enrichments are requested, and so Oracle uses the fused single-round-trip
``observation_sources JOIN memory_units`` query for source facts.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from .db_utils import acquire_with_retry
from .memories import get_memories
from .memories.ora.recall import _await_all_or_cancel, _cancel_and_await
from .memories.postgres import PostgresMemories
from .response_models import ChunkInfo, MemoryFact
from .schema import fq_table
from .search.tags import tag_filter_active
from .source_facts import select_source_facts_within_budget
from .source_scope import visible_document_ids

if TYPE_CHECKING:
    from .memories.base import StoredMemory


@dataclass(frozen=True, slots=True)
class _ChunkSlot:
    """One rank position in a recall's chunk order: a fact's own chunk, or an observation."""

    id: str
    is_observation: bool


@dataclass(frozen=True, slots=True)
class _ChunkPlan:
    ordered_items: list[_ChunkSlot]
    seen_chunk_ids: set[str]
    observation_ids: list[uuid.UUID]
    carried_sources: dict[str, list[str] | None]


@dataclass(frozen=True, slots=True)
class RecallHydrationDeps:
    """Runtime callbacks and store handles for post-recall enrichment hydration."""

    backend: Any
    ops: Any
    store_read_conn: Callable[[str], Any]
    count_tokens: Callable[[str], int]
    truncate_to_tokens: Callable[[str, int], Any]
    entity_map_from_results: Callable[[dict[str, list[str]], dict[str, str]], dict[str, list[dict[str, str]]]]


@dataclass(frozen=True, slots=True)
class _ChunksHydrationOutput:
    chunks_dict: dict[str, ChunkInfo] | None
    total_chunk_tokens: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class _SourceFactsHydrationOutput:
    source_fact_ids_by_obs: dict[str, list[str]]
    source_facts_dict: dict[str, MemoryFact] | None
    source_facts_truncated: bool
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class _EntitiesHydrationOutput:
    fact_entity_map: dict[str, list[dict[str, str]]]
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class RecallHydrationResult:
    """Combined outputs and per-branch timings from post-recall enrichment hydration."""

    chunks_dict: dict[str, ChunkInfo] | None
    total_chunk_tokens: int
    chunk_fetch_seconds: float
    source_fact_ids_by_obs: dict[str, list[str]]
    source_facts_dict: dict[str, MemoryFact] | None
    source_facts_truncated: bool
    source_fact_fetch_seconds: float
    fact_entity_map: dict[str, list[dict[str, str]]]
    entity_fetch_seconds: float
    parallel_wall_seconds: float | None


@dataclass(frozen=True, slots=True)
class _LoadedSourceFacts:
    by_obs: dict[str, list[str]]
    ordered: list[str]
    rows_by_id: dict[str, StoredMemory]


def _iso_opt(value: Any) -> str | None:
    return value.isoformat() if value else None


def _make_source_fact(sid: str, r: StoredMemory) -> MemoryFact:
    return MemoryFact(
        id=sid,
        text=r.text,
        fact_type=r.fact_type,
        context=r.context,
        occurred_start=_iso_opt(r.occurred_start),
        occurred_end=_iso_opt(r.occurred_end),
        mentioned_at=_iso_opt(r.mentioned_at),
        document_id=r.document_id,
        metadata=r.metadata,
        chunk_id=str(r.chunk_id) if r.chunk_id else None,
        tags=r.tags or None,
    )


def _plan_chunk_slots(pre_budget_top_scored: list[Any]) -> _ChunkPlan:
    ordered_items: list[_ChunkSlot] = []
    seen_chunk_ids: set[str] = set()
    observation_ids: list[uuid.UUID] = []
    carried_sources: dict[str, list[str] | None] = {}
    for sr in pre_budget_top_scored:
        chunk_id = sr.retrieval.chunk_id
        if chunk_id and chunk_id not in seen_chunk_ids:
            ordered_items.append(_ChunkSlot(id=chunk_id, is_observation=False))
            seen_chunk_ids.add(chunk_id)
        elif not chunk_id and sr.retrieval.fact_type == "observation":
            ordered_items.append(_ChunkSlot(id=sr.id, is_observation=True))
            observation_ids.append(uuid.UUID(sr.id))
            carried_sources[sr.id] = sr.retrieval.source_memory_ids
    return _ChunkPlan(ordered_items, seen_chunk_ids, observation_ids, carried_sources)


def _attach_observation_sources(pre_budget_top_scored: list[Any], sources_read: Mapping[str, Any] | None) -> None:
    if sources_read is None:
        return
    for sr in pre_budget_top_scored:
        if sr.retrieval.fact_type == "observation" and sr.id in sources_read:
            sr.retrieval.source_memory_ids = sources_read[sr.id]


async def _resolve_observation_chunk_ids(
    deps: RecallHydrationDeps,
    request: Any,
    plan: _ChunkPlan,
    pre_budget_top_scored: list[Any],
) -> dict[str, list[str]]:
    if not plan.observation_ids:
        return {}
    obs_chunks = await get_memories().recall_observation_chunk_ids(
        backend=deps.backend,
        ops=deps.ops,
        fq_table=fq_table,
        bank_id=request.bank_id,
        observation_ids=plan.observation_ids,
        carried_sources=plan.carried_sources,
    )
    _attach_observation_sources(pre_budget_top_scored, obs_chunks.sources_by_observation)
    obs_chunk_ids: dict[str, list[str]] = {}
    for obs_id, cids in obs_chunks.chunk_ids_by_observation.items():
        for cid in cids:
            if cid not in plan.seen_chunk_ids:
                obs_chunk_ids.setdefault(obs_id, []).append(cid)
                plan.seen_chunk_ids.add(cid)
    return obs_chunk_ids


def _flatten_chunk_slots(ordered_items: list[_ChunkSlot], obs_chunk_ids: dict[str, list[str]]) -> list[str]:
    chunk_ids_ordered: list[str] = []
    for slot in ordered_items:
        if slot.is_observation:
            chunk_ids_ordered.extend(obs_chunk_ids.get(slot.id, []))
        else:
            chunk_ids_ordered.append(slot.id)
    return chunk_ids_ordered


async def _filter_chunks_by_visible_docs(
    deps: RecallHydrationDeps, request: Any, chunks_lookup: dict[str, Any]
) -> dict[str, Any]:
    if not chunks_lookup or not tag_filter_active(request.tags, request.tags_match, request.tag_groups):
        return chunks_lookup
    async with deps.store_read_conn(request.bank_id) as conn:
        visible_docs = await visible_document_ids(
            conn,
            fq_table,
            request.bank_id,
            (row["document_id"] for row in chunks_lookup.values()),
            tags=request.tags,
            tags_match=request.tags_match,
            tag_groups=request.tag_groups,
        )
    return {cid: row for cid, row in chunks_lookup.items() if row["document_id"] in visible_docs}


def _build_truncated_chunk(deps: RecallHydrationDeps, row: Any, remaining: int) -> ChunkInfo | None:
    if remaining <= 0:
        return None
    truncated = deps.truncate_to_tokens(cast(str, row["chunk_text"]), remaining).text
    return ChunkInfo(chunk_text=truncated, chunk_index=row["chunk_index"], truncated=True)


def _record_truncated_chunk(chunks_dict: dict[str, ChunkInfo], chunk_id: str, entry: ChunkInfo | None) -> bool:
    if entry is None:
        return False
    chunks_dict[chunk_id] = entry
    return True


def _full_chunk_info(chunk_text: str, row: Any) -> ChunkInfo:
    return ChunkInfo(chunk_text=chunk_text, chunk_index=row["chunk_index"], truncated=False)


def _pack_chunks_within_budget(
    deps: RecallHydrationDeps,
    chunk_ids_ordered: list[str],
    chunks_lookup: dict[str, Any],
    max_chunk_tokens: int,
) -> tuple[dict[str, ChunkInfo], int]:
    chunks_dict: dict[str, ChunkInfo] = {}
    total_tokens = 0
    valid_pairs = [(cid, chunks_lookup[cid]) for cid in chunk_ids_ordered if cid in chunks_lookup]
    for chunk_id, row in valid_pairs:
        chunk_text = cast(str, row["chunk_text"])
        chunk_tokens = deps.count_tokens(chunk_text)
        if total_tokens + chunk_tokens > max_chunk_tokens:
            entry = _build_truncated_chunk(deps, row, max_chunk_tokens - total_tokens)
            total_tokens = max_chunk_tokens if _record_truncated_chunk(chunks_dict, chunk_id, entry) else total_tokens
            break
        chunks_dict[chunk_id] = _full_chunk_info(chunk_text, row)
        total_tokens += chunk_tokens
    return chunks_dict, total_tokens


async def _hydrate_chunks(
    deps: RecallHydrationDeps,
    request: Any,
    pre_budget_top_scored: list[Any],
) -> _ChunksHydrationOutput:
    start = time.perf_counter()
    if not request.include_chunks or not pre_budget_top_scored:
        return _ChunksHydrationOutput(None, 0, time.perf_counter() - start)

    plan = _plan_chunk_slots(pre_budget_top_scored)
    obs_chunk_ids = await _resolve_observation_chunk_ids(deps, request, plan, pre_budget_top_scored)
    chunk_ids_ordered = _flatten_chunk_slots(plan.ordered_items, obs_chunk_ids)
    if not chunk_ids_ordered:
        return _ChunksHydrationOutput(None, 0, time.perf_counter() - start)

    chunks_lookup = await get_memories().recall_chunks(
        backend=deps.backend, fq_table=fq_table, bank_id=request.bank_id, chunk_ids=chunk_ids_ordered
    )
    chunks_lookup = await _filter_chunks_by_visible_docs(deps, request, chunks_lookup)
    chunks_dict, total_tokens = _pack_chunks_within_budget(
        deps, chunk_ids_ordered, chunks_lookup, request.max_chunk_tokens
    )
    return _ChunksHydrationOutput(chunks_dict, total_tokens, time.perf_counter() - start)


def _order_unique_source_ids(obs_sources: Mapping[str, Any]) -> tuple[dict[str, list[str]], list[str]]:
    by_obs: dict[str, list[str]] = {}
    seen: set[str] = set()
    ordered: list[str] = []
    for obs_id, raw_ids in obs_sources.items():
        sids = [str(s) for s in (raw_ids or [])]
        by_obs[str(obs_id)] = sids
        for sid in sids:
            if sid not in seen:
                ordered.append(sid)
                seen.add(sid)
    return by_obs, ordered


def _can_use_fused_source_facts(deps: RecallHydrationDeps, store: Any, all_carried: bool) -> bool:
    if all_carried or not getattr(deps.ops, "uses_observation_sources_table", False):
        return False
    return callable(getattr(store, "recall_observation_source_facts", None))


async def _load_source_facts(
    deps: RecallHydrationDeps,
    request: Any,
    observation_srs: list[Any],
    observation_ids: list[uuid.UUID],
) -> _LoadedSourceFacts:
    store = get_memories()
    all_carried = all(sr.retrieval.source_memory_ids is not None for sr in observation_srs)
    async with acquire_with_retry(deps.backend) as sf_conn:
        if _can_use_fused_source_facts(deps, store, all_carried):
            obs_sources, source_row_by_id = await store.recall_observation_source_facts(
                conn=sf_conn,
                fq_table=fq_table,
                bank_id=request.bank_id,
                observation_ids=observation_ids,
            )
            by_obs, ordered = _order_unique_source_ids(obs_sources)
            return _LoadedSourceFacts(by_obs, ordered, source_row_by_id)

        if all_carried:
            obs_sources_map: Mapping[str, Any] = {sr.id: sr.retrieval.source_memory_ids for sr in observation_srs}
        else:
            obs_sources_map = await store.recall_observation_sources(
                conn=sf_conn, fq_table=fq_table, bank_id=request.bank_id, observation_ids=observation_ids
            )
        by_obs, ordered = _order_unique_source_ids(obs_sources_map)
        source_row_by_id = (
            await store.recall_source_facts(conn=sf_conn, fq_table=fq_table, bank_id=request.bank_id, unit_ids=ordered)
            if ordered
            else {}
        )
        return _LoadedSourceFacts(by_obs, ordered, source_row_by_id)


def _select_source_facts_dict(
    deps: RecallHydrationDeps,
    request: Any,
    loaded: _LoadedSourceFacts,
) -> tuple[dict[str, MemoryFact], bool]:
    selection = select_source_facts_within_budget(
        source_ids_ordered=loaded.ordered,
        source_fact_ids_by_obs=loaded.by_obs,
        text_by_id={sid: r.text for sid, r in loaded.rows_by_id.items()},
        max_total_tokens=request.max_source_facts_tokens,
        max_tokens_per_observation=request.max_source_facts_tokens_per_observation,
        count_tokens=deps.count_tokens,
    )
    facts_dict = {sid: _make_source_fact(sid, loaded.rows_by_id[sid]) for sid in selection.ids}
    return facts_dict, selection.truncated


def _extract_observations(top_scored: list[Any]) -> tuple[list[Any], list[uuid.UUID]]:
    observation_srs = [sr for sr in top_scored if sr.retrieval.fact_type == "observation"]
    return observation_srs, [uuid.UUID(sr.id) for sr in observation_srs]


def _empty_source_facts(start: float, by_obs: dict[str, list[str]] | None = None) -> _SourceFactsHydrationOutput:
    return _SourceFactsHydrationOutput(by_obs or {}, None, False, time.perf_counter() - start)


async def _hydrate_source_facts(
    deps: RecallHydrationDeps,
    request: Any,
    top_scored: list[Any],
) -> _SourceFactsHydrationOutput:
    start = time.perf_counter()
    if not request.include_source_facts:
        return _empty_source_facts(start)

    observation_srs, observation_ids = _extract_observations(top_scored)
    if not observation_ids:
        return _empty_source_facts(start)

    loaded = await _load_source_facts(deps, request, observation_srs, observation_ids)
    if not loaded.ordered or not loaded.rows_by_id:
        return _empty_source_facts(start, loaded.by_obs)

    facts_dict, truncated = _select_source_facts_dict(deps, request, loaded)
    return _SourceFactsHydrationOutput(loaded.by_obs, facts_dict, truncated, time.perf_counter() - start)


async def _hydrate_entities_from_carried_ids(
    deps: RecallHydrationDeps, bank_id: str, top_scored: list[Any]
) -> dict[str, list[dict[str, str]]]:
    ids_by_unit = {sr.id: [str(e) for e in (sr.retrieval.entity_ids or [])] for sr in top_scored}
    union = {e for ids in ids_by_unit.values() for e in ids}
    names: dict[str, str] = {}
    if union:
        async with acquire_with_retry(deps.backend) as entity_conn:
            names = await get_memories().resolve_entity_names(
                conn=entity_conn, fq_table=fq_table, bank_id=bank_id, entity_ids=list(union)
            )
    return deps.entity_map_from_results(ids_by_unit, names)


async def _hydrate_entities(
    deps: RecallHydrationDeps,
    request: Any,
    top_scored: list[Any],
) -> _EntitiesHydrationOutput:
    start = time.perf_counter()
    if not request.include_entities or not top_scored:
        return _EntitiesHydrationOutput({}, time.perf_counter() - start)

    if all(sr.retrieval.entity_ids is not None for sr in top_scored):
        fact_entity_map = await _hydrate_entities_from_carried_ids(deps, request.bank_id, top_scored)
    else:
        unit_ids = [sr.id for sr in top_scored]
        async with acquire_with_retry(deps.backend) as entity_conn:
            fact_entity_map = await get_memories().entity_map_for_units(
                conn=entity_conn, fq_table=fq_table, bank_id=request.bank_id, unit_ids=unit_ids
            )
    return _EntitiesHydrationOutput(fact_entity_map, time.perf_counter() - start)


def _assemble_hydration_result(
    chunks_out: _ChunksHydrationOutput,
    sources_out: _SourceFactsHydrationOutput,
    entities_out: _EntitiesHydrationOutput,
    parallel_wall: float | None,
) -> RecallHydrationResult:
    return RecallHydrationResult(
        chunks_dict=chunks_out.chunks_dict,
        total_chunk_tokens=chunks_out.total_chunk_tokens,
        chunk_fetch_seconds=chunks_out.elapsed_seconds,
        source_fact_ids_by_obs=sources_out.source_fact_ids_by_obs,
        source_facts_dict=sources_out.source_facts_dict,
        source_facts_truncated=sources_out.source_facts_truncated,
        source_fact_fetch_seconds=sources_out.elapsed_seconds,
        fact_entity_map=entities_out.fact_entity_map,
        entity_fetch_seconds=entities_out.elapsed_seconds,
        parallel_wall_seconds=parallel_wall,
    )


async def _run_enrichments_parallel(
    deps: RecallHydrationDeps,
    request: Any,
    pre_budget_top_scored: list[Any],
    top_scored: list[Any],
) -> RecallHydrationResult:
    wall_start = time.perf_counter()
    chunks_task = asyncio.create_task(_hydrate_chunks(deps, request, pre_budget_top_scored))
    sources_task = asyncio.create_task(_hydrate_source_facts(deps, request, top_scored))
    entities_task = asyncio.create_task(_hydrate_entities(deps, request, top_scored))
    tasks = [chunks_task, sources_task, entities_task]
    try:
        await _await_all_or_cancel(tasks)
    except BaseException:
        await _cancel_and_await(tasks)
        raise
    return _assemble_hydration_result(
        chunks_task.result(),
        sources_task.result(),
        entities_task.result(),
        time.perf_counter() - wall_start,
    )


def _should_parallelize_enrichments(request: Any, pre_budget_top_scored: list[Any], top_scored: list[Any]) -> bool:
    want_chunks = bool(request.include_chunks and pre_budget_top_scored)
    has_obs = any(sr.retrieval.fact_type == "observation" for sr in top_scored)
    want_sources = bool(request.include_source_facts and has_obs)
    want_entities = bool(request.include_entities and top_scored)
    active_count = int(want_chunks) + int(want_sources) + int(want_entities)
    if active_count < 2:
        return False
    if want_chunks and want_sources:
        return isinstance(get_memories(), PostgresMemories)
    return True


async def hydrate_recall_enrichments(
    deps: RecallHydrationDeps,
    request: Any,
    pre_budget_top_scored: list[Any],
    top_scored: list[Any],
) -> RecallHydrationResult:
    """Hydrate requested chunks, source facts, and entities, parallelizing independent DB work."""
    if _should_parallelize_enrichments(request, pre_budget_top_scored, top_scored):
        return await _run_enrichments_parallel(deps, request, pre_budget_top_scored, top_scored)

    chunks_out = await _hydrate_chunks(deps, request, pre_budget_top_scored)
    sources_out = await _hydrate_source_facts(deps, request, top_scored)
    entities_out = await _hydrate_entities(deps, request, top_scored)
    return _assemble_hydration_result(chunks_out, sources_out, entities_out, None)
