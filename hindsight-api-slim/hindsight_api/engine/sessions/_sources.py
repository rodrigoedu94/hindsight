"""Own-session provenance checks and verbatim source quote lookup for session thoughts."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ..db_utils import acquire_with_retry
from . import watch as W
from ._store import SessionKey, load_session_document_id
from .models import SessionThoughtSource
from .saving import is_session_memory

if TYPE_CHECKING:
    from ...models import RequestContext

logger = logging.getLogger(__name__)

MIN_QUOTE_SCORE = 3


class SourcePick(BaseModel):
    """A note's source and how well its quote matches the note (None: no sentence matched)."""

    source: SessionThoughtSource
    score: float | None = None


@dataclass(frozen=True)
class SourceQuery:
    """Inputs for locating the best verbatim source quote backing a thought."""

    bank_id: str
    note: str
    rc: RequestContext
    seen: str = ""
    min_quote_score: float = MIN_QUOTE_SCORE

    @cached_property
    def seen_words(self) -> frozenset[str]:
        return frozenset(W.words(self.seen)) if self.seen else frozenset()


async def _any_own_memory(
    engine: Any, key: SessionKey, memory_ids: list[str], rc_and_own: tuple[RequestContext, str]
) -> bool:
    rc, own = rc_and_own
    get_unit = partial(engine.get_memory_unit, key.bank_id, request_context=rc)
    for mid in memory_ids:
        if await is_session_memory(mid, get_unit, key.session_id, own):
            return True
    return False


async def is_from_this_session(engine: Any, key: SessionKey, memory_ids: list[str], rc: RequestContext) -> bool:
    """Return True if any referenced memory unit belongs solely to this session's own turns."""
    if not memory_ids:
        return False
    try:
        backend = await engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            own = await load_session_document_id(conn, key)
        if not own:
            return False
        return await _any_own_memory(engine, key, memory_ids, (rc, own))
    except Exception as exc:
        logger.warning(f"session own-source check failed for {key.bank_id}: {exc}")
        return False


def _backing_score(memory: dict[str, Any], note: str) -> float:
    score = W.quote_score(str(memory.get("text") or ""), note)
    return float("-inf") if score is None else score


def _has_new_chunk(unit: dict[str, Any] | None, units: list[dict[str, Any]]) -> bool:
    if not unit or not unit.get("chunk_id"):
        return False
    chunk_id = unit["chunk_id"]
    return all(u.get("chunk_id") != chunk_id for u in units)


async def _collect_memory_units(
    engine: Any, bank_id: str, memory: dict[str, Any], rc: RequestContext
) -> list[dict[str, Any]]:
    units = [memory]
    for source_id in (memory.get("source_memory_ids") or [])[:12]:
        unit = await engine.get_memory_unit(bank_id, source_id, request_context=rc)
        if _has_new_chunk(unit, units):
            units.append(unit)
    units.sort(key=lambda u: str(u.get("mentioned_at") or ""), reverse=True)
    return units


def _is_better_score(score: float | None, best: SourcePick | None) -> bool:
    if score is None:
        return False
    if best is None or best.score is None:
        return True
    return score > best.score


def _meets_min_quote(best: SourcePick | None, min_score: float) -> bool:
    if best is None or best.score is None:
        return False
    return best.score >= min_score


def _has_chunk_and_doc(unit: dict[str, Any]) -> bool:
    return bool(unit.get("chunk_id")) and bool(unit.get("document_id"))


async def _pick_from_unit(
    engine: Any, unit: dict[str, Any], query: SourceQuery, best: SourcePick | None
) -> SourcePick | None:
    if not _has_chunk_and_doc(unit):
        return best
    chunk = await engine.get_chunk(unit["chunk_id"], request_context=query.rc)
    chunk_text = (chunk or {}).get("chunk_text") or ""
    quote = W.best_sentence(W.readable(chunk_text), query.note, query.seen_words)
    score = W.quote_score(quote, query.note) if quote else None
    if not _is_better_score(score, best):
        return best
    return SourcePick(
        source=SessionThoughtSource(
            document_id=unit["document_id"], quote=quote, mentioned_at=unit.get("mentioned_at")
        ),
        score=score,
    )


async def _scan_units_for_quote(
    engine: Any, units: list[dict[str, Any]], query: SourceQuery, best: SourcePick | None
) -> SourcePick | None:
    for unit in units:
        best = await _pick_from_unit(engine, unit, query, best)
    return best


def _fallback_source(top_units: list[dict[str, Any]]) -> SourcePick | None:
    first = next((u for u in top_units if u.get("document_id")), None)
    if first is None:
        return None
    return SourcePick(
        source=SessionThoughtSource(document_id=first["document_id"], mentioned_at=first.get("mentioned_at"))
    )


def _finalize_source_pick(
    best: SourcePick | None, top_units: list[dict[str, Any]], min_score: float
) -> SourcePick | None:
    if best is None:
        return _fallback_source(top_units)
    if best.score is not None and best.score < min_score:
        best.source.quote = ""
    return best


async def _load_ranked_memories(engine: Any, memory_ids: list[str], query: SourceQuery) -> list[dict[str, Any]]:
    used: list[dict[str, Any]] = []
    for mid in memory_ids:
        unit = await engine.get_memory_unit(query.bank_id, mid, request_context=query.rc)
        if unit:
            used.append(unit)
    return sorted(used, key=lambda m: _backing_score(m, query.note), reverse=True)[:3]


async def _search_ranked_sources(engine: Any, ranked: list[dict[str, Any]], query: SourceQuery) -> SourcePick | None:
    best: SourcePick | None = None
    top_units: list[dict[str, Any]] = []
    for memory in ranked:
        units = await _collect_memory_units(engine, query.bank_id, memory, query.rc)
        top_units = top_units or units
        best = await _scan_units_for_quote(engine, units, query, best)
        if _meets_min_quote(best, query.min_quote_score):
            break
    return _finalize_source_pick(best, top_units, query.min_quote_score)


async def find_source_pick(engine: Any, memory_ids: list[str], query: SourceQuery) -> SourcePick | None:
    """Locate the strongest verbatim backing quote among the chunks referenced by ``memory_ids``."""
    if not memory_ids:
        return None
    try:
        ranked = await _load_ranked_memories(engine, memory_ids, query)
        if not ranked:
            return None
        return await _search_ranked_sources(engine, ranked, query)
    except Exception as exc:
        logger.warning(f"session note source lookup failed for {query.bank_id}: {exc}")
        return None
