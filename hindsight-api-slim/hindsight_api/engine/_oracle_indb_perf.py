"""Pure-Python performance helpers for Oracle AI Database 26ai in-DB ONNX providers.

Kept free of ``oracledb`` imports so unit tests and non-Oracle deployments can
import and validate these algorithms without the optional Oracle driver.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from .aiohttp_session import LoopLocal

T = TypeVar("T")

_DATE_HEADER_RE = re.compile(r"^(\[Date:[^\]]+\]\s*)")
_QUERY_TERM_RE = re.compile(r"\w+")
_MIN_QUERY_TERM_LEN = 3
_WORD_BOUNDARY_LOOKAHEAD = 30
_CLUSTER_TAIL_MARGIN = 32


class _SingleflightLeaderCancelled(Exception):
    """Internal sentinel signaling followers to recompute when the leader task was cancelled."""


def _find_term_hits(body_lower: str, query_terms: set[str]) -> list[int]:
    hits: list[int] = []
    for term in query_terms:
        start = 0
        while True:
            pos = body_lower.find(term, start)
            if pos == -1:
                break
            hits.append(pos)
            start = pos + len(term)
    hits.sort()
    return hits


def _best_window_start(hits: list[int], body_len: int, budget: int) -> int:
    span_limit = max(0, budget - _CLUSTER_TAIL_MARGIN)
    best_count = 0
    best_start = 0
    left = 0
    for right, hit_pos in enumerate(hits):
        while hit_pos - hits[left] > span_limit:
            left += 1
        count = right - left + 1
        if count > best_count:
            best_count = count
            midpoint = (hits[left] + hit_pos) // 2
            best_start = max(0, min(body_len - budget, midpoint - budget // 2))
    return best_start


def _split_date_header(doc: str, max_chars: int) -> tuple[str, str]:
    match = _DATE_HEADER_RE.match(doc)
    if match and len(match.group(1)) < max_chars // 2:
        header = match.group(1)
        return header, doc[len(header) :]
    return "", doc


def _extract_query_terms(query: str) -> set[str]:
    return {t for t in _QUERY_TERM_RE.findall(query.lower()) if len(t) >= _MIN_QUERY_TERM_LEN}


def _snap_to_word_boundary(body: str, start: int) -> int:
    if start <= 0:
        return 0
    limit = min(len(body), start + _WORD_BOUNDARY_LOOKAHEAD)
    space_pos = body.find(" ", start, limit)
    if space_pos != -1 and space_pos + 1 < len(body):
        return space_pos + 1
    return start


def extract_query_focused_window(query: str, doc: str, max_chars: int) -> str:
    """Return a slice of *doc* up to *max_chars* centered on *query* terms.

    Preserves any leading ``[Date: ...]`` prefix injected by ``CrossEncoderReranker``.
    Falls back to ``doc[:max_chars]`` when *doc* already fits or when no query
    term appears in the document body.
    """
    if max_chars <= 0 or not doc:
        return ""
    if len(doc) <= max_chars:
        return doc

    header, body = _split_date_header(doc, max_chars)
    budget = max_chars - len(header)
    if len(body) <= budget:
        return header + body

    query_terms = _extract_query_terms(query)
    hits = _find_term_hits(body.lower(), query_terms) if query_terms else []
    if not hits:
        return doc[:max_chars]

    start = _snap_to_word_boundary(body, _best_window_start(hits, len(body), budget))
    return header + body[start : start + budget]


def _balanced_chunk_sizes(total: int, num_shards: int) -> list[int]:
    base, rem = divmod(total, num_shards)
    return [base + (1 if idx < rem else 0) for idx in range(num_shards)]


def partition_balanced_batches(
    items: list[T],
    batch_size: int,
    max_concurrent: int,
) -> list[list[T]]:
    """Split *items* into balanced shards that respect *batch_size* and fill *max_concurrent*.

    Small inputs (fewer than ``max_concurrent * 4`` items) keep standard fixed
    ``batch_size`` slicing to avoid tiny shards; larger inputs distribute evenly
    across at least ``max_concurrent`` shards (e.g. 80 items across 4 shards as
    ``20/20/20/20`` instead of an unbalanced ``32/32/16`` tail).
    """
    n = len(items)
    if n == 0:
        return []
    capped_batch = max(1, batch_size)
    capped_conc = max(1, max_concurrent)

    if capped_conc <= 1 or n < capped_conc * 4:
        return [items[i : i + capped_batch] for i in range(0, n, capped_batch)]

    num_shards = max(math.ceil(n / capped_batch), capped_conc)
    batches: list[list[T]] = []
    offset = 0
    for size in _balanced_chunk_sizes(n, num_shards):
        batches.append(items[offset : offset + size])
        offset += size
    return batches


def dedupe_pairs(pairs: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[int]]:
    """Return unique ``(query, doc)`` pairs in first-seen order and an index map back to *pairs*."""
    unique: list[tuple[str, str]] = []
    seen: dict[tuple[str, str], int] = {}
    index_map: list[int] = []
    for pair in pairs:
        pos = seen.get(pair)
        if pos is None:
            pos = len(unique)
            seen[pair] = pos
            unique.append(pair)
        index_map.append(pos)
    return unique, index_map


@dataclass
class _CachePlan:
    keys: list[str]
    resolved: dict[str, tuple[float, ...]]
    waiters: dict[str, tuple[str, asyncio.Future[tuple[float, ...]]]]
    owned_keys: list[str]
    owned_texts: list[str]
    owned_futures: dict[str, asyncio.Future[tuple[float, ...]]]

    def is_tracked(self, key: str) -> bool:
        return key in self.resolved or key in self.waiters or key in self.owned_futures


def _set_future_result(fut: asyncio.Future[tuple[float, ...]], value: tuple[float, ...]) -> None:
    if not fut.done():
        fut.set_result(value)


def _set_future_exception(fut: asyncio.Future[tuple[float, ...]], exc: BaseException) -> None:
    if not fut.done():
        fut.set_exception(exc)
        # Retrieve so an unhandled singleflight future never emits a warning when unawaited.
        fut.exception()


class QueryEmbeddingCache:
    """Bounded LRU+TTL query embedding cache with per-loop async singleflight deduplication.

    Keys normalize only outer whitespace (``text.strip()``) so case-sensitive
    tokenizers (e.g. ModernBERT/Gemma BPE) preserve exact vector parity.
    """

    def __init__(
        self,
        *,
        max_size: int = 512,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_size = max(0, max_size)
        self.ttl_seconds = max(0.0, ttl_seconds)
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, tuple[float, ...]]] = OrderedDict()
        self._inflight: LoopLocal[dict[str, asyncio.Future[tuple[float, ...]]]] = LoopLocal(dict)

    @property
    def enabled(self) -> bool:
        return self.max_size > 0 and self.ttl_seconds > 0.0

    @staticmethod
    def _normalize(text: str) -> str:
        return text.strip()

    def _get_fresh(self, key: str, now: float) -> tuple[float, ...] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, vec = entry
        if expires_at <= now:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return vec

    def _put(self, key: str, vec: tuple[float, ...], now: float) -> None:
        if not self.enabled:
            return
        self._entries[key] = (now + self.ttl_seconds, vec)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        """Drop all cached entries (does not cancel in-flight lookups)."""
        self._entries.clear()

    def _register_miss(
        self,
        plan: _CachePlan,
        inflight: dict[str, asyncio.Future[tuple[float, ...]]],
        raw_text: str,
        key: str,
    ) -> None:
        existing = inflight.get(key)
        if existing is not None:
            plan.waiters[key] = (raw_text, existing)
            return
        fut: asyncio.Future[tuple[float, ...]] = asyncio.get_running_loop().create_future()
        inflight[key] = fut
        plan.owned_keys.append(key)
        plan.owned_texts.append(raw_text)
        plan.owned_futures[key] = fut

    def _build_plan(
        self,
        texts: list[str],
        inflight: dict[str, asyncio.Future[tuple[float, ...]]],
    ) -> _CachePlan:
        now = self._clock()
        plan = _CachePlan(
            keys=[self._normalize(t) for t in texts],
            resolved={},
            waiters={},
            owned_keys=[],
            owned_texts=[],
            owned_futures={},
        )
        for raw_text, key in zip(texts, plan.keys):
            if plan.is_tracked(key):
                continue
            cached = self._get_fresh(key, now)
            if cached is not None:
                plan.resolved[key] = cached
            else:
                self._register_miss(plan, inflight, raw_text, key)
        return plan

    def _publish_owned(self, plan: _CachePlan, computed: list[list[float]]) -> None:
        if len(computed) != len(plan.owned_keys):
            raise RuntimeError(
                f"Oracle embedding backend returned {len(computed)} vectors for {len(plan.owned_keys)} queries"
            )
        finish_now = self._clock()
        for key, vec in zip(plan.owned_keys, computed):
            frozen = tuple(float(x) for x in vec)
            self._put(key, frozen, finish_now)
            plan.resolved[key] = frozen
            _set_future_result(plan.owned_futures[key], frozen)

    @staticmethod
    def _cleanup_inflight(
        plan: _CachePlan,
        inflight: dict[str, asyncio.Future[tuple[float, ...]]],
    ) -> None:
        for key, fut in plan.owned_futures.items():
            if inflight.get(key) is fut:
                inflight.pop(key, None)

    async def _compute_owned(
        self,
        plan: _CachePlan,
        inflight: dict[str, asyncio.Future[tuple[float, ...]]],
        compute_missing: Callable[[list[str]], Awaitable[list[list[float]]]],
    ) -> None:
        try:
            computed = await compute_missing(plan.owned_texts)
            self._publish_owned(plan, computed)
        except BaseException as exc:
            peer_exc: BaseException = _SingleflightLeaderCancelled() if isinstance(exc, asyncio.CancelledError) else exc
            for fut in plan.owned_futures.values():
                _set_future_exception(fut, peer_exc)
            raise
        finally:
            self._cleanup_inflight(plan, inflight)

    @staticmethod
    async def _await_single_waiter(fut: asyncio.Future[tuple[float, ...]]) -> tuple[float, ...] | None:
        try:
            return await asyncio.shield(fut)
        except _SingleflightLeaderCancelled:
            return None

    async def _recompute_retries(
        self,
        plan: _CachePlan,
        retry_keys: list[str],
        retry_texts: list[str],
        compute_missing: Callable[[list[str]], Awaitable[list[list[float]]]],
    ) -> None:
        if not retry_texts:
            return
        recomputed = await self.get_or_compute(retry_texts, compute_missing)
        for key, vec in zip(retry_keys, recomputed):
            plan.resolved[key] = tuple(vec)

    async def _await_waiters(
        self,
        plan: _CachePlan,
        compute_missing: Callable[[list[str]], Awaitable[list[list[float]]]],
    ) -> None:
        retry_keys: list[str] = []
        retry_texts: list[str] = []
        for key, (raw_text, fut) in plan.waiters.items():
            vec = await self._await_single_waiter(fut)
            if vec is None:
                retry_keys.append(key)
                retry_texts.append(raw_text)
            else:
                plan.resolved[key] = vec
        await self._recompute_retries(plan, retry_keys, retry_texts, compute_missing)

    async def get_or_compute(
        self,
        texts: list[str],
        compute_missing: Callable[[list[str]], Awaitable[list[list[float]]]],
    ) -> list[list[float]]:
        """Resolve *texts* using cache hits, in-flight singleflight waiters, and one batched compute."""
        if not texts:
            return []
        if not self.enabled:
            return await compute_missing(texts)

        inflight = self._inflight.get()
        plan = self._build_plan(texts, inflight)
        if plan.owned_texts:
            await self._compute_owned(plan, inflight, compute_missing)
        if plan.waiters:
            await self._await_waiters(plan, compute_missing)
        return [list(plan.resolved[key]) for key in plan.keys]
