"""Pure-Python performance helpers for Oracle AI Database 26ai in-DB ONNX providers.

Kept free of ``oracledb`` imports so unit tests and non-Oracle deployments can
import and validate these algorithms without the optional Oracle driver.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import re
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from .aiohttp_session import LoopLocal

T = TypeVar("T")

_DATE_HEADER_RE = re.compile(r"^(\[Date:[^\]]+\]\s*)")
_QUERY_TERM_RE = re.compile(r"\w+")
_MIN_QUERY_TERM_LEN = 3
_WORD_BOUNDARY_LOOKAHEAD = 30


@dataclass(frozen=True, slots=True)
class _TermHit:
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int


class _SingleflightLeaderCancelled(Exception):
    """Internal sentinel signaling followers to recompute when the leader task was cancelled."""


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """Truncate *text* so its UTF-8 encoding fits within *max_bytes* without splitting a codepoint."""
    if max_bytes <= 0 or not text:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


_truncate_utf8 = truncate_utf8_bytes


def _find_term_spans(body: str, query_terms: set[str]) -> list[tuple[int, int]]:
    body_lower = body.lower()
    body_len = len(body)
    spans: list[tuple[int, int]] = []
    for term in query_terms:
        start = 0
        while True:
            pos = body_lower.find(term, start)
            if pos == -1:
                break
            if pos < body_len:
                spans.append((pos, min(body_len, pos + len(term))))
            start = pos + len(term)
    spans.sort()
    return spans


def _advance_byte_offset(
    body: str,
    cursor: tuple[int, int],
    span: tuple[int, int],
) -> tuple[int, int, tuple[int, int]]:
    prev_char, byte_pos = cursor
    char_start, char_end = span
    if char_start >= prev_char:
        byte_start = byte_pos + _utf8_len(body[prev_char:char_start])
        byte_end = byte_start + _utf8_len(body[char_start:char_end])
        return byte_start, byte_end, (char_end, byte_end)
    byte_start = byte_pos - _utf8_len(body[char_start:prev_char])
    byte_end = byte_start + _utf8_len(body[char_start:char_end])
    if char_end > prev_char:
        return byte_start, byte_end, (char_end, byte_end)
    return byte_start, byte_end, cursor


def _build_term_hits(body: str, spans: list[tuple[int, int]]) -> list[_TermHit]:
    hits: list[_TermHit] = []
    cursor = (0, 0)
    for char_start, char_end in spans:
        byte_start, byte_end, cursor = _advance_byte_offset(body, cursor, (char_start, char_end))
        hits.append(_TermHit(char_start, char_end, byte_start, byte_end))
    return hits


def _cluster_fits(first: _TermHit, last: _TermHit, char_budget: int, byte_budget: int | None) -> bool:
    if last.char_end - first.char_start > char_budget:
        return False
    if byte_budget is not None and last.byte_end - first.byte_start > byte_budget:
        return False
    return True


def _best_cluster_bounds(hits: list[_TermHit], char_budget: int, byte_budget: int | None) -> tuple[int, int]:
    best_count = 0
    best_bounds = (hits[0].char_start, hits[0].char_end)
    left = 0
    for right, hit in enumerate(hits):
        while left < right and not _cluster_fits(hits[left], hit, char_budget, byte_budget):
            left += 1
        if not _cluster_fits(hits[left], hit, char_budget, byte_budget):
            continue
        count = right - left + 1
        if count > best_count:
            best_count = count
            best_bounds = (hits[left].char_start, hit.char_end)
    return best_bounds


def _split_date_header(doc: str, max_chars: int, max_bytes: int | None) -> tuple[str, str]:
    match = _DATE_HEADER_RE.match(doc)
    if not match:
        return "", doc
    header = match.group(1)
    if len(header) >= max_chars:
        return "", doc
    if max_bytes is not None and _utf8_len(header) >= max_bytes:
        return "", doc
    return header, doc[len(header) :]


def _extract_query_terms(query: str) -> set[str]:
    return {t for t in _QUERY_TERM_RE.findall(query.lower()) if len(t) >= _MIN_QUERY_TERM_LEN}


def _snap_to_word_boundary(body: str, start: int, *, max_start: int | None = None) -> int:
    if start <= 0:
        return 0
    max_pos = len(body) - 1 if max_start is None else min(len(body) - 1, max_start)
    limit = min(len(body), start + _WORD_BOUNDARY_LOOKAHEAD, max_pos + 1)
    space_pos = body.find(" ", start, limit)
    return space_pos + 1 if space_pos != -1 else start


def _fit_utf8_centered(body: str, midpoint: int, char_budget: int, byte_budget: int) -> str:
    """Center a slice around *midpoint* that fits within both *char_budget* and *byte_budget*."""
    # Expand/shrink symmetrically around midpoint using binary search on half-width in chars.
    max_span = min(len(body), char_budget)
    lo, hi = 0, max_span
    best = ""
    while lo <= hi:
        span = (lo + hi) // 2
        start = max(0, min(len(body) - span, midpoint - span // 2))
        candidate = body[start : start + span]
        if _utf8_len(candidate) <= byte_budget:
            best = candidate
            lo = span + 1
        else:
            hi = span - 1
    return best


def _fallback_prefix(doc: str, max_chars: int, max_bytes: int | None) -> str:
    clipped = doc[:max_chars]
    return _truncate_utf8(clipped, max_bytes) if max_bytes is not None else clipped


def _fits_budget(text: str, max_chars: int, max_bytes: int | None) -> bool:
    if len(text) > max_chars:
        return False
    return max_bytes is None or _utf8_len(text) <= max_bytes


def _is_empty_window_request(doc: str, max_chars: int, max_bytes: int | None) -> bool:
    if not doc or max_chars <= 0:
        return True
    return max_bytes is not None and max_bytes <= 0


def _select_body_window(body: str, hits: list[_TermHit], char_budget: int, byte_budget: int | None) -> str:
    cluster_start, cluster_end = _best_cluster_bounds(hits, char_budget, byte_budget)
    midpoint = (cluster_start + cluster_end) // 2
    if byte_budget is not None:
        return _fit_utf8_centered(body, midpoint, char_budget, byte_budget)
    raw_start = max(0, min(len(body) - char_budget, midpoint - char_budget // 2))
    start = _snap_to_word_boundary(body, raw_start, max_start=cluster_start)
    return body[start : start + char_budget]


def extract_query_focused_window(
    query: str,
    doc: str,
    max_chars: int,
    *,
    max_bytes: int | None = None,
) -> str:
    """Return a slice of *doc* centered on *query* terms within both *max_chars* and *max_bytes*.

    Reserves explicit character and UTF-8 byte budgets for any leading ``[Date: ...]``
    prefix injected by ``CrossEncoderReranker`` so subsequent UTF-8 byte capping
    never amputates the date header or the centered query match.
    """
    if _is_empty_window_request(doc, max_chars, max_bytes):
        return ""
    if _fits_budget(doc, max_chars, max_bytes):
        return doc

    header, body = _split_date_header(doc, max_chars, max_bytes)
    char_budget = max_chars - len(header)
    byte_budget = (max_bytes - _utf8_len(header)) if max_bytes is not None else None
    if _fits_budget(body, char_budget, byte_budget):
        return header + body

    query_terms = _extract_query_terms(query)
    spans = _find_term_spans(body, query_terms) if query_terms else []
    if not spans:
        return _fallback_prefix(doc, max_chars, max_bytes)

    hits = _build_term_hits(body, spans)
    return header + _select_body_window(body, hits, char_budget, byte_budget)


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
    """Thread-safe bounded LRU+TTL query embedding cache with per-loop async singleflight.

    Keys are exact ``(namespace, text)`` pairs with **no whitespace stripping**,
    because SentencePiece/BPE tokenizers treat leading/trailing whitespace as
    meaningful tokens that shift embeddings significantly.
    """

    def __init__(
        self,
        *,
        max_size: int = 512,
        ttl_seconds: float = 300.0,
        namespace: str = "",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_size = max(0, max_size)
        self.ttl_seconds = max(0.0, ttl_seconds)
        self.namespace = namespace
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, tuple[float, ...]]] = OrderedDict()
        self._inflight: LoopLocal[dict[str, asyncio.Future[tuple[float, ...]]]] = LoopLocal(dict)

    @property
    def enabled(self) -> bool:
        return self.max_size > 0 and self.ttl_seconds > 0.0

    def _cache_key(self, text: str) -> str:
        return f"{self.namespace}\0{text}" if self.namespace else text

    def _get_fresh(self, key: str, now: float) -> tuple[float, ...] | None:
        with self._lock:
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
        with self._lock:
            self._entries[key] = (now + self.ttl_seconds, vec)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Drop all cached entries (does not cancel in-flight lookups)."""
        with self._lock:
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
            keys=[self._cache_key(t) for t in texts],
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


_loop_pools: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, Any]] = weakref.WeakKeyDictionary()
_loop_pool_users: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, weakref.WeakSet[Any]]] = (
    weakref.WeakKeyDictionary()
)
_pool_init_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()
_pool_prewarm_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)
_perf_logger = logging.getLogger(__name__)
_ORACLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$#]{0,127}$")


def validate_oracle_model_name(name: str) -> str:
    """Validate and normalize an Oracle mining/ONNX model identifier.

    ``VECTOR_EMBEDDING`` and ``PREDICTION`` require the model name as a SQL
    identifier rather than a bind variable, so strict identifier validation is
    mandatory before interpolating it into SQL.
    """
    cleaned = name.strip()
    if not _ORACLE_IDENT_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid Oracle ONNX model name {name!r}: must match ^[A-Za-z_][A-Za-z0-9_$#]{{0,127}}$")
    return cleaned.upper()


def _track_loop_pool_user(loop: asyncio.AbstractEventLoop, pool_cache_key: str, client: Any) -> None:
    _loop_pool_users.setdefault(loop, {}).setdefault(pool_cache_key, weakref.WeakSet()).add(client)


def _release_loop_pool_user(loop: asyncio.AbstractEventLoop, pool_cache_key: str, client: Any) -> bool:
    pool_users_by_key = _loop_pool_users.get(loop)
    if pool_users_by_key is None:
        return True
    users = pool_users_by_key.get(pool_cache_key)
    if users is not None:
        users.discard(client)
        if users:
            return False
        pool_users_by_key.pop(pool_cache_key, None)
    if not pool_users_by_key:
        _loop_pool_users.pop(loop, None)
    return True


def _pop_loop_pool(loop: asyncio.AbstractEventLoop, pool_cache_key: str, client: Any) -> Any | None:
    """Deregister *client* on *loop* and pop the pool when no other user remains."""
    if not _release_loop_pool_user(loop, pool_cache_key, client):
        return None
    pools = _loop_pools.get(loop)
    pool = pools.pop(pool_cache_key, None) if pools is not None else None
    if pools is not None and not pools:
        _loop_pools.pop(loop, None)
    prewarm_locks = _pool_prewarm_locks.get(loop)
    if prewarm_locks is not None:
        prewarm_locks.pop(pool_cache_key, None)
        if not prewarm_locks:
            _pool_prewarm_locks.pop(loop, None)
    return pool


def _raise_prewarm_release_outcome(
    outcomes: list[tuple[asyncio.CancelledError | None, Exception | None]],
    *,
    raise_on_release_error: bool,
) -> None:
    cancelled_exc = next((cancel_err for cancel_err, _ in outcomes if cancel_err is not None), None)
    if cancelled_exc is not None:
        raise cancelled_exc
    if not raise_on_release_error:
        return
    first_release_error = next((rel_err for _, rel_err in outcomes if rel_err is not None), None)
    if first_release_error is not None:
        raise first_release_error


async def _call_if_present(obj: Any, method_name: str, *args: Any) -> bool:
    fn = getattr(obj, method_name, None)
    if not callable(fn):
        return False
    res = fn(*args)
    if inspect.isawaitable(res):
        await res
    return True


async def _close_pool_safely(pool: Any, *, force: bool = False) -> None:
    close_fn = getattr(pool, "close", None)
    if not callable(close_fn):
        return
    try:
        await close_fn(force=force)
    except TypeError:
        await close_fn()


async def _close_client_loop_pools(
    running_loop: asyncio.AbstractEventLoop,
    client: Any,
    *,
    force: bool = False,
) -> None:
    """Close *client*'s pool on *running_loop* and any other tracked loops."""
    pool_loops = client._pool_loops
    pool_cache_key = client._pool_cache_key
    pool_loops.discard(running_loop)
    pool = _pop_loop_pool(running_loop, pool_cache_key, client)
    if pool is not None:
        await _close_pool_safely(pool, force=force)
    for other_loop in [lp for lp in list(pool_loops) if lp is not running_loop]:
        pool_loops.discard(other_loop)
        stale_pool = _pop_loop_pool(other_loop, pool_cache_key, client)
        if stale_pool is None:
            continue
        if other_loop.is_running() and not other_loop.is_closed():
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(_close_pool_safely(stale_pool, force=force), other_loop)
            )
        else:
            await _close_pool_safely(stale_pool, force=True)


async def close_pools_for_loop(
    loop: asyncio.AbstractEventLoop | None = None,
    *,
    force: bool = False,
) -> int:
    """Close and deregister all Oracle in-DB ONNX pools bound to *loop*.

    Call during application shutdown (or test teardown) so pools do not retain
    references to closed event loops or hold idle Oracle sessions open.
    """
    target_loop = loop or asyncio.get_running_loop()
    pools = _loop_pools.pop(target_loop, None)
    _loop_pool_users.pop(target_loop, None)
    _pool_init_locks.pop(target_loop, None)
    _pool_prewarm_locks.pop(target_loop, None)
    if not pools:
        return 0
    results = await asyncio.gather(
        *(_close_pool_safely(p, force=force) for p in pools.values()), return_exceptions=True
    )
    for res in results:
        if isinstance(res, Exception):
            _perf_logger.warning("OracleInDbClient: error closing pooled ONNX connection pool: %s", res)
    return len(pools)


def _cap_prewarm_target(requested: int, pool: Any) -> int:
    pool_max = getattr(pool, "max", None)
    if isinstance(pool_max, bool) or not isinstance(pool_max, int):
        return requested
    return min(requested, pool_max) if pool_max > 0 else requested


@dataclass(frozen=True, slots=True)
class ResolvedOraclePool:
    """Resolved pool sizing and cache key for one :class:`OracleInDbClient`."""

    min_sessions: int
    max_sessions: int
    pool_cache_key: str


@dataclass(frozen=True, slots=True)
class OraclePoolSpec:
    """Pool isolation and sizing parameters for an :class:`OracleInDbClient`."""

    pool_key: str | None = None
    min_sessions: int = 1

    def resolve(self, database_url: str, max_concurrent: int) -> ResolvedOraclePool:
        """Compute bounded pool sizing and a sizing-aware cache key."""
        min_sess = max(1, self.min_sessions)
        max_sess = max(min_sess, max_concurrent) if self.pool_key else max(4, max_concurrent)
        bounded_min = min(min_sess, max_sess)
        base_key = f"{database_url}\0{self.pool_key}" if self.pool_key else database_url
        return ResolvedOraclePool(
            min_sessions=bounded_min,
            max_sessions=max_sess,
            pool_cache_key=f"{base_key}\0{bounded_min}:{max_sess}",
        )


@dataclass(frozen=True, slots=True)
class _PrewarmProbe:
    pool: Any
    sql: str
    params: dict[str, Any]
    discarded: set[int]
