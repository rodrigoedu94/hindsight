"""Reference-counted lifecycle and GC-safe shutdown for MemoryEngine model providers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import logging
import sys
import threading
import weakref
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_provider_refcounts_lock = threading.Lock()
_provider_refcounts: dict[int, int] = {}
_pending_close_tokens: dict[int, object] = {}
_closing_waiters: dict[int, list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]]] = {}
_pending_close_lock = threading.Lock()
_pending_close_tasks: set[asyncio.Task[Any]] = set()
_pending_close_futures: set[concurrent.futures.Future[Any]] = set()
_inflight_pool_closes_lock = threading.Lock()
_inflight_pool_closes: dict[int, _CrossLoopCloseClaim] = {}
_closed_pools: weakref.WeakSet[Any] = weakref.WeakSet()


@dataclass(frozen=True, slots=True)
class PendingCloseTarget:
    """Provider instance paired with the refcount-zero transition token that scheduled its close."""

    provider: Any
    token: object


@dataclass
class ProviderRefState:
    """Tracked provider identities and owner loop for one MemoryEngine instance."""

    ids: list[int]
    providers: list[Any]
    released: bool = False
    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop] | None = None
    span_recorder_refs: tuple[weakref.ReferenceType[Any], ...] = ()
    pending_targets: list[PendingCloseTarget] = field(default_factory=list)


def get_running_loop_or_none() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def current_loop_ref() -> weakref.ReferenceType[asyncio.AbstractEventLoop] | None:
    loop = get_running_loop_or_none()
    return weakref.ref(loop) if loop is not None else None


def _maybe_new_close_target(pid: int, provider: Any) -> PendingCloseTarget | None:
    if not callable(getattr(provider, "aclose", None)):
        return None
    token = object()
    _pending_close_tokens[pid] = token
    return PendingCloseTarget(provider=provider, token=token)


def _release_unclaimed_tokens(targets: list[PendingCloseTarget]) -> None:
    with _provider_refcounts_lock:
        for entry in targets:
            pid = id(entry.provider)
            if _pending_close_tokens.get(pid) is entry.token:
                _pending_close_tokens.pop(pid, None)


def _try_claim_target(
    entry: PendingCloseTarget,
    waiter_loop: asyncio.AbstractEventLoop | None,
) -> tuple[str, asyncio.Future[None] | None]:
    pid = id(entry.provider)
    with _provider_refcounts_lock:
        if _provider_refcounts.get(pid, 0) > 0:
            return "skip", None
        if pid in _closing_waiters:
            if waiter_loop is None or waiter_loop.is_closed():
                return "skip", None
            wait_fut: asyncio.Future[None] = waiter_loop.create_future()
            _closing_waiters[pid].append((waiter_loop, wait_fut))
            return "wait", wait_fut
        if _pending_close_tokens.get(pid) is not entry.token:
            return "skip", None
        _pending_close_tokens.pop(pid, None)
        _closing_waiters[pid] = []
        return "claim", None


def _discard_close_waiter(provider: Any, wait_fut: asyncio.Future[None]) -> None:
    pid = id(provider)
    with _provider_refcounts_lock:
        waiters = _closing_waiters.get(pid)
        if not waiters:
            return
        _closing_waiters[pid] = [(lp, f) for lp, f in waiters if f is not wait_fut]


def _signal_close_waiter(waiter_loop: asyncio.AbstractEventLoop, wait_fut: asyncio.Future[None]) -> None:
    def _resolve() -> None:
        if not wait_fut.done():
            wait_fut.set_result(None)

    with suppress(RuntimeError):
        if not waiter_loop.is_closed():
            waiter_loop.call_soon_threadsafe(_resolve)


def _finish_target_close(provider: Any) -> None:
    pid = id(provider)
    with _provider_refcounts_lock:
        waiters = _closing_waiters.pop(pid, [])
    for waiter_loop, wait_fut in waiters:
        _signal_close_waiter(waiter_loop, wait_fut)


def _requeue_cancelled_target(
    entry: PendingCloseTarget,
    pending_targets: list[PendingCloseTarget] | None,
) -> None:
    if pending_targets is None:
        return
    pid = id(entry.provider)
    with _provider_refcounts_lock:
        try:
            idx = pending_targets.index(entry)
        except ValueError:
            return
        if _provider_refcounts.get(pid, 0) == 0 and pid not in _pending_close_tokens:
            requeued = _maybe_new_close_target(pid, entry.provider)
            if requeued is not None:
                pending_targets[idx] = requeued
                return
        pending_targets.pop(idx)


def _remove_pending_target(entry: PendingCloseTarget, pending_targets: list[PendingCloseTarget] | None) -> None:
    if pending_targets is not None:
        with suppress(ValueError):
            pending_targets.remove(entry)


def _increment_provider_ref(pid: int) -> None:
    _provider_refcounts[pid] = _provider_refcounts.get(pid, 0) + 1
    _pending_close_tokens.pop(pid, None)


def _decrement_provider_ref(pid: int, provider: Any) -> PendingCloseTarget | None:
    remaining = _provider_refcounts.get(pid, 0) - 1
    if remaining > 0:
        _provider_refcounts[pid] = remaining
        return None
    _provider_refcounts.pop(pid, None)
    return _maybe_new_close_target(pid, provider)


def register_provider_refs(providers: list[Any]) -> ProviderRefState:
    """Increment reference counts for *providers* and return tracked state."""
    ids = [id(p) for p in providers]
    with _provider_refcounts_lock:
        for pid in ids:
            _increment_provider_ref(pid)
    return ProviderRefState(ids=ids, providers=providers, released=False, loop_ref=current_loop_ref())


def sync_provider_refs(state: ProviderRefState, providers: list[Any]) -> list[PendingCloseTarget]:
    """Reconcile *state* and return replaced closable providers whose refcount reached zero."""
    new_ids = [id(p) for p in providers]
    with _provider_refcounts_lock:
        if state.released or state.ids == new_ids:
            return []
        old_by_id = dict(zip(state.ids, state.providers, strict=True))
        new_set = set(new_ids)
        dropped = [
            entry
            for pid in set(state.ids) - new_set
            if (entry := _decrement_provider_ref(pid, old_by_id[pid])) is not None
        ]
        for pid in new_set - set(state.ids):
            _increment_provider_ref(pid)
        state.ids = new_ids
        state.providers = providers
        return dropped


def release_provider_refs(state: ProviderRefState) -> list[PendingCloseTarget]:
    """Decrement reference counts and return closable providers whose count reached zero."""
    with _provider_refcounts_lock:
        if state.released:
            return []
        state.released = True
        to_close = [
            entry
            for pid, provider in zip(state.ids, state.providers, strict=True)
            if (entry := _decrement_provider_ref(pid, provider)) is not None
        ]
        state.providers = []
        return to_close


async def _acquire_claim_or_wait(entry: PendingCloseTarget) -> bool:
    running_loop = asyncio.get_running_loop()
    while True:
        status, wait_fut = _try_claim_target(entry, running_loop)
        if status == "claim":
            return True
        if status == "skip" or wait_fut is None:
            return False
        try:
            await wait_fut
        except asyncio.CancelledError:
            _discard_close_waiter(entry.provider, wait_fut)
            raise


async def _close_single_claimed_target(
    entry: PendingCloseTarget,
    aclose_fn: Any,
    pending_targets: list[PendingCloseTarget] | None,
) -> None:
    try:
        result = aclose_fn()
        if inspect.isawaitable(result):
            await result
    except asyncio.CancelledError:
        _requeue_cancelled_target(entry, pending_targets)
        raise
    except Exception as exc:
        logger.warning("Error closing model provider %s: %s", type(entry.provider).__name__, exc)
    finally:
        _finish_target_close(entry.provider)


async def close_provider_targets(
    targets: list[PendingCloseTarget],
    pending_targets: list[PendingCloseTarget] | None = None,
) -> None:
    """Await ``aclose()`` on unreferenced *targets*, skipping stale or re-acquired transitions."""
    for entry in targets:
        if pending_targets is not None and entry not in pending_targets:
            continue
        aclose_fn = getattr(entry.provider, "aclose", None)
        if not callable(aclose_fn) or not await _acquire_claim_or_wait(entry):
            _remove_pending_target(entry, pending_targets)
            continue
        await _close_single_claimed_target(entry, aclose_fn, pending_targets)
        _remove_pending_target(entry, pending_targets)


async def close_engine_provider_refs(
    state: ProviderRefState,
    current_providers: list[Any],
    finalizer: weakref.finalize | None = None,
) -> bool:
    """Close replaced and released providers for *state*, detaching *finalizer* once clear."""
    dropped = sync_provider_refs(state, current_providers)
    released = release_provider_refs(state)
    if dropped or released:
        state.pending_targets.extend(dropped)
        state.pending_targets.extend(released)
    while state.pending_targets:
        await close_provider_targets(list(state.pending_targets), state.pending_targets)
    all_closed = not state.pending_targets
    if all_closed and finalizer is not None:
        finalizer.detach()
    return all_closed


def _close_sync_targets(targets: list[PendingCloseTarget]) -> None:
    try:
        for entry in targets:
            aclose_fn = getattr(entry.provider, "aclose", None)
            if not callable(aclose_fn) or inspect.iscoroutinefunction(aclose_fn):
                continue
            status, _ = _try_claim_target(entry, None)
            if status != "claim":
                continue
            try:
                result = aclose_fn()
                if inspect.iscoroutine(result):
                    result.close()
            except Exception as exc:
                logger.warning("Error closing model provider %s: %s", type(entry.provider).__name__, exc)
            finally:
                _finish_target_close(entry.provider)
    finally:
        _release_unclaimed_tokens(targets)


def _track_task(task: asyncio.Task[Any], targets: list[PendingCloseTarget]) -> None:
    with _pending_close_lock:
        _pending_close_tasks.add(task)
    task.add_done_callback(_on_pending_done(_pending_close_tasks, "task", targets))


def _track_future(fut: concurrent.futures.Future[Any], targets: list[PendingCloseTarget]) -> None:
    with _pending_close_lock:
        _pending_close_futures.add(fut)
    fut.add_done_callback(_on_pending_done(_pending_close_futures, "future", targets))


def _on_pending_done(bucket: set[Any], kind: str, targets: list[PendingCloseTarget]) -> Any:
    def _callback(done: Any) -> None:
        with _pending_close_lock:
            bucket.discard(done)
        _release_unclaimed_tokens(targets)
        if not done.cancelled():
            exc = done.exception()
            if exc is not None:
                logger.warning("Error in provider finalizer %s: %s", kind, exc)

    return _callback


def _is_usable_running_loop(loop: asyncio.AbstractEventLoop | None) -> bool:
    return loop is not None and loop.is_running() and not loop.is_closed()


def _schedule_on_running_loop(
    closable: list[PendingCloseTarget],
    owner_loop: asyncio.AbstractEventLoop | None,
    running_loop: asyncio.AbstractEventLoop | None,
) -> bool:
    target_loop = owner_loop if _is_usable_running_loop(owner_loop) else None
    if target_loop is None and _is_usable_running_loop(running_loop):
        target_loop = running_loop
    if target_loop is None:
        return False

    coro = close_provider_targets(closable)
    try:
        if running_loop is target_loop:
            _track_task(target_loop.create_task(coro), closable)
        else:
            _track_future(asyncio.run_coroutine_threadsafe(coro, target_loop), closable)
    except RuntimeError:
        coro.close()
        return False
    return True


def _close_with_ephemeral_or_idle_loop(
    closable: list[PendingCloseTarget],
    owner_loop: asyncio.AbstractEventLoop | None,
) -> None:
    try:
        if owner_loop is not None and not owner_loop.is_closed():
            owner_loop.run_until_complete(close_provider_targets(closable))
            return
        asyncio.run(close_provider_targets(closable))
    except Exception as exc:
        logger.warning("Error closing model providers during GC: %s", exc)
    finally:
        _release_unclaimed_tokens(closable)


def schedule_or_close_provider_targets(
    targets: list[PendingCloseTarget],
    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop] | None,
) -> None:
    """Close *targets* synchronously or on an event loop, skipping stale or re-acquired transitions."""
    closable = [entry for entry in targets if callable(getattr(entry.provider, "aclose", None))]
    if not closable:
        return
    if sys.is_finalizing():
        _close_sync_targets(closable)
        return

    owner_loop = loop_ref() if loop_ref is not None else None
    running_loop = get_running_loop_or_none()
    if _schedule_on_running_loop(closable, owner_loop, running_loop):
        return
    _close_with_ephemeral_or_idle_loop(closable, owner_loop)


_CROSS_LOOP_CLOSE_TIMEOUT = 5.0


def _consume_future_exception(fut: asyncio.Future[Any]) -> None:
    if not fut.cancelled():
        with suppress(BaseException):
            fut.exception()


def _mark_pool_closed(pool: Any) -> None:
    with suppress(TypeError):
        _closed_pools.add(pool)


def _is_pool_closed(pool: Any) -> bool:
    try:
        return pool in _closed_pools
    except TypeError:
        return False


async def _force_close_pool(pool: Any) -> None:
    from ._oracle_indb_perf import _close_pool_safely

    await _close_pool_safely(pool, force=True)
    _mark_pool_closed(pool)


def _run_ephemeral_force_close(pool: Any) -> None:
    with suppress(Exception):
        asyncio.run(_force_close_pool(pool))


def _dispatch_force_close(
    pool: Any,
    caller_loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop] | None,
) -> None:
    caller_loop = caller_loop_ref() if caller_loop_ref is not None else None
    if _is_usable_running_loop(caller_loop) and caller_loop is not None:
        with suppress(RuntimeError):
            caller_loop.call_soon_threadsafe(lambda: _track_task(caller_loop.create_task(_force_close_pool(pool)), []))
            return
    threading.Thread(target=_run_ephemeral_force_close, args=(pool,), daemon=True).start()


@dataclass
class _CrossLoopCloseClaim:
    """Coordinates owner-loop vs timeout-fallback pool closing without duplicate closes."""

    pool: Any
    force: bool
    caller_loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    started_on_owner: bool = False
    fallback_claimed: bool = False
    completed_on_owner: bool = False
    fut: concurrent.futures.Future[Any] | None = None

    def begin_owner(self) -> bool:
        with self.lock:
            if self.fallback_claimed:
                return False
            self.started_on_owner = True
            return True

    def _mark_fallback_locked(self) -> bool:
        if self.fallback_claimed or self.completed_on_owner:
            return False
        self.fallback_claimed = True
        return True

    def claim_on_timeout(self) -> bool:
        with self.lock:
            if self.started_on_owner:
                return False
            return self._mark_fallback_locked()

    def claim_on_cancel(self) -> bool:
        with self.lock:
            return self._mark_fallback_locked()

    def on_owner_future_done(self, done_fut: concurrent.futures.Future[Any]) -> None:
        try:
            if done_fut.cancelled() and self.claim_on_cancel():
                _dispatch_force_close(self.pool, self.caller_loop_ref)
        finally:
            with _inflight_pool_closes_lock:
                if _inflight_pool_closes.get(id(self.pool)) is self:
                    _inflight_pool_closes.pop(id(self.pool), None)

    async def run_on_owner(self) -> None:
        from ._oracle_indb_perf import _close_pool_safely

        if not self.begin_owner():
            return
        await _close_pool_safely(self.pool, force=self.force)
        self.completed_on_owner = True
        _mark_pool_closed(self.pool)

    async def fallback_if_needed(
        self,
        owner_loop: asyncio.AbstractEventLoop,
        fut: concurrent.futures.Future[Any],
        *,
        on_owner_cancel: bool = False,
    ) -> None:
        if on_owner_cancel:
            if self.claim_on_cancel():
                await _force_close_pool(self.pool)
            return
        if self.claim_on_timeout():
            fut.cancel()
            await _force_close_pool(self.pool)
        elif _loop_unusable(owner_loop) and self.claim_on_cancel():
            fut.cancel()
            await _force_close_pool(self.pool)


def _loop_unusable(loop: asyncio.AbstractEventLoop) -> bool:
    return not loop.is_running() or loop.is_closed()


def _is_external_cancel() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


def _get_or_submit_cross_loop_close(
    owner_loop: asyncio.AbstractEventLoop,
    pool: Any,
    *,
    force: bool,
) -> tuple[_CrossLoopCloseClaim, concurrent.futures.Future[Any]] | None:
    pid = id(pool)
    with _inflight_pool_closes_lock:
        existing = _inflight_pool_closes.get(pid)
        if existing is not None and existing.fut is not None:
            return existing, existing.fut
        claim = _CrossLoopCloseClaim(pool=pool, force=force, caller_loop_ref=current_loop_ref())
        coro = claim.run_on_owner()
        try:
            fut = asyncio.run_coroutine_threadsafe(coro, owner_loop)
        except RuntimeError:
            coro.close()
            return None
        claim.fut = fut
        _inflight_pool_closes[pid] = claim
    fut.add_done_callback(claim.on_owner_future_done)
    return claim, fut


async def _close_pool_on_owner_loop(
    owner_loop: asyncio.AbstractEventLoop,
    pool: Any,
    *,
    force: bool,
) -> None:
    if _is_pool_closed(pool):
        return
    if _loop_unusable(owner_loop):
        await _force_close_pool(pool)
        return

    submitted = _get_or_submit_cross_loop_close(owner_loop, pool, force=force)
    if submitted is None:
        await _force_close_pool(pool)
        return
    claim, fut = submitted

    wrapped = asyncio.wrap_future(fut)
    wrapped.add_done_callback(_consume_future_exception)
    try:
        await asyncio.wait_for(asyncio.shield(wrapped), timeout=_CROSS_LOOP_CLOSE_TIMEOUT)
    except TimeoutError:
        await claim.fallback_if_needed(owner_loop, fut)
    except asyncio.CancelledError:
        if _is_external_cancel():
            raise
        await claim.fallback_if_needed(owner_loop, fut, on_owner_cancel=True)


def _collect_client_pending_pools(
    client: Any,
    running_loop: asyncio.AbstractEventLoop,
) -> list[tuple[asyncio.AbstractEventLoop, Any]]:
    from ._oracle_indb_perf import _pop_loop_pool

    pending_pools: list[tuple[asyncio.AbstractEventLoop, Any]] | None = getattr(client, "_pending_close_pools", None)
    if pending_pools is None:
        pending_pools = []
        client._pending_close_pools = pending_pools

    pool_loops = client._pool_loops
    pool_cache_key = client._pool_cache_key
    tracked = [running_loop, *(lp for lp in list(pool_loops) if lp is not running_loop)]
    for tracked_loop in tracked:
        pool_loops.discard(tracked_loop)
        popped = _pop_loop_pool(tracked_loop, pool_cache_key, client)
        if popped is not None:
            pending_pools.append((tracked_loop, popped))
    return pending_pools


async def close_oracle_client_loop_pools(
    running_loop: asyncio.AbstractEventLoop,
    client: Any,
    *,
    force: bool = False,
) -> None:
    """Close *client*'s pool on *running_loop* and any other tracked loops."""
    from ._oracle_indb_perf import _close_pool_safely

    pending_pools = _collect_client_pending_pools(client, running_loop)
    for owner_loop, pool in list(pending_pools):
        if owner_loop is running_loop:
            await _close_pool_safely(pool, force=force)
        else:
            await _close_pool_on_owner_loop(owner_loop, pool, force=force)
        with suppress(ValueError):
            pending_pools.remove((owner_loop, pool))


def finalize_provider_refs(state: ProviderRefState) -> None:
    """Release refcounts on GC, unregister engine span recorders, and close unreferenced providers."""
    if state.span_recorder_refs:
        from ..tracing import unregister_span_recorder

        for recorder_ref in state.span_recorder_refs:
            recorder = recorder_ref()
            if recorder is not None:
                unregister_span_recorder(recorder)
        state.span_recorder_refs = ()

    pending = list(state.pending_targets)
    state.pending_targets.clear()
    targets = [*pending, *release_provider_refs(state)]
    schedule_or_close_provider_targets(targets, state.loop_ref)
