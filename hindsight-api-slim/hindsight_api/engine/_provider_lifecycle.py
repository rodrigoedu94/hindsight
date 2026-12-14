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
_inflight_pool_closes: dict[int, _PoolCloseHandle] = {}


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


def _loop_unusable(loop: asyncio.AbstractEventLoop) -> bool:
    return not loop.is_running() or loop.is_closed()


def _discard_waiter_item(
    waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]],
    wait_fut: asyncio.Future[None],
) -> None:
    for idx, (_, fut) in enumerate(waiters):
        if fut is wait_fut:
            waiters.pop(idx)
            break


@dataclass
class _PoolCloseHandle:
    """Single-flight close coordinator for an Oracle connection pool across loops and retries."""

    pool: Any
    force: bool
    caller_loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    started_on_owner: bool = False
    fallback_claimed: bool = False
    completed: bool = False
    done: bool = False
    watchdog_started: bool = False
    fut: concurrent.futures.Future[Any] | None = None
    _done_event: threading.Event = field(default_factory=threading.Event)
    waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = field(default_factory=list)

    def begin_owner(self) -> bool:
        with self.lock:
            if self.fallback_claimed:
                return False
            self.started_on_owner = True
            return True

    def _mark_fallback_locked(self) -> bool:
        if self.fallback_claimed or self.completed:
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

    def finish(self, *, completed: bool) -> None:
        with _inflight_pool_closes_lock:
            if _inflight_pool_closes.get(id(self.pool)) is self:
                _inflight_pool_closes.pop(id(self.pool), None)
        with self.lock:
            self.completed = self.completed or completed
            self.done = True
            waiters = list(self.waiters)
            self.waiters.clear()
        self._done_event.set()
        for waiter_loop, wait_fut in waiters:
            _signal_close_waiter(waiter_loop, wait_fut)

    async def wait_async(
        self,
        timeout: float | None = None,
        owner_loop: asyncio.AbstractEventLoop | None = None,
    ) -> bool:
        waiter_loop = asyncio.get_running_loop()
        with self.lock:
            if self.done:
                return True
            wait_fut: asyncio.Future[None] = waiter_loop.create_future()
            self.waiters.append((waiter_loop, wait_fut))
        try:
            coro = asyncio.wait_for(wait_fut, timeout=timeout) if timeout is not None else wait_fut
            await coro
            return True
        except TimeoutError:
            with self.lock:
                _discard_waiter_item(self.waiters, wait_fut)
            return False
        except asyncio.CancelledError:
            with self.lock:
                _discard_waiter_item(self.waiters, wait_fut)
            if owner_loop is not None:
                self._ensure_watchdog(owner_loop)
            raise

    async def run_on_owner(self) -> None:
        from ._oracle_indb_perf import _close_pool_safely

        if self.begin_owner():
            await _close_pool_safely(self.pool, force=self.force)

    async def run_fallback_async(self) -> None:
        from ._oracle_indb_perf import _close_pool_safely

        ok = False
        try:
            await _close_pool_safely(self.pool, force=True)
            ok = True
        except Exception as exc:
            logger.warning("Error force-closing Oracle connection pool: %s", exc)
        finally:
            self.finish(completed=ok)

    def _run_fallback_ephemeral(self) -> None:
        try:
            asyncio.run(self.run_fallback_async())
        except Exception as exc:
            logger.warning("Error in ephemeral fallback pool close: %s", exc)
            self.finish(completed=False)

    def dispatch_fallback(self) -> None:
        threading.Thread(target=self._run_fallback_ephemeral, daemon=True).start()

    def _owner_loop_alive(self, loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop]) -> bool:
        lp = loop_ref()
        return lp is not None and not _loop_unusable(lp)

    def _watch_owner_loop(self, loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop]) -> None:
        while not self._done_event.wait(0.05) and self._owner_loop_alive(loop_ref):
            pass
        if self._done_event.is_set() or not self.claim_on_cancel():
            return
        if self.fut is not None:
            self.fut.cancel()
        self._run_fallback_ephemeral()

    def _ensure_watchdog(self, owner_loop: asyncio.AbstractEventLoop) -> None:
        with self.lock:
            if self.done or self.watchdog_started:
                return
            self.watchdog_started = True
        threading.Thread(target=self._watch_owner_loop, args=(weakref.ref(owner_loop),), daemon=True).start()

    @staticmethod
    def _read_future_exception(done_fut: concurrent.futures.Future[Any]) -> BaseException | None:
        with suppress(BaseException):
            return done_fut.exception()
        return None

    def _handle_failed_owner_future(self, exc: BaseException | None) -> None:
        if exc is not None:
            logger.warning("Error closing Oracle connection pool on owner loop: %s", exc)
        if self.claim_on_cancel():
            self.dispatch_fallback()

    def on_owner_future_done(self, done_fut: concurrent.futures.Future[Any]) -> None:
        if done_fut.cancelled():
            self._handle_failed_owner_future(None)
            return
        exc = self._read_future_exception(done_fut)
        if exc is not None:
            self._handle_failed_owner_future(exc)
            return
        self.finish(completed=True)

    def _should_force_close_now(self, owner_loop: asyncio.AbstractEventLoop) -> bool:
        if self.claim_on_timeout():
            return True
        if _loop_unusable(owner_loop):
            return self.claim_on_cancel()
        return False

    async def handle_timeout(self, owner_loop: asyncio.AbstractEventLoop) -> bool:
        if self._should_force_close_now(owner_loop):
            if self.fut is not None:
                self.fut.cancel()
            await self.run_fallback_async()
            return self.completed
        self._ensure_watchdog(owner_loop)
        return True

    def is_resolved_or_watched(self) -> bool:
        return self.completed or self.watchdog_started


def _register_pool_handle(client: Any, pool: Any, handle: _PoolCloseHandle) -> None:
    _inflight_pool_closes[id(pool)] = handle
    if client is None:
        return
    handles: dict[int, _PoolCloseHandle] | None = getattr(client, "_pool_close_handles", None)
    if handles is None:
        handles = {}
        client._pool_close_handles = handles
    handles[id(pool)] = handle


def _get_existing_pool_handle(client: Any, pool: Any) -> _PoolCloseHandle | None:
    pid = id(pool)
    with _inflight_pool_closes_lock:
        active = _inflight_pool_closes.get(pid)
    if active is not None:
        return active
    if client is None:
        return None
    handles: dict[int, _PoolCloseHandle] | None = getattr(client, "_pool_close_handles", None)
    return handles.get(pid) if handles is not None else None


async def _await_existing_pool_handle(
    handle: _PoolCloseHandle,
    owner_loop: asyncio.AbstractEventLoop | None,
    *,
    timeout: float | None,
) -> bool:
    if handle.completed:
        return True
    if handle.done:
        return False
    finished = await handle.wait_async(timeout=timeout, owner_loop=owner_loop)
    if not finished and owner_loop is not None:
        await handle.handle_timeout(owner_loop)
        return handle.is_resolved_or_watched()
    return handle.completed


async def _close_pool_with_escalation(pool: Any, *, force: bool) -> bool:
    from ._oracle_indb_perf import _close_pool_safely

    try:
        await _close_pool_safely(pool, force=force)
        return True
    except Exception as exc:
        logger.warning("Error closing Oracle connection pool on current loop: %s", exc)
        if force:
            return False
    try:
        await _close_pool_safely(pool, force=True)
        return True
    except Exception as exc:
        logger.warning("Error force-closing Oracle connection pool on current loop: %s", exc)
        return False


async def _close_pool_same_loop(
    pool: Any,
    *,
    force: bool,
    client: Any = None,
) -> bool:
    existing_handle = _get_existing_pool_handle(client, pool)
    if existing_handle is not None and await _await_existing_pool_handle(existing_handle, None, timeout=None):
        return True

    handle = _PoolCloseHandle(pool=pool, force=force, caller_loop_ref=current_loop_ref())
    with _inflight_pool_closes_lock:
        _register_pool_handle(client, pool, handle)
    completed = False
    try:
        completed = await _close_pool_with_escalation(pool, force=force)
    finally:
        handle.finish(completed=completed)
    return completed


def _submit_owner_loop_handle(
    owner_loop: asyncio.AbstractEventLoop,
    pool: Any,
    handle: _PoolCloseHandle,
    client: Any,
) -> concurrent.futures.Future[Any] | None:
    coro = handle.run_on_owner()
    with _inflight_pool_closes_lock:
        try:
            fut = asyncio.run_coroutine_threadsafe(coro, owner_loop)
        except RuntimeError:
            coro.close()
            _register_pool_handle(client, pool, handle)
            return None
        handle.fut = fut
        _register_pool_handle(client, pool, handle)
    return fut


async def _close_pool_on_owner_loop(
    owner_loop: asyncio.AbstractEventLoop,
    pool: Any,
    *,
    force: bool,
    client: Any = None,
) -> bool:
    existing_handle = _get_existing_pool_handle(client, pool)
    if existing_handle is not None and await _await_existing_pool_handle(
        existing_handle, owner_loop, timeout=_CROSS_LOOP_CLOSE_TIMEOUT
    ):
        return True

    handle = _PoolCloseHandle(pool=pool, force=force, caller_loop_ref=current_loop_ref())
    if _loop_unusable(owner_loop):
        with _inflight_pool_closes_lock:
            _register_pool_handle(client, pool, handle)
        await handle.run_fallback_async()
        return handle.completed

    fut = _submit_owner_loop_handle(owner_loop, pool, handle, client)
    if fut is None:
        await handle.run_fallback_async()
        return handle.completed

    fut.add_done_callback(handle.on_owner_future_done)
    if not await handle.wait_async(timeout=_CROSS_LOOP_CLOSE_TIMEOUT, owner_loop=owner_loop):
        return await handle.handle_timeout(owner_loop)
    return handle.completed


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


def _clear_client_pool_record(
    client: Any,
    pending_pools: list[tuple[asyncio.AbstractEventLoop, Any]],
    owner_loop: asyncio.AbstractEventLoop,
    pool: Any,
) -> None:
    with suppress(ValueError):
        pending_pools.remove((owner_loop, pool))
    handles: dict[int, _PoolCloseHandle] | None = getattr(client, "_pool_close_handles", None)
    if handles is not None:
        handles.pop(id(pool), None)


async def close_oracle_client_loop_pools(
    running_loop: asyncio.AbstractEventLoop,
    client: Any,
    *,
    force: bool = False,
) -> None:
    """Close *client*'s pool on *running_loop* and any other tracked loops."""
    pending_pools = _collect_client_pending_pools(client, running_loop)
    for owner_loop, pool in list(pending_pools):
        if owner_loop is running_loop:
            closed = await _close_pool_same_loop(pool, force=force, client=client)
        else:
            closed = await _close_pool_on_owner_loop(owner_loop, pool, force=force, client=client)
        if closed:
            _clear_client_pool_record(client, pending_pools, owner_loop, pool)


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
