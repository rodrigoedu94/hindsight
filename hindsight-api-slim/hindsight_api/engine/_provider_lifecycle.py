"""Reference-counted lifecycle and GC-safe shutdown for MemoryEngine model providers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import logging
import sys
import threading
import weakref
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_provider_refcounts_lock = threading.Lock()
_provider_refcounts: dict[int, int] = {}
_pending_close_tokens: dict[int, object] = {}
_closing_provider_ids: set[int] = set()
_pending_close_lock = threading.Lock()
_pending_close_tasks: set[asyncio.Task[Any]] = set()
_pending_close_futures: set[concurrent.futures.Future[Any]] = set()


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


def _claim_target_for_close(entry: PendingCloseTarget) -> bool:
    pid = id(entry.provider)
    with _provider_refcounts_lock:
        if _provider_refcounts.get(pid, 0) > 0 or pid in _closing_provider_ids:
            return False
        if _pending_close_tokens.get(pid) is not entry.token:
            return False
        _pending_close_tokens.pop(pid, None)
        _closing_provider_ids.add(pid)
        return True


def _finish_target_close(provider: Any) -> None:
    pid = id(provider)
    with _provider_refcounts_lock:
        _closing_provider_ids.discard(pid)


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


async def close_provider_targets(targets: list[PendingCloseTarget]) -> None:
    """Await ``aclose()`` on unreferenced *targets*, skipping stale or re-acquired transitions."""
    for entry in targets:
        aclose_fn = getattr(entry.provider, "aclose", None)
        if not callable(aclose_fn) or not _claim_target_for_close(entry):
            continue
        try:
            result = aclose_fn()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            logger.warning("Error closing model provider %s: %s", type(entry.provider).__name__, exc)
        finally:
            _finish_target_close(entry.provider)


def _close_sync_targets(targets: list[PendingCloseTarget]) -> None:
    try:
        for entry in targets:
            aclose_fn = getattr(entry.provider, "aclose", None)
            if not callable(aclose_fn) or inspect.iscoroutinefunction(aclose_fn):
                continue
            if not _claim_target_for_close(entry):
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

    try:
        if running_loop is target_loop:
            _track_task(target_loop.create_task(close_provider_targets(closable)), closable)
        else:
            _track_future(asyncio.run_coroutine_threadsafe(close_provider_targets(closable), target_loop), closable)
    except RuntimeError:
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


async def _close_pool_on_owner_loop(
    owner_loop: asyncio.AbstractEventLoop,
    pool: Any,
    *,
    force: bool,
) -> None:
    from ._oracle_indb_perf import _close_pool_safely

    if owner_loop.is_running() and not owner_loop.is_closed():
        coro = _close_pool_safely(pool, force=force)
        try:
            fut = asyncio.run_coroutine_threadsafe(coro, owner_loop)
            try:
                await asyncio.wait_for(asyncio.wrap_future(fut), timeout=_CROSS_LOOP_CLOSE_TIMEOUT)
                return
            except TimeoutError:
                fut.cancel()
        except RuntimeError:
            coro.close()
    await _close_pool_safely(pool, force=True)


async def close_oracle_client_loop_pools(
    running_loop: asyncio.AbstractEventLoop,
    client: Any,
    *,
    force: bool = False,
) -> None:
    """Close *client*'s pool on *running_loop* and any other tracked loops."""
    from ._oracle_indb_perf import _close_pool_safely, _pop_loop_pool

    pool_loops = client._pool_loops
    pool_cache_key = client._pool_cache_key
    pool_loops.discard(running_loop)
    pool = _pop_loop_pool(running_loop, pool_cache_key, client)
    if pool is not None:
        await _close_pool_safely(pool, force=force)
    for other_loop in [lp for lp in list(pool_loops) if lp is not running_loop]:
        pool_loops.discard(other_loop)
        stale_pool = _pop_loop_pool(other_loop, pool_cache_key, client)
        if stale_pool is not None:
            await _close_pool_on_owner_loop(other_loop, stale_pool, force=force)


def finalize_provider_refs(state: ProviderRefState) -> None:
    """Release refcounts on GC, unregister engine span recorders, and close unreferenced providers."""
    if state.span_recorder_refs:
        from ..tracing import unregister_span_recorder

        for recorder_ref in state.span_recorder_refs:
            recorder = recorder_ref()
            if recorder is not None:
                unregister_span_recorder(recorder)
        state.span_recorder_refs = ()

    schedule_or_close_provider_targets(release_provider_refs(state), state.loop_ref)
