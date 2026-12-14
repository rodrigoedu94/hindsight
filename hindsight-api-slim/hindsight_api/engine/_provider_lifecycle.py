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
_scheduled_close_ids: set[int] = set()
_closing_provider_ids: set[int] = set()
_pending_close_lock = threading.Lock()
_pending_close_tasks: set[asyncio.Task[Any]] = set()
_pending_close_futures: set[concurrent.futures.Future[Any]] = set()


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


def _reserve_scheduled_close(targets: list[Any]) -> list[Any]:
    claimed: list[Any] = []
    with _provider_refcounts_lock:
        for target in targets:
            pid = id(target)
            if _provider_refcounts.get(pid, 0) > 0:
                continue
            if pid in _scheduled_close_ids or pid in _closing_provider_ids:
                continue
            _scheduled_close_ids.add(pid)
            claimed.append(target)
    return claimed


def _claim_target_for_close(target: Any) -> bool:
    pid = id(target)
    with _provider_refcounts_lock:
        _scheduled_close_ids.discard(pid)
        if _provider_refcounts.get(pid, 0) > 0 or pid in _closing_provider_ids:
            return False
        _closing_provider_ids.add(pid)
        return True


def _finish_target_close(target: Any) -> None:
    pid = id(target)
    with _provider_refcounts_lock:
        _closing_provider_ids.discard(pid)


def register_provider_refs(providers: list[Any]) -> ProviderRefState:
    """Increment reference counts for *providers* and return tracked state."""
    ids = [id(p) for p in providers]
    with _provider_refcounts_lock:
        for pid in ids:
            _provider_refcounts[pid] = _provider_refcounts.get(pid, 0) + 1
    return ProviderRefState(ids=ids, providers=providers, released=False, loop_ref=current_loop_ref())


def sync_provider_refs(state: ProviderRefState, providers: list[Any]) -> list[Any]:
    """Reconcile *state* and return replaced providers whose refcount reached zero."""
    new_ids = [id(p) for p in providers]
    with _provider_refcounts_lock:
        if state.released or state.ids == new_ids:
            return []
        old_by_id = dict(zip(state.ids, state.providers, strict=True))
        new_set = set(new_ids)
        dropped: list[Any] = []
        for pid in set(state.ids) - new_set:
            remaining = _provider_refcounts.get(pid, 0) - 1
            if remaining <= 0:
                _provider_refcounts.pop(pid, None)
                dropped.append(old_by_id[pid])
            else:
                _provider_refcounts[pid] = remaining
        for pid in new_set - set(state.ids):
            _provider_refcounts[pid] = _provider_refcounts.get(pid, 0) + 1
        state.ids = new_ids
        state.providers = providers
        return dropped


def release_provider_refs(state: ProviderRefState) -> list[Any]:
    """Decrement reference counts and return providers whose count reached zero."""
    with _provider_refcounts_lock:
        if state.released:
            return []
        state.released = True
        to_close: list[Any] = []
        for pid, provider in zip(state.ids, state.providers, strict=True):
            remaining = _provider_refcounts.get(pid, 0) - 1
            if remaining <= 0:
                _provider_refcounts.pop(pid, None)
                to_close.append(provider)
            else:
                _provider_refcounts[pid] = remaining
        state.providers = []
        return to_close


async def close_provider_targets(targets: list[Any]) -> None:
    """Await ``aclose()`` on unreferenced *targets*, skipping any re-acquired or already-closing provider."""
    for target in targets:
        aclose_fn = getattr(target, "aclose", None)
        if not callable(aclose_fn) or not _claim_target_for_close(target):
            continue
        try:
            result = aclose_fn()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            logger.warning("Error closing model provider %s: %s", type(target).__name__, exc)
        finally:
            _finish_target_close(target)


def _close_sync_targets(targets: list[Any]) -> None:
    for target in targets:
        aclose_fn = getattr(target, "aclose", None)
        if not callable(aclose_fn) or inspect.iscoroutinefunction(aclose_fn):
            continue
        if not _claim_target_for_close(target):
            continue
        try:
            result = aclose_fn()
            if inspect.iscoroutine(result):
                result.close()
        except Exception as exc:
            logger.warning("Error closing model provider %s: %s", type(target).__name__, exc)
        finally:
            _finish_target_close(target)


def _track_task(task: asyncio.Task[Any]) -> None:
    with _pending_close_lock:
        _pending_close_tasks.add(task)
    task.add_done_callback(_on_pending_done(_pending_close_tasks, "task"))


def _track_future(fut: concurrent.futures.Future[Any]) -> None:
    with _pending_close_lock:
        _pending_close_futures.add(fut)
    fut.add_done_callback(_on_pending_done(_pending_close_futures, "future"))


def _on_pending_done(bucket: set[Any], kind: str) -> Any:
    def _callback(done: Any) -> None:
        with _pending_close_lock:
            bucket.discard(done)
        if not done.cancelled():
            exc = done.exception()
            if exc is not None:
                logger.warning("Error in provider finalizer %s: %s", kind, exc)

    return _callback


def _is_usable_running_loop(loop: asyncio.AbstractEventLoop | None) -> bool:
    return loop is not None and loop.is_running() and not loop.is_closed()


def _schedule_on_running_loop(
    closable: list[Any],
    owner_loop: asyncio.AbstractEventLoop | None,
    running_loop: asyncio.AbstractEventLoop | None,
) -> bool:
    target_loop = owner_loop if _is_usable_running_loop(owner_loop) else None
    if target_loop is None and _is_usable_running_loop(running_loop):
        target_loop = running_loop
    if target_loop is None:
        return False

    reserved = _reserve_scheduled_close(closable)
    if not reserved:
        return True
    if running_loop is target_loop:
        _track_task(target_loop.create_task(close_provider_targets(reserved)))
    else:
        _track_future(asyncio.run_coroutine_threadsafe(close_provider_targets(reserved), target_loop))
    return True


def _close_with_ephemeral_or_idle_loop(
    closable: list[Any],
    owner_loop: asyncio.AbstractEventLoop | None,
) -> None:
    try:
        if owner_loop is not None and not owner_loop.is_closed():
            owner_loop.run_until_complete(close_provider_targets(closable))
            return
        asyncio.run(close_provider_targets(closable))
    except Exception as exc:
        logger.warning("Error closing model providers during GC: %s", exc)


def schedule_or_close_provider_targets(
    targets: list[Any],
    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop] | None,
) -> None:
    """Close *targets* synchronously or on an event loop, skipping any re-referenced provider."""
    closable = [t for t in targets if callable(getattr(t, "aclose", None))]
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
