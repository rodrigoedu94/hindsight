"""Append transaction workflow, goal-based inheritance, and polling for live sessions."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..db_utils import acquire_with_retry
from . import watch as W
from ._messages import (
    INHERIT_MIN_GOAL_CHARS,
    _events_of,
    _settings_of,
    _thoughts_after,
    _turn_of,
    apply_feedback,
    passed_moment_records,
)
from ._store import (
    AppendRowUpdate,
    SessionInsert,
    SessionKey,
    insert_session_row,
    load_inherited_runs,
    load_thoughts,
    load_thoughts_numbered,
    lock_session_for_append,
    poll_select_sql,
    save_thoughts,
    update_acked_thought,
    update_session_after_append,
)
from .models import (
    MomentRecord,
    SessionAppendRequest,
    SessionAppendResponse,
    SessionMessage,
    SessionSettings,
    SessionThought,
    SessionTurn,
    ThoughtFeedback,
    ThoughtLog,
)
from .saving import lit_pair, mark_delivered, merge_turn_feedback, read_watcher_steps, session_insert_ids
from .turns import TurnStore


@dataclass
class Appended:
    """What an append's transaction leaves for the work after its commit."""

    settings: SessionSettings
    state: W.WatchState
    last_seq: int
    saved_seq: int
    turns_since_save: int
    out: list[SessionThought]
    checking: bool


@dataclass(frozen=True)
class AppendTxInput:
    """Request and defaults passed into the append write transaction."""

    request: SessionAppendRequest
    defaults: SessionSettings


@dataclass(frozen=True)
class AppendHooks:
    """Collaborators invoked by the append transaction without coupling to SessionService."""

    turns: TurnStore
    now: Callable[[], datetime]
    is_checking: Callable[[bool, datetime | None], bool]
    inherit: Callable[[Any, SessionKey, SessionSettings, W.WatchState], Awaitable[None]]
    record: Callable[[Any, SessionKey, list[MomentRecord]], Awaitable[None]]


@dataclass
class _IngestBatch:
    fresh_count: int
    last_seq: int
    turns: list[SessionTurn]
    feedback: dict[int, ThoughtFeedback]
    passed: list[W.Passed]


@dataclass(frozen=True)
class _TurnEndInput:
    request: SessionAppendRequest
    settings: SessionSettings
    last_seq: int
    last_turn_end: str | None
    turns_since_save: int
    at: datetime


def is_empty_poll(request: SessionAppendRequest) -> bool:
    if request.messages or request.turn_end:
        return False
    return request.session is None and request.state is None


def should_inherit(settings: SessionSettings, state: W.WatchState) -> bool:
    if not settings.thoughts or state.inherited:
        return False
    return len(state.goal) >= INHERIT_MIN_GOAL_CHARS


def _merge_kept(existing: list[int], added: list[int]) -> list[int]:
    return list(dict.fromkeys(existing + added))[-W.SET_ASIDE_KEPT :]


def _row_numbers(conn: Any, row: Any, column: str, *, unused_only: bool) -> list[int]:
    if unused_only:
        used_count = int(row["used"] or 0)
        if used_count:
            return []
    return list(conn.parse_json(row[column]) or [])


def _collect_inherited(conn: Any, rows: list[Any], column: str, *, unused_only: bool) -> list[int]:
    collected: list[int] = []
    for row in rows:
        collected.extend(_row_numbers(conn, row, column, unused_only=unused_only))
    return collected


async def inherit_set_aside(conn: Any, key: SessionKey, settings: SessionSettings, state: W.WatchState) -> None:
    """Inherit set-aside and outdated thoughts from earlier runs of the same recurring goal."""
    if not should_inherit(settings, state):
        return
    state.inherited = True
    earlier = await load_inherited_runs(conn, key, state.goal)
    taken = _collect_inherited(conn, earlier, "set_aside", unused_only=True)
    state.set_aside = _merge_kept(state.set_aside, taken)
    wrong = _collect_inherited(conn, earlier, "found_wrong", unused_only=False)
    state.found_wrong = _merge_kept(state.found_wrong, wrong)
    state.set_aside = _merge_kept(state.set_aside, wrong)


def _filter_fresh(messages: list[SessionMessage], seen: set[str]) -> list[SessionMessage]:
    fresh: list[SessionMessage] = []
    for message in messages:
        if message.id not in seen:
            seen.add(message.id)
            fresh.append(message)
    return fresh


def _ingest_messages(
    fresh: list[SessionMessage], state: W.WatchState, settings: SessionSettings, cursor: tuple[int, datetime]
) -> _IngestBatch:
    from ._messages import thought_feedback

    last_seq, at = cursor
    feedback: dict[int, ThoughtFeedback] = {}
    passed: list[W.Passed] = []
    turns: list[SessionTurn] = []
    for message in fresh:
        if (turn := _turn_of(message, last_seq + 1, at)) is not None:
            last_seq += 1
            turns.append(turn)
            merge_turn_feedback(feedback, turn, thought_feedback)
        if settings.thoughts:
            passed += read_watcher_steps(_events_of(message), state, last_seq, at.isoformat())
    return _IngestBatch(fresh_count=len(fresh), last_seq=last_seq, turns=turns, feedback=feedback, passed=passed)


def _apply_client_state(settings: SessionSettings, request: SessionAppendRequest, state: W.WatchState) -> None:
    if not settings.thoughts or request.state is None:
        return
    if request.state.files is not None:
        W.read_files(state, request.state.files)
    if request.state.thought_query is not None:
        state.thought_query = request.state.thought_query


async def _ended_message_id(conn: Any, key: SessionKey, turns: TurnStore, info: _TurnEndInput) -> str | None:
    if info.request.messages:
        return info.request.messages[-1].id
    return (await turns.message_id_at(conn, key.bank_id, key.session_id, info.last_seq)) or info.last_turn_end


async def _apply_turn_end(
    conn: Any, key: SessionKey, turns: TurnStore, info: _TurnEndInput
) -> tuple[str | None, int, bool]:
    if not info.request.turn_end:
        return info.last_turn_end, info.turns_since_save, False
    ended = await _ended_message_id(conn, key, turns, info)
    if ended == info.last_turn_end:
        return info.last_turn_end, info.turns_since_save, False
    return ended, info.turns_since_save + 1, info.settings.thoughts


def _load_append_state(conn: Any, row: Any) -> tuple[W.WatchState, str, str]:
    state = W.WatchState.model_validate(conn.parse_json(row["watch_state"]) or {})
    state.request_file = row["request_file"] or ""
    return state, state.request_file, state.model_dump_json()


def _merge_metadata(conn: Any, row: Any, request: SessionAppendRequest) -> dict[str, Any]:
    opts = request.session
    stored = conn.parse_json(row["metadata"]) or {}
    incoming = opts.metadata if opts and opts.metadata else {}
    return {**stored, **incoming}


async def _apply_and_save_feedback(
    conn: Any, key: SessionKey, state: W.WatchState, verdicts_and_fb: tuple[dict[str, int], dict[int, ThoughtFeedback]]
) -> None:
    verdicts, feedback = verdicts_and_fb
    judged = await load_thoughts_numbered(conn, key.bank_id, list(feedback), key.session_id)
    apply_feedback(state, verdicts, judged, feedback)
    await save_thoughts(conn, key, judged)


async def _ensure_locked_row(conn: Any, key: SessionKey, payload: AppendTxInput) -> tuple[str, str, Any]:
    opts = payload.request.session
    lit_bank_id, lit_session_id, lit_document_id = await session_insert_ids(conn, key.bank_id, key.session_id, opts)
    metadata = opts.metadata if opts and opts.metadata else {}
    initial = SessionInsert(
        document_id=lit_document_id,
        settings_json=_settings_of(opts, None, payload.defaults).model_dump_json(),
        metadata_json=json.dumps(metadata),
    )
    await insert_session_row(conn, (lit_bank_id, lit_session_id, lit_document_id), initial)
    row = await lock_session_for_append(conn, lit_bank_id, lit_session_id)
    return lit_bank_id, lit_session_id, row


async def _deliver_waiting_thoughts(conn: Any, key: SessionKey, acked: int, at: datetime) -> list[SessionThought]:
    waiting = await load_thoughts(conn, key, after=acked)
    out = _thoughts_after(waiting, acked)
    await save_thoughts(conn, key, mark_delivered(waiting, at))
    return out


async def execute_append_tx(conn: Any, key: SessionKey, payload: AppendTxInput, hooks: AppendHooks) -> Appended:
    """Execute the locked session append transaction while preserving exact lock and SQL order."""
    request = payload.request
    lit_bank_id, lit_session_id, row = await _ensure_locked_row(conn, key, payload)
    settings = _settings_of(request.session, conn.parse_json(row["settings"]))
    metadata = _merge_metadata(conn, row, request)
    state, request_file, loaded_state = _load_append_state(conn, row)
    at = hooks.now()

    seen = await hooks.turns.stored_ids(conn, key.bank_id, key.session_id, [m.id for m in request.messages])
    batch = _ingest_messages(_filter_fresh(request.messages, seen), state, settings, (int(row["last_seq"]), at))
    await hooks.turns.append(
        conn, key.bank_id, key.session_id, batch.turns, index_tool_output=settings.index_tool_output
    )
    _apply_client_state(settings, request, state)

    end_info = _TurnEndInput(
        request=request,
        settings=settings,
        last_seq=batch.last_seq,
        last_turn_end=row["last_turn_end"],
        turns_since_save=int(row["turns_since_save"]),
        at=at,
    )
    last_turn_end, turns_since_save, end_step = await _apply_turn_end(conn, key, hooks.turns, end_info)
    if end_step:
        batch.passed += W.read_step(state, W.Step(kind="end"), seq=batch.last_seq, at=at.isoformat())

    verdicts: dict[str, int] = conn.parse_json(row["verdicts"]) or {}
    await _apply_and_save_feedback(conn, key, state, (verdicts, batch.feedback))
    await hooks.inherit(conn, key, settings, state)

    acked = max(int(row["acked_thought"]), request.acked_thought or 0)
    out = await _deliver_waiting_thoughts(conn, key, acked, at)

    state_json = state.model_dump_json()
    update = AppendRowUpdate(
        state_json=state_json,
        settings_json=settings.model_dump_json(),
        metadata_json=json.dumps(metadata),
        last_seq=batch.last_seq,
        state_changed=state_json != loaded_state,
        file_changed=state.request_file != request_file,
        fresh_count=batch.fresh_count,
        acked=acked,
        verdicts_json=json.dumps(verdicts),
        turns_since_save=turns_since_save,
        last_turn_end=last_turn_end,
        has_pending=state.pending is not None,
        request_file=state.request_file or None,
    )
    await update_session_after_append(conn, lit_bank_id, lit_session_id, update)
    if batch.passed:
        await hooks.record(conn, key, passed_moment_records(batch.passed, at))
    checking = settings.thoughts and hooks.is_checking(state.pending is not None, row["checking_since"])
    return Appended(
        settings=settings,
        state=state,
        last_seq=batch.last_seq,
        saved_seq=int(row["saved_seq"]),
        turns_since_save=turns_since_save,
        out=out,
        checking=checking,
    )


def _needs_poll_lock(acked: int, stored_acked: int, notes: list[ThoughtLog]) -> bool:
    if acked != stored_acked:
        return True
    return any(note.delivered_at is None for note in notes)


async def _commit_poll_delivery(
    conn: Any, key: SessionKey, query: str, ack_and_now: tuple[int | None, Callable[[], datetime]]
) -> tuple[Any, int, list[ThoughtLog]] | None:
    ack, now = ack_and_now
    lit_bank_id, lit_session_id = lit_pair(conn, key.bank_id, key.session_id)
    async with conn.transaction():
        row = await conn.fetchrow(query + " FOR UPDATE", lit_bank_id, lit_session_id)
        if row is None:
            return None
        acked = max(int(row["acked_thought"]), ack or 0)
        notes = await load_thoughts(conn, key, after=acked, lock=True)
        await save_thoughts(conn, key, mark_delivered(notes, now()))
        await update_acked_thought(conn, key, acked)
    return row, acked, notes


async def poll_session(
    backend: Any,
    key: SessionKey,
    ack: int | None,
    callbacks: tuple[Callable[[], datetime], Callable[[bool, datetime | None], bool]],
) -> SessionAppendResponse:
    """Fetch unacknowledged thoughts without locking unless ack moves or delivery must be marked."""
    now, is_checking = callbacks
    async with acquire_with_retry(backend) as conn:
        lit_bank_id, lit_session_id = lit_pair(conn, key.bank_id, key.session_id)
        query = poll_select_sql(conn)
        row = await conn.fetchrow(query, lit_bank_id, lit_session_id)
        if row is None:
            return SessionAppendResponse(thoughts=[], checking=False)
        acked = max(int(row["acked_thought"]), ack or 0)
        notes = await load_thoughts(conn, key, after=acked)
        if _needs_poll_lock(acked, int(row["acked_thought"]), notes):
            committed = await _commit_poll_delivery(conn, key, query, (ack, now))
            if committed is None:
                return SessionAppendResponse(thoughts=[], checking=False)
            row, acked, notes = committed
        settings = _settings_of(None, conn.parse_json(row["settings"]))
        pending = conn.parse_json(row["pending"]) is not None
        return SessionAppendResponse(
            thoughts=_thoughts_after(notes, acked),
            checking=settings.thoughts and is_checking(pending, row["checking_since"]),
        )
