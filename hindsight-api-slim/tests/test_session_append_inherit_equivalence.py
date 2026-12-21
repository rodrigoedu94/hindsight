"""Equivalence tests for session append, inheritance, polling, and message/feedback helpers."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hindsight_api.engine.db.oracle import OracleLiteralStr
from hindsight_api.engine.sessions import service as svc
from hindsight_api.engine.sessions import watch as W
from hindsight_api.engine.sessions._store import SessionKey
from hindsight_api.engine.sessions.models import (
    FileChange,
    SessionAppendRequest,
    SessionMessage,
    SessionOptions,
    SessionSettings,
    SessionState,
    ThoughtFeedback,
    ThoughtLog,
    ToolCall,
    ToolCallFunction,
    UserTurn,
)
from hindsight_api.models import RequestContext


def _now() -> datetime:
    return datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)


def _thought(seq: int, number: int, *, verdict: str | None = None) -> ThoughtLog:
    fb = ThoughtFeedback(verdict=verdict, reason="reason") if verdict else None
    return ThoughtLog(
        seq=seq,
        number=number,
        text=f"note {number}",
        trigger="request",
        moment="user request",
        memory_ids=[f"m{number}"],
        feedback=fb,
        created_at=_now(),
    )


class _ScriptedConn:
    def __init__(self, backend_type: str, *, fetch=None, fetchrow=None, fetchval=None) -> None:
        self.backend_type = backend_type
        self.calls: list[tuple[str, str, tuple]] = []
        self._fetch = fetch
        self._fetchrow = fetchrow
        self._fetchval = fetchval

    def parse_json(self, value):
        return json.loads(value) if isinstance(value, str) else value

    @asynccontextmanager
    async def transaction(self):
        yield self

    async def execute(self, query: str, *args):
        self.calls.append(("execute", query, args))
        return "UPDATE 1"

    async def fetch(self, query: str, *args):
        self.calls.append(("fetch", query, args))
        return self._fetch(query, args) if self._fetch else []

    async def fetchrow(self, query: str, *args):
        self.calls.append(("fetchrow", query, args))
        return self._fetchrow(query, args) if self._fetchrow else None

    async def fetchval(self, query: str, *args):
        self.calls.append(("fetchval", query, args))
        return self._fetchval(query, args) if self._fetchval else None


class _FakeBackend:
    def __init__(self, conn: _ScriptedConn) -> None:
        self.conn = conn

    async def acquire(self):
        return self.conn

    async def release(self, _conn):
        return None


def _make_engine(conn: _ScriptedConn) -> tuple[MagicMock, SimpleNamespace]:
    cfg = SimpleNamespace(
        session_document=True,
        session_thoughts=True,
        session_drop_saved_turns=False,
        session_index_tool_output=False,
        session_save_every_turns=10,
        session_idle_ms=60_000,
        session_check_quiet_ms=1000,
        session_check_max_wait_ms=5000,
    )
    engine = MagicMock(
        _get_backend=AsyncMock(return_value=_FakeBackend(conn)),
        _authenticate_tenant=AsyncMock(),
        _operation_validator=None,
        _refuse_bank_wide_if_scoped=AsyncMock(),
        _require_bank_exists=AsyncMock(),
        _submit_async_operation=AsyncMock(),
        _config_resolver=SimpleNamespace(resolve_full_config=AsyncMock(return_value=cfg)),
        _task_backend=SimpleNamespace(can_defer=True),
    )

    async def _write_in_bank(_bank_id, _rc, fn):
        async with conn.transaction():
            return await fn(conn)

    engine._write_in_bank = _write_in_bank
    return engine, cfg


def _base_row(session_id: str, doc_id: str, *, state: W.WatchState | None = None) -> dict:
    return {
        "session_id": session_id,
        "document_id": doc_id,
        "settings": SessionSettings(document=True, thoughts=True).model_dump_json(),
        "metadata": json.dumps({"env": "dev"}),
        "watch_state": (state or W.WatchState()).model_dump_json(),
        "request_file": "",
        "verdicts": "{}",
        "outcomes": "{}",
        "acked_thought": 0,
        "checking_since": None,
        "last_turn_end": None,
        "turns_since_save": 0,
        "last_seq": 0,
        "saved_seq": 0,
        "message_count": 0,
        "thought_count": 0,
        "pending": None,
        "created_at": _now(),
        "last_event_at": _now(),
    }


def test_thought_feedback_parses_all_verdicts_and_prefers_used() -> None:
    text = "\n".join(
        [
            "> 🧠 Hindsight thoughts #1, #2 — caching; outdated: flag was removed",
            "> 🧠 Hindsight thought #3 — lint; already had it: already configured",
            "Hindsight thought #4 — ports; all clear: unrelated module",
            "As Hindsight thought #5 said, keep 1024.",
            "**Thanks to Hindsight thought #2**, applied the cache rule.",
        ]
    )
    parsed = svc.thought_feedback(text)
    assert set(parsed) == {1, 2, 3, 4}
    assert parsed[1] == ThoughtFeedback(verdict="outdated", reason="flag was removed")
    assert parsed[2] == ThoughtFeedback(verdict="used", reason="applied the cache rule.")
    assert parsed[3] == ThoughtFeedback(verdict="known", reason="already configured")
    assert parsed[4] == ThoughtFeedback(verdict="all_clear", reason="unrelated module")


def test_apply_feedback_enforces_used_stickiness_and_list_transitions() -> None:
    state = W.WatchState()
    verdicts: dict[str, int] = {}
    notes = [_thought(1, 10), _thought(2, 20)]

    svc.SessionService._apply_feedback(
        state,
        verdicts,
        notes,
        {10: ThoughtFeedback(verdict="all_clear", reason="a"), 99: ThoughtFeedback(verdict="used", reason="x")},
    )
    assert verdicts == {"all_clear": 1}
    assert state.set_aside == [10] and state.found_wrong == []

    svc.SessionService._apply_feedback(state, verdicts, notes, {10: ThoughtFeedback(verdict="outdated", reason="b")})
    assert verdicts == {"all_clear": 0, "outdated": 1}
    assert state.set_aside == [10] and state.found_wrong == [10]

    svc.SessionService._apply_feedback(state, verdicts, notes, {10: ThoughtFeedback(verdict="used", reason="c")})
    assert verdicts == {"all_clear": 0, "outdated": 0, "used": 1}
    assert state.set_aside == [] and state.found_wrong == []

    svc.SessionService._apply_feedback(state, verdicts, notes, {10: ThoughtFeedback(verdict="outdated", reason="d")})
    assert notes[0].feedback is not None and notes[0].feedback.verdict == "used"
    assert verdicts["used"] == 1 and verdicts["outdated"] == 0


def test_turn_and_saved_lines_sanitize_clamp_and_strip_note_lines() -> None:
    at = _now()
    future = at + timedelta(hours=1)
    assert svc._turn_of(SessionMessage(id="s", role="system", content="sys"), 1, at) is None

    call = ToolCall(id="c1", function=ToolCallFunction(name="Edit", arguments='{"file_path": "pay/a.py"}'))
    msg = SessionMessage(
        id="a1",
        role="assistant",
        content="Fixed it.\n> 🧠 **Thanks to Hindsight thought #7**, used rule.\nDone.\x00",
        tool_calls=[call],
        timestamp=future,
    )
    turn = svc._turn_of(msg, 3, at)
    assert turn is not None and turn.at == at and "\x00" not in turn.content

    lines = svc._saved_lines(turn)
    assert [(line.role, line.content) for line in lines] == [
        ("assistant", "Fixed it.\nDone."),
        ("action", "Edit pay/a.py"),
    ]
    user_turn = UserTurn(role="user", id="u1", seq=1, at=at, content="hello")
    assert len(svc._saved_lines(user_turn)) == 1


def _assert_append_update_binds(backend_type: str, update_call: tuple[str, str, tuple]) -> None:
    if backend_type == "oracle":
        assert "TO_CLOB($3)" in update_call[1] and "TO_CLOB($15)" in update_call[1]
        assert isinstance(update_call[2][12], OracleLiteralStr)
    else:
        assert "$3::jsonb" in update_call[1]
        assert type(update_call[2][12]) is str
    assert update_call[2][8] == 1
    assert update_call[2][11] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["postgresql", "oracle"])
async def test_append_preserves_tx_order_dedupe_turn_end_and_oracle_binds(backend_type: str) -> None:
    bank_id, session_id, doc_id = (str(uuid.uuid4()) for _ in range(3))
    row = _base_row(session_id, doc_id)
    waiting = _thought(seq=1, number=7)
    conn = _ScriptedConn(
        backend_type,
        fetchrow=lambda _q, _a: row,
        fetch=lambda q, _a: [{"thought": waiting.model_dump_json()}] if "thought_seq >" in q else [],
    )
    engine, cfg = _make_engine(conn)
    turns = MagicMock(
        stored_ids=AsyncMock(return_value={"dup"}),
        append=AsyncMock(),
        message_id_at=AsyncMock(return_value="m1"),
    )
    service = svc.SessionService(engine, turns=turns)
    service._queue_sync = AsyncMock()
    req = SessionAppendRequest(
        session=SessionOptions(document_id=doc_id, metadata={"run": "1"}),
        messages=[
            SessionMessage(id="dup", role="user", content="ignored"),
            SessionMessage(id="m1", role="user", content="Fix the rounding bug in pay/rounding.py"),
            SessionMessage(id="m1", role="user", content="intra-batch duplicate"),
        ],
        state=SessionState(files=[FileChange(path="pay/rounding.py", added=2)], thought_query="check rounding"),
        turn_end=True,
    )

    with patch("hindsight_api.engine.sessions.service.get_config", return_value=cfg):
        res = await service.append(bank_id, session_id, req, request_context=RequestContext(internal=True))

    assert [t.number for t in res.thoughts] == [7]
    assert res.checking is True
    assert len(turns.append.await_args.args[3]) == 1
    queries = [q for _, q, _ in conn.calls]
    insert_idx = next(i for i, q in enumerate(queries) if "INSERT INTO" in q)
    lock_idx = next(i for i, q in enumerate(queries) if "FOR UPDATE" in q)
    update_idx = next(i for i, q in enumerate(queries) if "last_turn_end = $13" in q)
    assert insert_idx < lock_idx < update_idx
    _assert_append_update_binds(backend_type, conn.calls[update_idx])
    service._queue_sync.assert_awaited_once_with(bank_id, session_id, RequestContext(internal=True), now=True)


@pytest.mark.asyncio
async def test_append_empty_poll_skips_write_transaction() -> None:
    conn = _ScriptedConn("postgresql", fetchrow=lambda _q, _a: None)
    engine, _ = _make_engine(conn)
    engine._write_in_bank = AsyncMock()
    service = svc.SessionService(engine)

    res = await service.append("b1", "s1", SessionAppendRequest(acked_thought=3), request_context=RequestContext())
    assert res.thoughts == [] and res.checking is False
    engine._write_in_bank.assert_not_awaited()


@pytest.mark.asyncio
async def test_append_save_at_turns_monkeypatch_controls_sync_now(monkeypatch: pytest.MonkeyPatch) -> None:
    row = _base_row("s1", "session:s1")
    row["settings"] = SessionSettings(document=True, thoughts=False).model_dump_json()
    row["last_seq"] = 3
    conn = _ScriptedConn("postgresql", fetchrow=lambda _q, _a: row)
    engine, cfg = _make_engine(conn)
    turns = MagicMock(stored_ids=AsyncMock(return_value=set()), append=AsyncMock())
    service = svc.SessionService(engine, turns=turns)
    service._queue_sync = AsyncMock()
    monkeypatch.setattr(svc, "SAVE_AT_TURNS", 4)
    req = SessionAppendRequest(messages=[SessionMessage(id="m4", role="assistant", content="step 4")])

    with patch("hindsight_api.engine.sessions.service.get_config", return_value=cfg):
        await service.append("b1", "s1", req, request_context=RequestContext(internal=True))

    service._queue_sync.assert_awaited_once_with("b1", "s1", RequestContext(internal=True), now=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["postgresql", "oracle"])
async def test_inherit_respects_used_runs_and_carries_found_wrong(backend_type: str) -> None:
    earlier = [
        {"set_aside": json.dumps([1, 2]), "found_wrong": json.dumps([3]), "used": "0"},
        {"set_aside": json.dumps([4, 5]), "found_wrong": json.dumps([6]), "used": "2"},
    ]
    conn = _ScriptedConn(backend_type, fetch=lambda _q, _a: earlier)
    engine, _ = _make_engine(conn)
    state = W.WatchState(
        goal="Recurring scheduled maintenance job for workspace run 20261221",
        set_aside=[1],
        found_wrong=[],
    )

    await svc.SessionService(engine)._inherit(conn, SessionKey("b1", "s2"), SessionSettings(thoughts=True), state)

    assert state.inherited is True
    assert state.set_aside == [1, 2, 3, 6]
    assert state.found_wrong == [3, 6]
    assert len(conn.calls) == 1

    # Second call is a no-op because state.inherited is now True.
    await svc.SessionService(engine)._inherit(conn, SessionKey("b1", "s2"), SessionSettings(thoughts=True), state)
    assert len(conn.calls) == 1


@pytest.mark.asyncio
async def test_inherit_skips_short_goals_or_disabled_thoughts() -> None:
    conn = _ScriptedConn("postgresql")
    engine, _ = _make_engine(conn)
    short = W.WatchState(goal="fix it")
    await svc.SessionService(engine)._inherit(conn, SessionKey("b1", "s1"), SessionSettings(thoughts=True), short)
    assert short.inherited is False and conn.calls == []

    long_state = W.WatchState(goal="A" * svc.INHERIT_MIN_GOAL_CHARS)
    await svc.SessionService(engine)._inherit(conn, SessionKey("b1", "s1"), SessionSettings(thoughts=False), long_state)
    assert long_state.inherited is False and conn.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["postgresql", "oracle"])
async def test_list_uses_dialect_verdict_sum_and_thought_number_filter(backend_type: str) -> None:
    agg = {"n": 1, "thoughts": 2, "used": 1, "all_clear": 0, "known": 1, "outdated": 0}
    row = _base_row("s1", "session:s1")
    conn = _ScriptedConn(backend_type, fetchrow=lambda _q, _a: agg, fetch=lambda _q, _a: [row])
    engine, _ = _make_engine(conn)

    page = await svc.SessionService(engine).list("b1", q="#42", request_context=RequestContext())

    assert page.total == 1
    assert page.totals.thought_count == 2
    assert page.totals.verdicts == {"used": 1, "known": 1}
    agg_query = conn.calls[0][1]
    assert "thought_number = $3" in agg_query
    if backend_type == "oracle":
        assert "RETURNING NUMBER" in agg_query
    else:
        assert "::int" in agg_query


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["postgresql", "oracle"])
async def test_list_pagination_dates_defaults_and_invalid_keywords(backend_type: str) -> None:
    agg = dict.fromkeys(("n", "thoughts", *svc.VERDICTS), 0)
    conn = _ScriptedConn(backend_type, fetchrow=lambda _q, _a: agg)
    engine, _ = _make_engine(conn)
    service = svc.SessionService(engine)
    rc = RequestContext()
    start, end = _now(), _now() + timedelta(days=1)
    page = await service.list("b1", request_context=rc)
    assert (page.limit, page.offset) == (50, 0)
    assert conn.calls[-1][2] == ("b1", 50, 0)
    page = await service.list("b1", limit=8, offset=16, q="Alpha", start=start, end=end, request_context=rc)
    assert (page.limit, page.offset) == (8, 16)
    assert conn.calls[-1][2] == ("b1", "%alpha%", start, end, 8, 16)
    with pytest.raises(TypeError, match="offst"):
        await service.list("b1", request_context=rc, offst=8)
    assert len(conn.calls) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["postgresql", "oracle"])
async def test_read_turns_paginates_only_after_bank_and_session_checks(backend_type: str) -> None:
    conn = _ScriptedConn(backend_type, fetchval=lambda _q, _a: 1)
    engine, _ = _make_engine(conn)
    items = [UserTurn(role="user", id=f"u{i}", seq=i, at=_now(), content="hello") for i in (3, 4)]
    turns = SimpleNamespace(read=AsyncMock(return_value=items))
    service = svc.SessionService(engine, turns=turns)
    rc = RequestContext()
    page = await service.read_turns("b1", "s1", request_context=rc)
    turns.read.assert_awaited_once_with("b1", "s1", from_seq=1, to_seq=None, limit=101)
    assert page.items == items and not page.more
    page = await service.read_turns("b1", "s1", from_seq=3, to_seq=4, limit=1, request_context=rc)
    turns.read.assert_awaited_with("b1", "s1", from_seq=3, to_seq=4, limit=2)
    assert page.items == items[:1] and page.more
    with pytest.raises(TypeError, match="limt"):
        await service.read_turns("b1", "s1", request_context=rc, limt=1)
    assert engine._authenticate_tenant.await_count == 2
    conn._fetchval = lambda _q, _a: None
    with pytest.raises(svc.SessionNotFoundError):
        await service.read_turns("b1", "s2", request_context=rc)
    assert turns.read.await_count == 2


def test_service_exports_and_reserved_save_methods_remain_intact() -> None:
    for symbol in (
        "SYNC_TASK",
        "SessionNotFoundError",
        "SessionService",
        "SavePlan",
        "SourcePick",
        "thought_feedback",
        "_saved_lines",
        "_events_of",
        "_add_moments",
        "_thoughts",
        "_recent_thoughts",
        "_thoughts_numbered",
        "_save_thoughts",
        "_recent_moments",
        "_validate_session_ids",
    ):
        assert hasattr(svc, symbol), f"missing export: {symbol}"
    for method in ("run_sync", "_save", "_idle_deadline", "append", "_inherit", "_check", "_source_of"):
        assert callable(getattr(svc.SessionService, method))
