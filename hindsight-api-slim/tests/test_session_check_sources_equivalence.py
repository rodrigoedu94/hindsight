"""Equivalence tests for session check execution, repeat attribution, and source quote lookup."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hindsight_api.engine.response_models import LLMCallTrace
from hindsight_api.engine.db.oracle import OracleLiteralStr
from hindsight_api.engine.sessions import service as svc
from hindsight_api.engine.sessions import watch as W
from hindsight_api.engine.sessions._sources import SourceQuery
from hindsight_api.engine.sessions._store import SessionKey
from hindsight_api.engine.sessions.models import SessionThoughtSource, ThoughtLog
from hindsight_api.models import RequestContext


def _now() -> datetime:
    return datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)


def _thought(seq: int, number: int, text: str, *, memory_ids: list[str] | None = None) -> ThoughtLog:
    return ThoughtLog(
        seq=seq,
        number=number,
        text=text,
        trigger="request",
        moment="user request",
        memory_ids=memory_ids or [],
        created_at=_now(),
    )


def _reflect_result(text: str, *, facts: list[tuple[str, str]] | None = None) -> SimpleNamespace:
    fact_objs = [SimpleNamespace(id=fid, text=ftext) for fid, ftext in (facts or [])]
    return SimpleNamespace(
        text=text,
        based_on={"world": fact_objs, "directives": [SimpleNamespace(id="d1", text="skip")]},
        tool_trace=[
            SimpleNamespace(
                started_at_ms=20,
                duration_ms=15,
                tool="recall",
                input={"query": "rounding"},
                output={"facts": fact_objs},
            )
        ],
        llm_trace=[LLMCallTrace(started_at_ms=10, duration_ms=5, scope="decide")],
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


def _make_engine(conn: _ScriptedConn, *, can_defer: bool = True) -> tuple[MagicMock, SimpleNamespace]:
    cfg = SimpleNamespace(
        session_check_quiet_ms=5000,
        session_check_max_wait_ms=15_000,
    )
    engine = MagicMock(
        _get_backend=AsyncMock(return_value=_FakeBackend(conn)),
        _task_backend=SimpleNamespace(can_defer=can_defer),
        reflect_async=AsyncMock(),
        get_memory_unit=AsyncMock(return_value=None),
        get_chunk=AsyncMock(return_value=None),
    )
    return engine, cfg


def _inserted_moment(conn: _ScriptedConn) -> tuple[dict, dict | None]:
    call = next(c for c in conn.calls if c[0] == "execute" and "INSERT INTO" in c[1] and "session_moments" in c[1])
    record = json.loads(call[2][6])
    thought = json.loads(call[2][7]) if call[2][7] else None
    return record, thought


@pytest.mark.asyncio
@pytest.mark.parametrize("can_defer", [True, False])
async def test_run_checks_defers_unsettled_moment_only_when_backend_can_defer(can_defer: bool) -> None:
    now = _now()
    pending_state = W.WatchState(
        goal="Fix rounding in pay/rounding.py",
        pending=W.Pending(trigger="request", text="Fix rounding in pay/rounding.py", seq=1),
    )
    rows = iter(
        [
            {
                "watch_state": pending_state.model_dump_json(),
                "request_file": "",
                "pending_since": now,
                "last_event_at": now,
                "db_now": now,
            },
            None,
        ]
    )
    conn = _ScriptedConn("postgresql", fetchrow=lambda _q, _a: next(rows))
    engine, cfg = _make_engine(conn, can_defer=can_defer)
    service = svc.SessionService(engine)
    service._check = AsyncMock()

    with patch("hindsight_api.engine.sessions.service.get_config", return_value=cfg):
        settle = await service._run_checks("b1", "s1", RequestContext(internal=True))

    if can_defer:
        assert settle == now + timedelta(milliseconds=5000)
        service._check.assert_not_awaited()
    else:
        assert settle is None
        service._check.assert_awaited_once()


def _check_commit_conn(backend_type: str, state: W.WatchState) -> _ScriptedConn:
    def _fetchrow(query: str, _args: tuple):
        if "thought_count" in query:
            return {"watch_state": state.model_dump_json(), "thought_count": 2}
        return None

    def _fetchval(query: str, _args: tuple):
        if "last_thought_number" in query:
            return 11
        if "SELECT outcomes" in query:
            return "{}"
        return 4 if "SELECT MAX(seq)" in query else None

    return _ScriptedConn(backend_type, fetchrow=_fetchrow, fetchval=_fetchval)


def _assert_check_lock_order(conn: _ScriptedConn, backend_type: str) -> None:
    lock_queries = [q for _, q, _ in conn.calls if "FOR UPDATE" in q]
    assert len(lock_queries) == 2
    assert "sessions" in lock_queries[0] and "banks" in lock_queries[1]
    if backend_type == "oracle":
        bank_lock = next(c for c in conn.calls if "FROM" in c[1] and "banks" in c[1])
        assert isinstance(bank_lock[2][0], OracleLiteralStr)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["postgresql", "oracle"])
async def test_check_thought_commits_in_lock_order_with_dialect_binds(backend_type: str) -> None:
    bank_id, session_id = str(uuid.uuid4()), str(uuid.uuid4())
    state = W.WatchState(goal="Fix the invoice rounding rule")
    moment = W.Moment(trigger="request", text="Fix the invoice rounding rule", recent=[], seq=1)
    conn = _check_commit_conn(backend_type, state)
    engine, _ = _make_engine(conn)
    engine.reflect_async = AsyncMock(
        return_value=_reflect_result("Always use ROUND_HALF_EVEN for invoices.", facts=[("m1", "Use ROUND_HALF_EVEN.")])
    )
    service = svc.SessionService(engine)
    service._from_this_session = AsyncMock(return_value=False)
    service._source_of = AsyncMock(
        return_value=svc.SourcePick(
            source=SessionThoughtSource(document_id="doc-1", quote="Use ROUND_HALF_EVEN."), score=12.0
        )
    )

    await service._check(SessionKey(bank_id, session_id), moment, state, RequestContext(internal=True))

    record, thought = _inserted_moment(conn)
    assert record["outcome"] == "thought" and record["thought_number"] == 11 and record.get("trace") is None
    assert thought is not None and thought["seq"] == 3 and thought["number"] == 11
    assert [step["kind"] for step in thought["trace"]["steps"]] == ["decide", "recall"]
    _assert_check_lock_order(conn, backend_type)


@pytest.mark.asyncio
async def test_check_timeout_honors_monkeypatched_constant_and_records_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc, "CHECK_TIMEOUT_S", 0.02)
    state = W.WatchState(goal="Fix pay/rounding.py")
    moment = W.Moment(trigger="request", text="Fix pay/rounding.py", recent=[], seq=1)
    conn = _ScriptedConn(
        "postgresql",
        fetchrow=lambda _q, _a: {"watch_state": state.model_dump_json(), "thought_count": 0},
        fetchval=lambda q, _a: "{}" if "outcomes" in q else 0,
    )
    engine, _ = _make_engine(conn)

    async def _slow_reflect(**_kwargs):
        await asyncio.sleep(2)

    engine.reflect_async = _slow_reflect
    await svc.SessionService(engine)._check(SessionKey("b1", "s1"), moment, state, RequestContext(internal=True))

    record, thought = _inserted_moment(conn)
    assert record["outcome"] == "error"
    assert record["trace"] is not None
    assert thought is None


@pytest.mark.asyncio
async def test_check_own_session_repeat_skips_source_lookup() -> None:
    state = W.WatchState(goal="Fix pay/rounding.py")
    moment = W.Moment(trigger="request", text="Fix pay/rounding.py", recent=[], seq=1)
    conn = _ScriptedConn(
        "postgresql",
        fetchrow=lambda _q, _a: {"watch_state": state.model_dump_json(), "thought_count": 1},
        fetchval=lambda q, _a: "{}" if "outcomes" in q else 1,
    )
    engine, _ = _make_engine(conn)
    engine.reflect_async = AsyncMock(return_value=_reflect_result("Use decimal.", facts=[("m1", "Use decimal.")]))
    service = svc.SessionService(engine)
    service._from_this_session = AsyncMock(return_value=True)
    service._source_of = AsyncMock()

    await service._check(SessionKey("b1", "s1"), moment, state, RequestContext(internal=True))

    record, thought = _inserted_moment(conn)
    assert record["outcome"] == "repeat"
    assert record["repeat_reason"] == "own_session"
    assert record.get("repeat_of") is None
    assert thought is None
    service._source_of.assert_not_awaited()


@pytest.mark.asyncio
async def test_check_same_words_repeat_resolves_repeat_of_number() -> None:
    state = W.WatchState(goal="Fix rounding", sent=["Always use ROUND_HALF_EVEN for invoices."])
    moment = W.Moment(trigger="work", text="agent called Edit: pay/rounding.py", recent=[], seq=2)
    prior = _thought(1, 5, "Always use ROUND_HALF_EVEN for invoices.", memory_ids=["m1"])

    def _fetch(query: str, _args: tuple):
        if "thought_seq >" in query:
            return [{"thought": prior.model_dump_json()}]
        return []

    conn = _ScriptedConn(
        "postgresql",
        fetch=_fetch,
        fetchrow=lambda _q, _a: {"watch_state": state.model_dump_json(), "thought_count": 1},
        fetchval=lambda q, _a: "{}" if "outcomes" in q else 1,
    )
    engine, _ = _make_engine(conn)
    engine.reflect_async = AsyncMock(
        return_value=_reflect_result("Always use ROUND_HALF_EVEN for invoices.", facts=[("m2", "Rule")])
    )
    await svc.SessionService(engine)._check(SessionKey("b1", "s1"), moment, state, RequestContext(internal=True))

    record, thought = _inserted_moment(conn)
    assert record["outcome"] == "repeat"
    assert record["repeat_reason"] == "same_words"
    assert record["repeat_of"] == 5
    assert thought is None


@pytest.mark.asyncio
async def test_check_session_deleted_mid_reflect_exits_without_writing() -> None:
    state = W.WatchState(goal="Fix rounding")
    moment = W.Moment(trigger="request", text="Fix rounding", recent=[], seq=1)
    conn = _ScriptedConn("postgresql", fetchrow=lambda _q, _a: None)
    engine, _ = _make_engine(conn)
    engine.reflect_async = AsyncMock(return_value=_reflect_result("Use decimal.", facts=[("m1", "Use decimal.")]))
    service = svc.SessionService(engine)
    service._from_this_session = AsyncMock(return_value=False)
    service._source_of = AsyncMock(return_value=None)

    await service._check(SessionKey("b1", "s1"), moment, state, RequestContext(internal=True))
    assert not any(kind == "execute" for kind, _, _ in conn.calls)


@pytest.mark.asyncio
async def test_source_of_ranks_memories_clears_weak_quotes_and_falls_back() -> None:
    conn = _ScriptedConn("postgresql")
    engine, _ = _make_engine(conn)
    units = {
        "weak": {"id": "weak", "text": "unrelated sentence", "chunk_id": "c-weak", "document_id": "doc-weak"},
        "strong": {
            "id": "strong",
            "text": "ERP exports require CRLF line endings.",
            "source_memory_ids": ["s1"],
            "mentioned_at": "2026-12-01",
        },
        "s1": {
            "id": "s1",
            "chunk_id": "c-strong",
            "document_id": "doc-strong",
            "mentioned_at": "2026-12-10",
        },
    }
    chunks = {
        "c-weak": {"chunk_text": "Totally unrelated paragraph."},
        "c-strong": {"chunk_text": "Intro text. ERP exports strictly require CRLF line endings in files."},
    }
    engine.get_memory_unit = AsyncMock(side_effect=lambda _b, mid, **_k: units.get(mid))
    engine.get_chunk = AsyncMock(side_effect=lambda cid, **_k: chunks.get(cid))

    service = svc.SessionService(engine)
    pick = await service._source_of(
        ["weak", "strong"], SourceQuery("b1", "ERP exports require CRLF line endings.", RequestContext())
    )
    assert pick is not None
    assert pick.source.document_id == "doc-strong"
    assert "CRLF" in pick.source.quote

    # Fallback when no chunk matches any sentence at all.
    units_no_chunk = {"m0": {"id": "m0", "text": "fact", "document_id": "doc-fallback", "mentioned_at": "2026-12-05"}}
    engine.get_memory_unit = AsyncMock(side_effect=lambda _b, mid, **_k: units_no_chunk.get(mid))
    fallback = await service._source_of(["m0"], SourceQuery("b1", "some note", RequestContext()))
    assert fallback is not None and fallback.source.document_id == "doc-fallback" and fallback.source.quote == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["postgresql", "oracle"])
async def test_from_this_session_checks_document_ownership_with_dialect_binds(backend_type: str) -> None:
    bank_id, session_id = str(uuid.uuid4()), str(uuid.uuid4())
    conn = _ScriptedConn(backend_type, fetchval=lambda _q, _a: f"session:{session_id}")
    engine, _ = _make_engine(conn)
    engine.get_memory_unit = AsyncMock(
        return_value={"document_id": f"session:{session_id}", "metadata": {"session_id": session_id}}
    )
    service = svc.SessionService(engine)

    assert await service._from_this_session(bank_id, session_id, ["m1"], RequestContext()) is True
    if backend_type == "oracle":
        assert isinstance(conn.calls[0][2][0], OracleLiteralStr)
        assert isinstance(conn.calls[0][2][1], OracleLiteralStr)
