"""Isolated unit tests for Oracle guards and query contracts in sessions (LIN-665)."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import TypeAdapter

from hindsight_api.engine.db.oracle import (
    OracleConnection,
    OracleLiteralStr,
    _convert_arg,
    _rewrite_pg_to_oracle,
)
from hindsight_api.engine.sessions import watch as W
from hindsight_api.engine.sessions.models import (
    SessionAppendRequest,
    SessionMessage,
    SessionOptions,
    SessionSettings,
    SessionTurn,
    SessionUpdateRequest,
    ThoughtLog,
)
from hindsight_api.engine.sessions.service import (
    SessionService,
    _add_moments,
    _recent_moments,
    _recent_thoughts,
    _save_thoughts,
    _thoughts,
    _thoughts_numbered,
)
from hindsight_api.engine.sessions.turns import (
    PostgresTurnStore,
    TurnSearch,
    TurnSearchResult,
    iter_store_turn_rows,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


_TURN_ADAPTER: TypeAdapter[SessionTurn] = TypeAdapter(SessionTurn)


def _make_thought(seq: int, number: int, *, delivered_at: datetime | None = None) -> ThoughtLog:
    return ThoughtLog(
        seq=seq,
        number=number,
        text=f"thought {number}",
        trigger="request",
        moment="user request",
        memory_ids=[],
        created_at=_utc_now(),
        delivered_at=delivered_at,
    )


class _RecordingConn:
    """Minimal async connection fake that records SQL calls and bind arguments."""

    def __init__(self, backend_type: str) -> None:
        self.backend_type = backend_type
        self.calls: list[tuple[str, str, tuple]] = []
        self.fetch_handler = None
        self.fetchrow_handler = None
        self.fetchval_handler = None
        self.execute_handler = None
        self.executemany_handler = None
        self.in_tx = False

    def parse_json(self, value):
        if isinstance(value, str):
            return json.loads(value)
        return value

    @asynccontextmanager
    async def transaction(self):
        self.in_tx = True
        try:
            yield self
        finally:
            self.in_tx = False

    async def execute(self, query: str, *args):
        self.calls.append(("execute", query, args))
        if self.execute_handler:
            return self.execute_handler(query, args)
        return "DELETE 1"

    async def executemany(self, query: str, rows):
        self.calls.append(("executemany", query, tuple(rows)))
        if self.executemany_handler:
            return self.executemany_handler(query, rows)

    async def fetch(self, query: str, *args):
        self.calls.append(("fetch", query, args))
        if self.fetch_handler:
            return self.fetch_handler(query, args)
        return []

    async def fetchrow(self, query: str, *args):
        self.calls.append(("fetchrow", query, args))
        if self.fetchrow_handler:
            return self.fetchrow_handler(query, args)
        return None

    async def fetchval(self, query: str, *args):
        self.calls.append(("fetchval", query, args))
        if self.fetchval_handler:
            return self.fetchval_handler(query, args)
        return None


class _FakeBackend:
    def __init__(self, conn: _RecordingConn) -> None:
        self.conn = conn

    async def acquire(self):
        return self.conn

    async def release(self, _conn):
        return None


def _make_engine(conn: _RecordingConn):
    backend = _FakeBackend(conn)
    cfg = SimpleNamespace(
        session_document=True,
        session_thoughts=True,
        session_drop_saved_turns=False,
        session_index_tool_output=False,
        session_save_every_turns=10,
        session_idle_ms=60_000,
        session_check_quiet_ms=1000,
        session_check_max_wait_ms=5000,
        text_search_extension="native",
        bm25_max_query_terms=10,
        text_search_extension_pg_search_function_schema="paradedb",
        text_search_extension_pg_search_tokenizer="default",
        text_search_extension_pgroonga_max_query_matches=100,
    )
    engine = MagicMock()
    engine._get_backend = AsyncMock(return_value=backend)
    engine._authenticate_tenant = AsyncMock()
    engine._operation_validator = None
    engine._refuse_bank_wide_if_scoped = AsyncMock()
    engine._require_bank_exists = AsyncMock()
    engine._submit_async_operation = AsyncMock()
    engine._config_resolver = SimpleNamespace(resolve_full_config=AsyncMock(return_value=cfg))
    engine._task_backend = SimpleNamespace(can_defer=True)

    async def _write_in_bank(_bank_id, _rc, fn):
        async with conn.transaction():
            return await fn(conn)

    engine._write_in_bank = _write_in_bank
    return engine, cfg


def _assert_literal_str(val: object, expected: str) -> None:
    assert isinstance(val, OracleLiteralStr)
    assert val == expected
    assert _convert_arg(val) == expected
    assert isinstance(_convert_arg(val), str)


def _assert_plain_str(val: object, expected: str) -> None:
    assert type(val) is str
    assert val == expected


@pytest.mark.asyncio
async def test_turn_store_search_empty_session_ids_returns_empty_without_db():
    backend = MagicMock()
    store = PostgresTurnStore(AsyncMock(return_value=backend))
    result = await store.search(
        str(uuid.uuid4()),
        TurnSearch(query="invoice rounding", limit=10, session_ids=[]),
    )
    assert result == TurnSearchResult(hits=[], more=False)
    backend.acquire.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_turn_store_wraps_uuid_ids_only_on_oracle(backend_type: str):
    bank_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    msg_id = str(uuid.uuid4())
    content = str(uuid.uuid4())
    conn = _RecordingConn(backend_type)
    backend = _FakeBackend(conn)
    store = PostgresTurnStore(AsyncMock(return_value=backend))
    turn = _TURN_ADAPTER.validate_python({"role": "user", "seq": 1, "id": msg_id, "at": _utc_now(), "content": content})
    cfg = SimpleNamespace(
        text_search_extension="native",
        bm25_max_query_terms=10,
        text_search_extension_pg_search_function_schema="paradedb",
        text_search_extension_pg_search_tokenizer="default",
        text_search_extension_pgroonga_max_query_matches=100,
    )

    with patch("hindsight_api.engine.sessions.turns.get_config", return_value=cfg):
        await store.append(conn, bank_id, session_id, [turn], index_tool_output=True)
        await store.message_id_at(conn, bank_id, session_id, 1)
        await store.stored_ids(conn, bank_id, session_id, [msg_id])
        await store.read(bank_id, session_id, from_seq=1, to_seq=5, limit=10)
        await store.search(bank_id, TurnSearch(query="invoice", limit=5, session_ids=[session_id]))
        await store.drop_up_to(bank_id, session_id, 5, ids_kept=2)
        await store.delete_session(conn, bank_id, session_id)
        async for _ in iter_store_turn_rows(store, conn, bank_id):
            pass

    check = _assert_literal_str if backend_type == "oracle" else _assert_plain_str

    exec_many = [c for c in conn.calls if c[0] == "executemany"][0]
    row = exec_many[2][0]
    check(row[0], bank_id)
    check(row[1], session_id)
    check(row[5], content)
    check(row[7], msg_id)

    msg_at = next(c for c in conn.calls if c[0] == "fetchval")
    check(msg_at[2][0], bank_id)
    check(msg_at[2][1], session_id)

    stored = next(c for c in conn.calls if "message_id = ANY" in c[1])
    check(stored[2][0], bank_id)
    check(stored[2][1], session_id)
    check(stored[2][2][0], msg_id)

    read_call = next(c for c in conn.calls if "ORDER BY seq LIMIT" in c[1])
    check(read_call[2][0], bank_id)
    check(read_call[2][1], session_id)

    search_call = next(c for c in conn.calls if "t.session_id = ANY" in c[1])
    check(search_call[2][0], bank_id)
    check(search_call[2][2][0], session_id)

    if backend_type == "oracle":
        rewritten = _rewrite_pg_to_oracle(search_call[1]).query
        params = {str(i + 1): _convert_arg(a) for i, a in enumerate(search_call[2])}
        expanded_sql, expanded_params = OracleConnection._expand_any_lists(
            rewritten, params, literal_list_keys=frozenset({"3"})
        )
        assert "IN (:any0_0)" in expanded_sql
        assert expanded_params["any0_0"] == session_id
        assert isinstance(expanded_params["any0_0"], str)
        assert expanded_params["1"] == bank_id
        assert isinstance(expanded_params["1"], str)
    else:
        assert type(search_call[2][2]) is list
        assert type(search_call[2][2][0]) is str

    drop_calls = [c for c in conn.calls if c[0] == "execute" and "session_turns" in c[1]]
    assert len(drop_calls) == 3  # drop delete, drop update, delete_session
    for _, _, args in drop_calls:
        check(args[0], bank_id)
        check(args[1], session_id)

    iter_call = next(c for c in conn.calls if "FROM" in c[1] and "ORDER BY session_id" in c[1])
    check(iter_call[2][0], bank_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_inherit_uses_dbms_lob_compare_on_oracle_and_preserves_pg(backend_type: str):
    bank_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    goal = "Investigate the recurring migration issue in workspace run 20261219"
    conn = _RecordingConn(backend_type)
    engine, _ = _make_engine(conn)
    service = SessionService(engine)
    state = W.WatchState(goal=goal, inherited=False)
    settings = SessionSettings(thoughts=True)

    await service._inherit(conn, bank_id, session_id, settings, state)

    assert state.inherited is True
    assert len(conn.calls) == 1
    _, query, args = conn.calls[0]
    if backend_type == "oracle":
        assert "DBMS_LOB.COMPARE(" in query
        assert "TO_CLOB($3)" in query
        assert ") = 0" in query
        assert "regexp_replace(" in query
        assert " = regexp_replace(" not in query
        rewritten = _rewrite_pg_to_oracle(query).query
        assert "DBMS_LOB.COMPARE(" in rewritten
        assert "FETCH FIRST 5 ROWS ONLY" in rewritten
        _assert_literal_str(args[0], bank_id)
        _assert_literal_str(args[1], session_id)
    else:
        assert "DBMS_LOB.COMPARE" not in query
        assert "regexp_replace(" in query
        assert ", 'g')" in query
        assert " = regexp_replace($3, '[0-9]+', '#', 'g')" in query
        _assert_plain_str(args[0], bank_id)
        _assert_plain_str(args[1], session_id)


@pytest.mark.asyncio
async def test_poll_locks_session_before_thoughts_and_rereads_acked():
    bank_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    conn = _RecordingConn("oracle")
    undelivered = _make_thought(seq=1, number=1, delivered_at=None)
    delivered_after_bump = _make_thought(seq=2, number=2, delivered_at=None)
    fetchrow_count = 0

    def _fetchrow(_query, _args):
        nonlocal fetchrow_count
        fetchrow_count += 1
        if fetchrow_count == 1:
            return {"acked_thought": 0, "settings": "{}", "pending": None, "checking_since": None}
        # Simulate a concurrent append advancing acked_thought before _poll takes the lock.
        return {"acked_thought": 1, "settings": "{}", "pending": None, "checking_since": None}

    def _fetch(query, args):
        if "FOR UPDATE" in query:
            assert args[2] == 1
            return [{"thought": delivered_after_bump.model_dump_json()}]
        return [{"thought": undelivered.model_dump_json()}]

    conn.fetchrow_handler = _fetchrow
    conn.fetch_handler = _fetch
    engine, _ = _make_engine(conn)
    service = SessionService(engine)

    res = await service._poll(bank_id, session_id, ack=None)

    lock_calls = [(kind, q, args) for kind, q, args in conn.calls if "FOR UPDATE" in q]
    assert len(lock_calls) == 2
    assert "sessions" in lock_calls[0][1] and "session_moments" not in lock_calls[0][1]
    assert "session_moments" in lock_calls[1][1]
    for _, _, args in lock_calls:
        _assert_literal_str(args[0], bank_id)
        _assert_literal_str(args[1], session_id)
    assert [t.number for t in res.thoughts] == [2]


@pytest.mark.asyncio
async def test_poll_returns_empty_if_session_deleted_before_lock():
    bank_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    conn = _RecordingConn("postgresql")
    fetchrow_count = 0

    def _fetchrow(_query, _args):
        nonlocal fetchrow_count
        fetchrow_count += 1
        if fetchrow_count == 1:
            return {"acked_thought": 0, "settings": "{}", "pending": None, "checking_since": None}
        return None

    conn.fetchrow_handler = _fetchrow
    conn.fetch_handler = lambda _q, _a: [{"thought": _make_thought(1, 1).model_dump_json()}]
    engine, _ = _make_engine(conn)
    service = SessionService(engine)

    res = await service._poll(bank_id, session_id, ack=1)

    assert res.thoughts == []
    assert res.checking is False
    assert not any("session_moments" in q and "FOR UPDATE" in q for _, q, _ in conn.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_service_sql_wraps_uuid_identifiers_consistently(backend_type: str):
    bank_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    doc_id = str(uuid.uuid4())
    msg_id = str(uuid.uuid4())
    now = _utc_now()
    conn = _RecordingConn(backend_type)
    engine, cfg = _make_engine(conn)
    turns = MagicMock()
    turns.stored_ids = AsyncMock(return_value=set())
    turns.append = AsyncMock()
    turns.message_id_at = AsyncMock(return_value=msg_id)
    turns.delete_session = AsyncMock()
    service = SessionService(engine, turns=turns)
    rc = SimpleNamespace(tenant_id=None, api_key_id=None, internal=True, retry_count=0)

    def _fetchrow(query, _args):
        if "COUNT(*)" in query:
            return {"n": 0, "thoughts": 0, "used": 0, "all_clear": 0, "known": 0, "outdated": 0}
        return {
            "session_id": session_id,
            "document_id": doc_id,
            "settings": "{}",
            "metadata": "{}",
            "watch_state": "{}",
            "request_file": None,
            "pending": None,
            "files": "[]",
            "outcomes": "{}",
            "verdicts": "{}",
            "message_count": 0,
            "thought_count": 0,
            "last_seq": 0,
            "saved_seq": 0,
            "turns_since_save": 0,
            "last_turn_end": None,
            "last_id": None,
            "acked_thought": 0,
            "checking_since": None,
            "pending_since": None,
            "last_event_at": now,
            "db_now": now,
            "goal": "",
            "created_at": now,
            "save_plan": None,
        }

    def _fetchval(query, _args):
        if "SELECT settings" in query:
            return "{}"
        if "SELECT 1" in query:
            return 1
        return None

    conn.fetchrow_handler = _fetchrow
    conn.fetchval_handler = _fetchval

    with patch("hindsight_api.engine.sessions.service.get_config", return_value=cfg):
        await service.append(
            bank_id,
            session_id,
            SessionAppendRequest(
                session=SessionOptions(document_id=doc_id, document=False, thoughts=False),
                messages=[SessionMessage(id=msg_id, role="user", content="hello")],
                turn_end=True,
            ),
            request_context=rc,
        )
        await service._queue_sync(bank_id, session_id, rc, now=True)
        await service.get(bank_id, session_id, request_context=rc)
        await service.update(bank_id, session_id, SessionUpdateRequest(document=True), request_context=rc)
        await service.list(bank_id, q=session_id, request_context=rc)
        await service.delete(bank_id, session_id, request_context=rc)
        await service._from_this_session(bank_id, session_id, ["m1"], rc)
        await _thoughts(conn, bank_id, session_id, after=0)
        await _recent_thoughts(conn, bank_id, session_id, now)
        await _thoughts_numbered(conn, bank_id, [1], session_id)
        await _save_thoughts(conn, bank_id, session_id, [_make_thought(1, 1)])
        await _recent_moments(conn, bank_id, session_id)
        await _add_moments(conn, bank_id, session_id, [], None)

    check = _assert_literal_str if backend_type == "oracle" else _assert_plain_str

    insert_call = next(c for c in conn.calls if "INSERT INTO" in c[1] and "sessions" in c[1])
    check(insert_call[2][0], bank_id)
    check(insert_call[2][1], session_id)
    check(insert_call[2][2], doc_id)

    update_append = next(c for c in conn.calls if "last_turn_end = $13" in c[1])
    check(update_append[2][0], bank_id)
    check(update_append[2][1], session_id)
    check(update_append[2][12], msg_id)

    queue_call = next(c for c in conn.calls if "async_operations" in c[1])
    check(queue_call[2][0], bank_id)
    check(queue_call[2][1], session_id)

    for _, query, args in conn.calls:
        if "WHERE bank_id = $1" in query or "WHERE t.bank_id = $1" in query:
            check(args[0], bank_id)
        if "session_id = $2" in query or "session_id <> $2" in query:
            check(args[1], session_id)
        if "session_id = $3" in query:
            check(args[2], session_id)
