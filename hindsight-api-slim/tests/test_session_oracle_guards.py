"""Isolated unit tests for Oracle guards and query contracts in sessions (LIN-665)."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import TypeAdapter

from hindsight_api.config import _get_raw_config
from hindsight_api.engine.db.oracle import (
    OracleConnection,
    OracleLiteralStr,
    _convert_arg,
    _needs_clob_lob,
    _rewrite_pg_to_oracle,
)
from hindsight_api.engine.sessions._store import SessionKey, SessionListQuery, fetch_session_list
from hindsight_api.engine.sessions.models import (
    SessionAppendRequest,
    SessionMessage,
    SessionOptions,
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
    _validate_session_ids,
)
from hindsight_api.engine.sessions.turns import (
    PostgresTurnStore,
    TurnSearch,
    TurnSearchResult,
    iter_store_turn_rows,
)
from hindsight_api.models import RequestContext

_TURN_ADAPTER: TypeAdapter[SessionTurn] = TypeAdapter(SessionTurn)
_TEXT_SEARCH_SETTINGS = {
    "text_search_extension": "native",
    "bm25_max_query_terms": 10,
    "text_search_extension_pg_search_function_schema": "paradedb",
    "text_search_extension_pg_search_tokenizer": "default",
    "text_search_extension_pgroonga_max_query_matches": 100,
}
_ZERO_COUNTS = dict.fromkeys(("n", "thoughts", "used", "all_clear", "known", "outdated"), 0)
_SESSION_ZERO_FIELDS = ("message_count", "thought_count", "last_seq", "saved_seq", "turns_since_save", "acked_thought")
_SESSION_NONE_FIELDS = (
    "request_file",
    "pending",
    "last_turn_end",
    "last_id",
    "checking_since",
    "pending_since",
    "save_plan",
)
_SESSION_JSON_FIELDS = ("settings", "metadata", "watch_state", "outcomes", "verdicts")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _make_thought(seq: int, number: int) -> ThoughtLog:
    return ThoughtLog(
        seq=seq,
        number=number,
        text=f"thought {number}",
        trigger="request",
        moment="user request",
        memory_ids=[],
        created_at=_utc_now(),
    )


class _RecordingConn:
    """Minimal async connection fake recording SQL calls and bind arguments."""

    def __init__(self, backend_type: str, *, fetch=None, fetchrow=None, fetchval=None) -> None:
        self.backend_type = backend_type
        self.calls: list[tuple[str, str, tuple]] = []
        self._fetch, self._fetchrow, self._fetchval = fetch, fetchrow, fetchval

    def parse_json(self, value):
        return json.loads(value) if isinstance(value, str) else value

    @asynccontextmanager
    async def transaction(self):
        yield self

    async def execute(self, query: str, *args):
        self.calls.append(("execute", query, args))
        return "DELETE 1"

    async def executemany(self, query: str, rows):
        self.calls.append(("executemany", query, tuple(rows)))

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
    def __init__(self, conn: _RecordingConn) -> None:
        self.conn = conn

    async def acquire(self):
        return self.conn

    async def release(self, _conn):
        return None


def _make_engine(conn: _RecordingConn) -> tuple[MagicMock, SimpleNamespace]:
    cfg = SimpleNamespace(
        session_document=True,
        session_thoughts=True,
        session_drop_saved_turns=False,
        session_index_tool_output=False,
        session_save_every_turns=10,
        session_idle_ms=60_000,
        session_check_quiet_ms=1000,
        session_check_max_wait_ms=5000,
        **_TEXT_SEARCH_SETTINGS,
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


def _assert_literal_str(val: object, expected: str) -> None:
    assert isinstance(val, OracleLiteralStr)
    assert val == expected
    converted = _convert_arg(val)
    assert converted == expected
    assert isinstance(converted, str)


def _assert_plain_str(val: object, expected: str) -> None:
    assert type(val) is str
    assert val == expected


def _bind_checker(backend_type: str):
    return _assert_literal_str if backend_type == "oracle" else _assert_plain_str


def _find_call(conn: _RecordingConn, predicate) -> tuple[str, str, tuple]:
    return next(c for c in conn.calls if predicate(c))


def _session_row(session_id: str, doc_id: str, now: datetime) -> dict:
    return {
        "session_id": session_id,
        "document_id": doc_id,
        "files": "[]",
        "goal": "",
        "last_event_at": now,
        "db_now": now,
        "created_at": now,
        **dict.fromkeys(_SESSION_JSON_FIELDS, "{}"),
        **dict.fromkeys(_SESSION_ZERO_FIELDS, 0),
        **dict.fromkeys(_SESSION_NONE_FIELDS, None),
    }


def _assert_turn_search_binds(backend_type: str, search_call: tuple[str, str, tuple], bank_id: str, sid: str) -> None:
    if backend_type != "oracle":
        assert type(search_call[2][2]) is list
        assert type(search_call[2][2][0]) is str
        return
    rewritten = _rewrite_pg_to_oracle(search_call[1]).query
    params = {str(i + 1): _convert_arg(a) for i, a in enumerate(search_call[2])}
    expanded_sql, expanded_params = OracleConnection._expand_any_lists(
        rewritten, params, literal_list_keys=frozenset({"3"})
    )
    assert "IN (:any0_0)" in expanded_sql
    assert expanded_params is not None
    assert expanded_params["any0_0"] == sid
    assert isinstance(expanded_params["any0_0"], str)
    assert expanded_params["1"] == bank_id
    assert isinstance(expanded_params["1"], str)


def _assert_turn_store_binds(conn: _RecordingConn, session_key: tuple[str, str], msg_id: str, content: str) -> None:
    bank_id, session_id = session_key
    check = _bind_checker(conn.backend_type)
    row = _find_call(conn, lambda c: c[0] == "executemany")[2][0]
    for idx, expected in ((0, bank_id), (1, session_id), (5, content), (7, msg_id)):
        check(row[idx], expected)

    for pred, indices in (
        (lambda c: c[0] == "fetchval", (0, 1)),
        (lambda c: "ORDER BY seq LIMIT" in c[1], (0, 1)),
        (lambda c: "FROM" in c[1] and "ORDER BY session_id" in c[1], (0,)),
    ):
        args = _find_call(conn, pred)[2]
        for idx, expected in zip(indices, session_key, strict=False):
            check(args[idx], expected)

    stored_args = _find_call(conn, lambda c: "message_id = ANY" in c[1])[2]
    check(stored_args[0], bank_id)
    check(stored_args[1], session_id)
    check(stored_args[2][0], msg_id)

    search_call = _find_call(conn, lambda c: "t.session_id = ANY" in c[1])
    check(search_call[2][0], bank_id)
    check(search_call[2][2][0], session_id)
    _assert_turn_search_binds(conn.backend_type, search_call, bank_id, session_id)

    drop_calls = [c for c in conn.calls if c[0] == "execute" and "session_turns" in c[1]]
    assert len(drop_calls) == 3  # drop delete, drop update, delete_session
    for _, _, args in drop_calls:
        check(args[0], bank_id)
        check(args[1], session_id)


def _assert_where_clauses(query: str, args: tuple, check, session_key: tuple[str, str]) -> None:
    bank_id, session_id = session_key
    if "WHERE bank_id = $1" in query or "WHERE t.bank_id = $1" in query:
        check(args[0], bank_id)
    if "session_id = $2" in query or "session_id <> $2" in query:
        check(args[1], session_id)
    if "session_id = $3" in query:
        check(args[2], session_id)


def _assert_service_sql_binds(conn: _RecordingConn, session_key: tuple[str, str], doc_id: str, msg_id: str) -> None:
    bank_id, session_id = session_key
    check = _bind_checker(conn.backend_type)
    expectations = (
        (lambda c: "INSERT INTO" in c[1] and "sessions" in c[1], ((0, bank_id), (1, session_id), (2, doc_id))),
        (lambda c: "last_turn_end = $13" in c[1], ((0, bank_id), (1, session_id), (12, msg_id))),
        (lambda c: "async_operations" in c[1], ((0, bank_id), (1, session_id))),
    )
    for pred, pairs in expectations:
        args = _find_call(conn, pred)[2]
        for idx, expected in pairs:
            check(args[idx], expected)
    for _, query, args in conn.calls:
        _assert_where_clauses(query, args, check, session_key)


@pytest.mark.asyncio
async def test_turn_store_search_empty_session_ids_returns_empty_without_db():
    backend = MagicMock()
    store = PostgresTurnStore(AsyncMock(return_value=backend))
    result = await store.search(str(uuid.uuid4()), TurnSearch(query="invoice rounding", limit=10, session_ids=[]))
    assert result == TurnSearchResult(hits=[], more=False)
    backend.acquire.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_turn_store_wraps_uuid_ids_only_on_oracle(backend_type: str):
    bank_id, session_id, msg_id, content = (str(uuid.uuid4()) for _ in range(4))
    conn = _RecordingConn(backend_type)
    store = PostgresTurnStore(AsyncMock(return_value=_FakeBackend(conn)))
    turn = _TURN_ADAPTER.validate_python({"role": "user", "seq": 1, "id": msg_id, "at": _utc_now(), "content": content})

    with patch("hindsight_api.engine.sessions.turns.get_config", return_value=SimpleNamespace(**_TEXT_SEARCH_SETTINGS)):
        await store.append(conn, bank_id, session_id, [turn], index_tool_output=True)
        await store.message_id_at(conn, bank_id, session_id, 1)
        await store.stored_ids(conn, bank_id, session_id, [msg_id])
        await store.read(bank_id, session_id, from_seq=1, to_seq=5, limit=10)
        await store.search(bank_id, TurnSearch(query="invoice", limit=5, session_ids=[session_id]))
        await store.drop_up_to(bank_id, session_id, 5, ids_kept=2)
        await store.delete_session(conn, bank_id, session_id)
        async for _ in iter_store_turn_rows(store, conn, bank_id):
            pass

    _assert_turn_store_binds(conn, (bank_id, session_id), msg_id, content)


@pytest.mark.asyncio
async def test_poll_locks_session_before_thoughts_and_rereads_acked():
    bank_id, session_id = str(uuid.uuid4()), str(uuid.uuid4())
    # Simulate a concurrent append advancing acked_thought before _poll takes the lock.
    rows = iter([{"acked_thought": n, "settings": "{}", "pending": None, "checking_since": None} for n in (0, 1)])
    undelivered, after_bump = _make_thought(seq=1, number=1), _make_thought(seq=2, number=2)

    def _fetch(query, args):
        if "FOR UPDATE" not in query:
            return [{"thought": undelivered.model_dump_json()}]
        assert args[2] == 1
        return [{"thought": after_bump.model_dump_json()}]

    conn = _RecordingConn("oracle", fetch=_fetch, fetchrow=lambda _q, _a: next(rows))
    engine, _ = _make_engine(conn)

    res = await SessionService(engine)._poll(bank_id, session_id, ack=None)

    lock_calls = [c for c in conn.calls if "FOR UPDATE" in c[1]]
    assert len(lock_calls) == 2
    assert "sessions" in lock_calls[0][1]
    assert "session_moments" not in lock_calls[0][1]
    assert "session_moments" in lock_calls[1][1]
    for _, _, args in lock_calls:
        _assert_literal_str(args[0], bank_id)
        _assert_literal_str(args[1], session_id)
    assert [t.number for t in res.thoughts] == [2]


@pytest.mark.asyncio
async def test_poll_returns_empty_if_session_deleted_before_lock():
    bank_id, session_id = str(uuid.uuid4()), str(uuid.uuid4())
    rows = iter([{"acked_thought": 0, "settings": "{}", "pending": None, "checking_since": None}, None])
    conn = _RecordingConn(
        "postgresql",
        fetch=lambda _q, _a: [{"thought": _make_thought(1, 1).model_dump_json()}],
        fetchrow=lambda _q, _a: next(rows),
    )
    engine, _ = _make_engine(conn)

    res = await SessionService(engine)._poll(bank_id, session_id, ack=1)

    assert res.thoughts == []
    assert res.checking is False
    assert not any("session_moments" in q and "FOR UPDATE" in q for _, q, _ in conn.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_service_sql_wraps_uuid_identifiers_consistently(backend_type: str):
    bank_id, session_id, doc_id, msg_id = (str(uuid.uuid4()) for _ in range(4))
    now = _utc_now()
    row = _session_row(session_id, doc_id, now)
    conn = _RecordingConn(
        backend_type,
        fetchrow=lambda q, _a: _ZERO_COUNTS if "COUNT(*)" in q else row,
        fetchval=lambda q, _a: "{}" if "SELECT settings" in q else (1 if "SELECT 1" in q else None),
    )
    engine, cfg = _make_engine(conn)
    turns = MagicMock(
        stored_ids=AsyncMock(return_value=set()),
        append=AsyncMock(),
        message_id_at=AsyncMock(return_value=msg_id),
        delete_session=AsyncMock(),
    )
    service = SessionService(engine, turns=turns)
    rc = RequestContext(internal=True)
    req = SessionAppendRequest(
        session=SessionOptions(document_id=doc_id, document=False, thoughts=False),
        messages=[SessionMessage(id=msg_id, role="user", content="hello")],
        turn_end=True,
    )

    with patch("hindsight_api.engine.sessions.service.get_config", return_value=cfg):
        await service.append(bank_id, session_id, req, request_context=rc)
        await service._queue_sync(bank_id, session_id, rc, now=True)
        await service.get(bank_id, session_id, request_context=rc)
        await service.update(bank_id, session_id, SessionUpdateRequest(document=True), request_context=rc)
        await service.list(bank_id, q=session_id, request_context=rc)
        await service.delete(bank_id, session_id, request_context=rc)
        await service._from_this_session(bank_id, session_id, ["m1"], rc)
        await _thoughts(conn, SessionKey(bank_id, session_id), after=0)
        await _recent_thoughts(conn, bank_id, session_id, now)
        await _thoughts_numbered(conn, bank_id, [1], session_id)
        await _save_thoughts(conn, bank_id, session_id, [_make_thought(1, 1)])
        await _recent_moments(conn, bank_id, session_id)
        await _add_moments(conn, SessionKey(bank_id, session_id), [], None)

    _assert_service_sql_binds(conn, (bank_id, session_id), doc_id, msg_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(("backend", "maximum"), [("postgresql", 2_147_483_647), ("oracle", 9_999_999_999)])
async def test_session_search_respects_the_thought_column_range(backend, maximum):
    conn = _RecordingConn(backend)
    for number in (maximum, maximum + 1):
        query = f"#{number}"
        await fetch_session_list(conn, "bank", SessionListQuery(q=query))
        totals, page = conn.calls[-2:]
        expected = ("bank", f"%{query}%")
        if number == maximum:
            expected += (number,)
        assert totals[2] == expected
        assert page[2] == (*expected, 50, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("suffix", "clob"), [("", False), ("x", True)])
async def test_session_search_binds_the_escaped_pattern_as_a_lob_past_4000_bytes(suffix: str, clob: bool) -> None:
    conn = _RecordingConn("oracle")
    await fetch_session_list(conn, "bank", SessionListQuery(q="é" * 1_999 + suffix))
    for _, sql, args in conn.calls:
        assert _needs_clob_lob(_convert_arg(args[1])) is clob
        assert ("TO_CLOB(LOWER(session_id))" in sql) is clob


@pytest.mark.asyncio
@pytest.mark.parametrize("column,limit", [("SESSION_ID", 256), ("DOCUMENT_ID", 512)])
async def test_oracle_byte_limits_preserve_character_schemas(column, limit):
    from hindsight_api.extensions import OperationValidationError

    conn = SimpleNamespace(backend_type="oracle", fetch=AsyncMock())
    await _validate_session_ids(conn, "é" * 128, "é" * 256)
    conn.fetch.assert_not_awaited()

    conn.fetch.return_value = [{"column_name": column, "data_length": limit}]
    with pytest.raises(OperationValidationError, match=column.lower()) as exc:
        await _validate_session_ids(conn, "é" * 256, "é" * 512)
    assert exc.value.status_code == 422

    conn.fetch.return_value = []
    await _validate_session_ids(conn, "é" * 256, "é" * 512)
    assert "char_used = 'B'" in conn.fetch.await_args.args[0]


@pytest.mark.asyncio
async def test_the_oracle_session_sweep_runs_on_the_real_guarded_config(monkeypatch):
    """The Oracle tick must read the server default without the guarded config, which refuses it."""
    import hindsight_api.engine.maintenance as maintenance
    from hindsight_api.config import StaticConfigProxy

    raw = replace(_get_raw_config(), enable_sessions=True, mental_model_refresh_tick_seconds=0)
    monkeypatch.setattr(maintenance, "_is_oracle", lambda: True)
    monkeypatch.setattr(maintenance, "get_config", lambda: StaticConfigProxy(raw))
    engine = AsyncMock()
    engine._tenant_extension.list_tenants.return_value = []
    engine._tenant_extension.get_tenant_config.return_value = {}
    loop = maintenance.MaintenanceLoop(engine)
    loop._oracle_retention._bank_days = AsyncMock(return_value={})
    loop._oracle_retention.purge = AsyncMock()

    await loop._tick()

    assert [c.args[0] for c in loop._oracle_retention.purge.await_args_list] == ["session_moments", "session_turns"]


@pytest.mark.asyncio
async def test_oracle_default_schema_does_not_bypass_a_tenants_retention(monkeypatch):
    from hindsight_api.engine import retention
    from hindsight_api.engine.maintenance import MaintenanceLoop
    from hindsight_api.extensions.tenant import Tenant
    from hindsight_api.schema_context import _current_schema

    conn = AsyncMock()
    conn.fetchval.return_value = "ARCHIVE"

    @asynccontextmanager
    async def acquire(*args, **kwargs):
        yield conn

    monkeypatch.setattr(retention, "acquire_with_retry", acquire)
    engine = AsyncMock()
    engine._tenant_extension.list_tenants.return_value = [Tenant(schema="ARCHIVE", tenant_id="archive")]

    async def overrides(context):
        return {"session_retention_days": 0} if context.tenant_id == "archive" else {}

    engine._tenant_extension.get_tenant_config.side_effect = overrides
    sweep = MaintenanceLoop(engine)._oracle_retention
    sweep._bank_days = AsyncMock(return_value={"custom": 5})
    visited = []

    async def purge(table, column, cutoff, window):
        visited.append((_current_schema.get(), table, window.banks))

    sweep.purge = purge
    await sweep.run(replace(_get_raw_config(), database_schema="public"))
    assert visited == [("ARCHIVE", table, ["custom"]) for table in ("session_moments", "session_turns")]
    assert "SESSION_USER" in conn.fetchval.await_args.args[0]

    visited.clear()
    conn.fetchval.side_effect = RuntimeError("lookup failed")
    await sweep.run(replace(_get_raw_config(), database_schema="public"))
    assert visited == []

    conn.fetchval.side_effect = None
    engine._tenant_extension.list_tenants.return_value.append(Tenant(schema="public", tenant_id="other"))
    await sweep.run(replace(_get_raw_config(), database_schema="public"))
    assert visited == []


@pytest.mark.asyncio
async def test_oracle_retention_rechecks_each_tenant_and_batch():
    from hindsight_api.engine.maintenance import MaintenanceLoop
    from hindsight_api.extensions.tenant import Tenant
    from hindsight_api.schema_context import _current_schema

    engine = AsyncMock()
    days = {"first": 7, "second": 7}
    engine._tenant_extension.list_tenants.return_value = [Tenant(schema=name, tenant_id=name) for name in days]

    async def overrides(context):
        return {"session_retention_days": days[context.tenant_id]}

    engine._tenant_extension.get_tenant_config.side_effect = overrides
    sweep = MaintenanceLoop(engine)._oracle_retention
    sweep._bank_days = AsyncMock(return_value={})
    visited = []

    async def delete(table, column, args, window):
        visited.append((_current_schema.get(), table))
        days.update(first=0, second=0)
        return args[1] if len(visited) == 1 else 0

    sweep._delete_batch = delete
    await sweep.run(replace(_get_raw_config(), database_schema="first"))
    assert visited == [("first", "session_moments")]
