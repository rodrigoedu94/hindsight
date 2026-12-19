"""Offline regression tests for Oracle session transfer export/import (LIN-665).

Covers:
1. ``_iter_session_seq_pages`` (``session_turns`` / ``session_moments``) and
   ``_iter_bank_row_pages("sessions")`` preserving UUID-shaped ``bank_id`` and
   ``session_id`` binds as ``VARCHAR2`` (``str``) instead of ``RAW(16)`` across
   multi-page keyset pagination through the real ``OracleConnection`` adapter.
2. ``import_bank`` forwarding ``data/session_moments.json`` and ``data/sessions.json``
   UUIDs into ``_replay_documents(..., keep_unit_ids=...)`` and remapping
   ``record.trace.memories[].id``, ``thought.memory_ids``,
   ``thought.trace.memories[].id``, ``thought.source.document_id``, and
   ``sessions.watch_state.sent_memories`` after replay.
3. Remapped ``session_moments`` JSON payloads writing cleanly via ``_restore_rows``
   on both Oracle (``CLOB``) and PostgreSQL (``JSONB``, ``serialized`` & ``decoded``)
   without double-encoding.
"""

from __future__ import annotations

import io
import json
import zipfile
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleBackend, OracleConnection
from hindsight_api.engine.transfer import export as export_mod
from hindsight_api.engine.transfer import importer as importer_mod
from hindsight_api.engine.transfer.schema import SCHEMA_VERSION, TransferManifest, TransferScopeManifest

_NOW = datetime(2026, 12, 19, 4, 0, tzinfo=UTC)
_UUID_BANK = "550e8400-e29b-41d4-a716-446655440000"
_UUID_SESSION_1 = "11111111-1111-4111-8111-111111111111"
_UUID_SESSION_2 = "22222222-2222-4222-8222-222222222222"
_UUID_FACT_OLD = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
_UUID_FACT_NEW = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
_UUID_OBS_OLD = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
_UUID_OBS_NEW = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
_UUID_MISSING = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
_UUID_DOC_OLD = "660e8400-e29b-41d4-a716-446655440001"
_UUID_DOC_NEW = "770e8400-e29b-41d4-a716-446655440002"
_UUID_MSG = "880e8400-e29b-41d4-a716-446655440003"
_UNIT_MAP = {_UUID_FACT_OLD: _UUID_FACT_NEW, _UUID_OBS_OLD: _UUID_OBS_NEW}
_DOC_MAP = {_UUID_DOC_OLD: _UUID_DOC_NEW}


def _oracle_cols(*specs: tuple[str, str]) -> list[tuple[str, str, str]]:
    return [(name, name.upper(), dtype) for name, dtype in specs]


_ORACLE_TABLE_COLUMNS: dict[str, list[tuple[str, str, str]]] = {
    "sessions": _oracle_cols(
        ("bank_id", "varchar2"),
        ("session_id", "varchar2"),
        ("document_id", "varchar2"),
        ("watch_state", "clob"),
        ("save_plan", "clob"),
        ("checking_since", "timestamp(6) with time zone"),
        ("pending_since", "timestamp(6) with time zone"),
    ),
    "session_turns": _oracle_cols(
        ("bank_id", "varchar2"),
        ("session_id", "varchar2"),
        ("seq", "number"),
        ("role", "varchar2"),
        ("created_at", "timestamp(6) with time zone"),
        ("text", "clob"),
        ("data", "clob"),
        ("message_id", "varchar2"),
    ),
    "session_moments": _oracle_cols(
        ("bank_id", "varchar2"),
        ("session_id", "varchar2"),
        ("seq", "number"),
        ("at", "timestamp(6) with time zone"),
        ("thought_seq", "number"),
        ("thought_number", "number"),
        ("record", "clob"),
        ("thought", "clob"),
    ),
}
_PG_MOMENTS_COLUMNS = [
    {"column_name": name, "data_type": dtype}
    for name, dtype in (
        ("bank_id", "text"),
        ("session_id", "text"),
        ("seq", "bigint"),
        ("record", "jsonb"),
        ("thought", "jsonb"),
    )
]


class _SimulatedOracleCursor:
    """Minimal oracledb AsyncCursor recording executed SQL, params, and executemany batches."""

    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state
        self.description: list[tuple[str]] | None = None
        self._rows: list[tuple[Any, ...]] = []
        self.arraysize = self.prefetchrows = 100
        self.rowcount = 0
        self.inputsizes: list[dict[str, Any]] = []

    def setinputsizes(self, **kwargs: Any) -> None:
        self.inputsizes.append(dict(kwargs))

    def close(self) -> None:
        return None

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        captured = dict(params) if params is not None else None
        self._state["executed"].append((query, captured))
        self.description, rows, self.rowcount = self._state["handler"](query, captured)
        self._rows = list(rows)

    async def executemany(self, query: str, rows: list[dict[str, Any]], *, batcherrors: bool = False) -> None:
        self._state["executemany"].append((query, [dict(r) for r in rows], list(self.inputsizes)))
        self.rowcount = len(rows)

    def getbatcherrors(self) -> list[Any]:
        return []

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows.pop(0) if self._rows else None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        rows, self._rows = list(self._rows), []
        return rows


class _SimulatedRawOracleConn:
    def __init__(self, handler: Any) -> None:
        self.version = "23.26.4.1.0"
        self.call_timeout = 0
        self.state: dict[str, Any] = {"executed": [], "executemany": [], "handler": handler}

    def cursor(self) -> _SimulatedOracleCursor:
        return _SimulatedOracleCursor(self.state)

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None


class _SingleConnOracleBackend(OracleBackend):
    def __init__(self, conn: OracleConnection) -> None:
        super().__init__()
        self.conn = conn
        self._ops = OracleOps()

    @property
    def ops(self) -> OracleOps:
        return self._ops

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


class _FakePgConn:
    def __init__(self) -> None:
        self.executes: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, _query: str, *_args: Any) -> list[dict[str, str]]:
        return _PG_MOMENTS_COLUMNS

    async def executemany(self, query: str, rows: list[tuple[Any, ...]]) -> None:
        self.executes.extend((query, row) for row in rows)


@pytest.fixture
def oracle_env(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_oracledb = SimpleNamespace(
        DB_TYPE_CLOB="CLOB",
        DB_TYPE_BLOB="BLOB",
        DB_TYPE_VARCHAR="VARCHAR",
        DB_TYPE_TIMESTAMP_TZ="TSTZ",
        DB_TYPE_NUMBER="NUMBER",
        DatabaseError=RuntimeError,
    )
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", lambda: fake_oracledb)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)


def _assert_varchar_uuid(params: dict[str, Any] | None, key: str, expected: str) -> None:
    assert params is not None
    assert isinstance(params[key], str), f"Expected VARCHAR2 str for :{key}, got {type(params[key]).__name__}"
    assert params[key] == expected


def _assert_varchar_uuids(params: dict[str, Any] | None, pairs: tuple[tuple[str, str], ...]) -> None:
    for key, expected in pairs:
        _assert_varchar_uuid(params, key, expected)


def _make_trace(memories: list[tuple[str, str]], *, answer: str = "", reflect_ms: int = 12) -> dict[str, Any]:
    return {
        "question": "q",
        "context": "c",
        "steps": [],
        "memories": [{"id": mid, "text": text} for mid, text in memories],
        "answer": answer,
        "reflect_ms": reflect_ms,
    }


def _make_thought(
    memory_ids: list[str],
    doc_id: str,
    *,
    quote: str,
    text: str,
    trace_memories: list[tuple[str, str]],
) -> dict[str, Any]:
    return {
        "seq": 1,
        "number": 7,
        "text": text,
        "trigger": "request",
        "memory_ids": memory_ids,
        "source": {"document_id": doc_id, "quote": quote},
        "trace": _make_trace(trace_memories, answer=text, reflect_ms=20),
        "created_at": _NOW.isoformat(),
    }


def _make_record(outcome: str, *, trigger: str = "work", moment: str = "run", **extra: Any) -> dict[str, Any]:
    return {"at": _NOW.isoformat(), "trigger": trigger, "moment": moment, "outcome": outcome, **extra}


def _moment_row(
    seq: int, record: Any, thought: Any, *, thought_seq: int | None = None, thought_number: int | None = None
) -> dict[str, Any]:
    return {
        "bank_id": _UUID_BANK,
        "session_id": _UUID_SESSION_1,
        "seq": seq,
        "at": _NOW.isoformat(),
        "thought_seq": thought_seq,
        "thought_number": thought_number,
        "record": record,
        "thought": thought,
    }


def _archive_moments() -> list[dict[str, Any]]:
    silent_rec = _make_record("silent", trace=_make_trace([(_UUID_FACT_OLD, "fact")]))
    thought_rec = _make_record("thought", trigger="request", moment="ask", thought_number=7)
    thought = _make_thought(
        [_UUID_FACT_OLD, _UUID_OBS_OLD, _UUID_MISSING],
        _UUID_DOC_OLD,
        quote="the rule",
        text="Remember the rule.",
        trace_memories=[(_UUID_FACT_OLD, "fact"), (_UUID_OBS_OLD, "obs")],
    )
    return [
        _moment_row(1, json.dumps(silent_rec), None),
        _moment_row(2, json.dumps(thought_rec), json.dumps(thought), thought_seq=1, thought_number=7),
    ]


def _build_session_bank_archive() -> bytes:
    manifest = TransferManifest(
        schema_version=SCHEMA_VERSION,
        source_bank_id=_UUID_BANK,
        exported_at=_NOW,
        archive_type="bank",
        scope=TransferScopeManifest(data=True, bank_config=False, history=False),
        bank_rows_json_encoding="serialized",
    )
    session = {
        "bank_id": _UUID_BANK,
        "session_id": _UUID_SESSION_1,
        "document_id": _UUID_DOC_OLD,
        "watch_state": json.dumps({"goal": "check", "sent_memories": [_UUID_FACT_OLD]}),
        "save_plan": json.dumps({"to_seq": 1}),
        "checking_since": _NOW.isoformat(),
        "pending_since": _NOW.isoformat(),
    }
    turn = {
        "bank_id": _UUID_BANK,
        "session_id": _UUID_SESSION_1,
        "seq": 1,
        "role": "user",
        "created_at": _NOW.isoformat(),
        "text": _UUID_MSG,
        "data": json.dumps({"id": _UUID_MSG}),
        "message_id": _UUID_MSG,
    }
    payloads = {
        "manifest.json": manifest.model_dump_json(),
        "knowledge_pages.json": "[]",
        "data/sessions.json": json.dumps([session]),
        "data/session_turns.json": json.dumps([turn]),
        "data/session_moments.json": json.dumps(_archive_moments()),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in payloads.items():
            zf.writestr(name, content)
    return buf.getvalue()


class _OracleBankRestoreHandler:
    """Simulated Oracle cursor handler for offline import_bank session restore."""

    def __init__(self) -> None:
        self.stored_internal_id: bytes | None = None

    def __call__(
        self, query: str, params: dict[str, Any] | None
    ) -> tuple[list[tuple[str]], list[tuple[Any, ...]], int]:
        upper = query.upper()
        if "FROM ALL_TAB_COLUMNS" in upper:
            assert params is not None
            cols = _ORACLE_TABLE_COLUMNS[str(params["1"]).lower()]
            return [("COLUMN_NAME",), ("DB_COLUMN_NAME",), ("DATA_TYPE",)], cols, len(cols)
        if "INSERT INTO BANKS" in upper:
            _assert_varchar_uuid(params, "1", _UUID_BANK)
            assert params is not None
            assert isinstance(params["5"], bytes)
            self.stored_internal_id = params["5"]
            return [], [], 1
        if "SELECT INTERNAL_ID FROM BANKS" in upper:
            _assert_varchar_uuid(params, "1", _UUID_BANK)
            assert self.stored_internal_id is not None
            return [("INTERNAL_ID",)], [(self.stored_internal_id,)], 1
        if any(tok in upper for tok in ("WHERE BANK_ID = :1", "WHERE ALIAS = :1")):
            _assert_varchar_uuid(params, "1", _UUID_BANK)
            return [("1",)], [], 0
        return [], [], 0


def _patch_import_deps(monkeypatch: pytest.MonkeyPatch, captured_keep_unit_ids: set[str]) -> None:
    async def _fake_replay_documents(*_args: Any, keep_unit_ids: set[str], **_kwargs: Any):
        captured_keep_unit_ids.update(keep_unit_ids)
        return importer_mod.ImportResult(
            documents_imported=1,
            facts_imported=1,
            observations_imported=1,
            remapped_document_ids=_DOC_MAP,
            remapped_unit_ids={k: v for k, v in _UNIT_MAP.items() if k in keep_unit_ids},
        )

    async def _noop(*_args: Any, **_kwargs: Any):
        return None

    fake_memories = SimpleNamespace(ensure_bank_storage=_noop, store_owned_for=lambda _bank_id: False)
    for target, replacement in (
        ("hindsight_api.engine.memories.get_memories", lambda: fake_memories),
        ("hindsight_api.engine.retain.bank_utils.create_bank_vector_indexes", _noop),
        ("hindsight_api.engine.db._oracle_helpers.maybe_gather_oracle_post_load_stats", _noop),
    ):
        monkeypatch.setattr(target, replacement)
    monkeypatch.setattr(importer_mod, "_replay_documents", _fake_replay_documents)
    monkeypatch.setattr(importer_mod, "assert_job_bank_alive", _noop)
    monkeypatch.setattr(importer_mod, "assert_job_bank_alive_on_pool", _noop)


def _collect_insert_batches(raw_conn: _SimulatedRawOracleConn) -> dict[str, list[dict[str, Any]]]:
    batches: dict[str, list[dict[str, Any]]] = {}
    for query, rows, _inputsizes in raw_conn.state["executemany"]:
        upper = query.upper()
        for table in ("SESSION_MOMENTS", "SESSION_TURNS", "SESSIONS"):
            if f"INSERT INTO {table} " in upper:
                batches[table.lower()] = rows
    return batches


def _assert_restored_batches(raw_conn: _SimulatedRawOracleConn) -> None:
    batches = _collect_insert_batches(raw_conn)
    session_row = batches["sessions"][0]
    _assert_varchar_uuids(session_row, (("1", _UUID_BANK), ("2", _UUID_SESSION_1), ("3", _UUID_DOC_NEW)))
    assert json.loads(session_row["4"]) == {"goal": "check", "sent_memories": [_UUID_FACT_NEW]}

    _assert_varchar_uuids(
        batches["session_turns"][0],
        (("1", _UUID_BANK), ("2", _UUID_SESSION_1), ("6", _UUID_MSG), ("8", _UUID_MSG)),
    )
    moment_rows = batches["session_moments"]
    assert len(moment_rows) == 2
    for row in moment_rows:
        _assert_varchar_uuids(row, (("1", _UUID_BANK), ("2", _UUID_SESSION_1)))
    assert [m["id"] for m in json.loads(moment_rows[0]["7"])["trace"]["memories"]] == [_UUID_FACT_NEW]
    assert moment_rows[0]["8"] is None
    thought_1 = json.loads(moment_rows[1]["8"])
    assert thought_1["memory_ids"] == [_UUID_FACT_NEW, _UUID_OBS_NEW, _UUID_MISSING]
    assert thought_1["source"] == {"document_id": _UUID_DOC_NEW, "quote": "the rule"}
    assert [m["id"] for m in thought_1["trace"]["memories"]] == [_UUID_FACT_NEW, _UUID_OBS_NEW]


def _make_seq_page_handler(table: str, pages: list[list[tuple[Any, ...]]]):
    call_idx = 0

    def _handler(query: str, params: dict[str, Any] | None):
        nonlocal call_idx
        assert f"FROM {table.upper()}" in query.upper()
        assert params is not None
        _assert_varchar_uuid(params, "1", _UUID_BANK)
        if call_idx == 0:
            assert params["2"] == 2
        else:
            _assert_varchar_uuid(params, "2", _UUID_SESSION_1)
            assert params["3"] == 2
            assert params["4"] == 2
        rows = pages[call_idx]
        call_idx += 1
        return [("BANK_ID",), ("SESSION_ID",), ("SEQ",), ("SEARCH_VECTOR",)], rows, len(rows)

    return _handler


@pytest.mark.asyncio
@pytest.mark.parametrize("table", ["session_turns", "session_moments"])
async def test_iter_session_seq_pages_binds_uuid_bank_and_session_as_varchar_on_oracle(
    oracle_env: None, monkeypatch: pytest.MonkeyPatch, table: str
) -> None:
    monkeypatch.setattr(export_mod, "_ROW_PAGE", 2)
    pages = [
        [(_UUID_BANK, _UUID_SESSION_1, 1, "ignored_sv"), (_UUID_BANK, _UUID_SESSION_1, 2, "ignored_sv")],
        [(_UUID_BANK, _UUID_SESSION_2, 1, None)],
    ]
    raw_conn = _SimulatedRawOracleConn(_make_seq_page_handler(table, pages))
    collected = [
        r
        async for page in export_mod._iter_session_seq_pages(OracleConnection(raw_conn), _UUID_BANK, table)
        for r in page
    ]
    assert [(r["session_id"], r["seq"]) for r in collected] == [
        (_UUID_SESSION_1, 1),
        (_UUID_SESSION_1, 2),
        (_UUID_SESSION_2, 1),
    ]
    assert all("search_vector" not in r for r in collected)
    assert len(raw_conn.state["executed"]) == 2


@pytest.mark.asyncio
async def test_iter_bank_row_pages_sessions_binds_uuid_bank_and_session_as_varchar_on_oracle(
    oracle_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(export_mod, "_ROW_PAGE", 1)
    pages = [[(_UUID_BANK, _UUID_SESSION_1, _UUID_DOC_OLD)], [(_UUID_BANK, _UUID_SESSION_2, _UUID_DOC_NEW)], []]
    cursors = [None, _UUID_SESSION_1, _UUID_SESSION_2]
    call_idx = 0

    def _handler(query: str, params: dict[str, Any] | None):
        nonlocal call_idx
        assert "FROM SESSIONS" in query.upper()
        _assert_varchar_uuid(params, "1", _UUID_BANK)
        if cursors[call_idx] is not None:
            _assert_varchar_uuid(params, "2", cursors[call_idx])
        rows = pages[call_idx]
        call_idx += 1
        return [("BANK_ID",), ("SESSION_ID",), ("DOCUMENT_ID",)], rows, len(rows)

    raw_conn = _SimulatedRawOracleConn(_handler)
    collected = [
        r
        async for page in export_mod._iter_bank_row_pages(OracleConnection(raw_conn), "sessions", _UUID_BANK)
        for r in page
    ]
    assert [r["session_id"] for r in collected] == [_UUID_SESSION_1, _UUID_SESSION_2]
    assert len(raw_conn.state["executed"]) == 3


def test_imported_session_moments_remaps_record_and_thought_references() -> None:
    repeat_rec = _make_record(
        "repeat",
        moment="edit",
        thought="plain repeat text",
        trace=_make_trace([(_UUID_FACT_OLD, "fact text"), (_UUID_MISSING, "deleted fact")]),
    )
    thought_payload = _make_thought(
        [_UUID_FACT_OLD, _UUID_OBS_OLD, _UUID_MISSING],
        _UUID_DOC_OLD,
        quote="floor rounding",
        text="Use floor rounding.",
        trace_memories=[(_UUID_FACT_OLD, "fact"), (_UUID_OBS_OLD, "obs")],
    )
    rows = [
        _moment_row(1, json.dumps(repeat_rec), None),
        _moment_row(
            2, _make_record("thought", trigger="request", moment="ask", thought_number=7), json.dumps(thought_payload)
        ),
    ]
    remapped = list(importer_mod._imported_session_moments(rows, _UNIT_MAP, _DOC_MAP))

    first_record = remapped[0]["record"]
    assert isinstance(first_record, dict)
    assert first_record["thought"] == "plain repeat text"
    assert [m["id"] for m in first_record["trace"]["memories"]] == [_UUID_FACT_NEW, _UUID_MISSING]
    assert remapped[0]["thought"] is None

    second_thought = remapped[1]["thought"]
    assert isinstance(second_thought, dict)
    assert second_thought["memory_ids"] == [_UUID_FACT_NEW, _UUID_OBS_NEW, _UUID_MISSING]
    assert second_thought["source"] == {"document_id": _UUID_DOC_NEW, "quote": "floor rounding"}
    assert [m["id"] for m in second_thought["trace"]["memories"]] == [_UUID_FACT_NEW, _UUID_OBS_NEW]


def test_imported_sessions_remaps_watch_state_sent_memories_and_document_id() -> None:
    rows = [
        {
            "session_id": _UUID_SESSION_1,
            "document_id": _UUID_DOC_OLD,
            "watch_state": json.dumps({"goal": "ship fix", "sent_memories": [_UUID_FACT_OLD, _UUID_MISSING]}),
            "save_plan": {"to_seq": 3},
            "checking_since": _NOW.isoformat(),
            "pending_since": _NOW.isoformat(),
        }
    ]
    out = list(importer_mod._imported_sessions(rows, _DOC_MAP, unit_id_map={_UUID_FACT_OLD: _UUID_FACT_NEW}))[0]
    assert out["document_id"] == _UUID_DOC_NEW
    assert out["save_plan"] is None
    assert out["checking_since"] is None
    assert out["pending_since"] is None
    assert out["watch_state"] == {"goal": "ship fix", "sent_memories": [_UUID_FACT_NEW, _UUID_MISSING]}


@pytest.mark.asyncio
async def test_import_bank_preserves_session_unit_ids_and_remaps_moments_on_oracle(
    oracle_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_keep_unit_ids: set[str] = set()
    _patch_import_deps(monkeypatch, captured_keep_unit_ids)
    raw_conn = _SimulatedRawOracleConn(_OracleBankRestoreHandler())
    backend = _SingleConnOracleBackend(OracleConnection(raw_conn))

    async def _resolve_config():
        return SimpleNamespace()

    result = await importer_mod.import_bank(
        backend=backend,
        embeddings_model=None,
        entity_resolver=None,
        resolve_config=_resolve_config,
        format_date_fn=str,
        archive=_build_session_bank_archive(),
        target_bank_id=_UUID_BANK,
    )

    assert result.sessions_imported == 1
    assert {_UUID_FACT_OLD, _UUID_OBS_OLD, _UUID_MISSING} <= captured_keep_unit_ids
    _assert_restored_batches(raw_conn)


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["serialized", "decoded"])
async def test_restore_rows_session_moments_remapped_json_for_pg_serialized_and_decoded(
    monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: False)
    conn = _FakePgConn()
    record_obj = {"outcome": "thought", "trace": {"memories": [{"id": _UUID_FACT_OLD, "text": "f"}]}}
    thought_obj = {
        "memory_ids": [_UUID_FACT_OLD],
        "source": {"document_id": _UUID_DOC_OLD, "quote": "q"},
        "trace": {"memories": [{"id": _UUID_OBS_OLD, "text": "o"}]},
    }
    encode = json.dumps if encoding == "serialized" else dict
    row = {
        "bank_id": _UUID_BANK,
        "session_id": _UUID_SESSION_1,
        "seq": 1,
        "record": encode(record_obj),
        "thought": encode(thought_obj),
    }
    remapped = importer_mod._imported_session_moments([row], _UNIT_MAP, _DOC_MAP)

    assert await importer_mod._restore_rows(conn, "session_moments", remapped, bank_rows_json_encoding=encoding) == 1
    sql, values = conn.executes[0]
    assert "$4::jsonb" in sql
    assert "$5::jsonb" in sql
    assert json.loads(values[3]) == {
        "outcome": "thought",
        "trace": {"memories": [{"id": _UUID_FACT_NEW, "text": "f"}]},
    }
    assert json.loads(values[4]) == {
        "memory_ids": [_UUID_FACT_NEW],
        "source": {"document_id": _UUID_DOC_NEW, "quote": "q"},
        "trace": {"memories": [{"id": _UUID_OBS_NEW, "text": "o"}]},
    }
