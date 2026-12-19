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

import asyncio
import io
import json
import zipfile
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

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


class _SimulatedOracleCursor:
    """Minimal oracledb AsyncCursor recording executed SQL, params, and executemany batches."""

    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state
        self.description: list[tuple[str]] | None = None
        self._rows: list[tuple[Any, ...]] = []
        self.arraysize = 100
        self.prefetchrows = 100
        self.rowcount = 0
        self.inputsizes: list[dict[str, Any]] = []

    def setinputsizes(self, **kwargs: Any) -> None:
        self.inputsizes.append(dict(kwargs))

    def close(self) -> None:
        return None

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        captured_params = dict(params) if params is not None else None
        self._state["executed"].append((query, captured_params))
        desc, rows, rowcount = self._state["handler"](query, captured_params)
        self.description = desc
        self._rows = list(rows)
        self.rowcount = rowcount

    async def executemany(self, query: str, rows: list[dict[str, Any]], *, batcherrors: bool = False) -> None:
        self._state["executemany"].append((query, [dict(r) for r in rows], list(self.inputsizes)))
        self.rowcount = len(rows)

    def getbatcherrors(self) -> list[Any]:
        return []

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows.pop(0) if self._rows else None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        rows = list(self._rows)
        self._rows.clear()
        return rows


class _SimulatedRawOracleConn:
    """Minimal raw oracledb async connection backed by ``_SimulatedOracleCursor``."""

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
    """Fake OracleBackend wrapping one real ``OracleConnection``."""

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


def _fake_oracledb_module() -> SimpleNamespace:
    return SimpleNamespace(
        DB_TYPE_CLOB="CLOB",
        DB_TYPE_BLOB="BLOB",
        DB_TYPE_VARCHAR="VARCHAR",
        DB_TYPE_TIMESTAMP_TZ="TSTZ",
        DB_TYPE_NUMBER="NUMBER",
        DatabaseError=RuntimeError,
    )


def _assert_varchar_uuid(params: dict[str, Any] | None, key: str, expected: str) -> None:
    assert params is not None
    assert isinstance(params[key], str), f"Expected VARCHAR2 str for :{key}, got {type(params[key]).__name__}"
    assert params[key] == expected


def test_iter_session_seq_pages_binds_uuid_bank_and_session_as_varchar_on_oracle(monkeypatch):
    """Both page 1 and page 2 of _iter_session_seq_pages keep UUID bank_id/session_id as str on Oracle."""
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", _fake_oracledb_module)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    monkeypatch.setattr(export_mod, "_ROW_PAGE", 2)

    for table in ("session_turns", "session_moments"):
        pages = [
            [
                (_UUID_BANK, _UUID_SESSION_1, 1, "ignored_sv"),
                (_UUID_BANK, _UUID_SESSION_1, 2, "ignored_sv"),
            ],
            [
                (_UUID_BANK, _UUID_SESSION_2, 1, None),
            ],
        ]
        call_idx = 0

        def _handler(query: str, params: dict[str, Any] | None, *, _table: str = table, _pages: Any = pages):
            nonlocal call_idx
            assert f"FROM {_table.upper()}" in query.upper()
            _assert_varchar_uuid(params, "1", _UUID_BANK)
            if call_idx == 0:
                assert params is not None and params["2"] == 2
            else:
                _assert_varchar_uuid(params, "2", _UUID_SESSION_1)
                assert params is not None and params["3"] == 2 and params["4"] == 2
            desc = [("BANK_ID",), ("SESSION_ID",), ("SEQ",), ("SEARCH_VECTOR",)]
            rows = _pages[call_idx]
            call_idx += 1
            return desc, rows, len(rows)

        raw_conn = _SimulatedRawOracleConn(_handler)
        oracle_conn = OracleConnection(raw_conn)

        async def _collect(_conn: OracleConnection = oracle_conn, _table: str = table) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            async for page in export_mod._iter_session_seq_pages(_conn, _UUID_BANK, _table):
                out.extend(page)
            return out

        collected = asyncio.run(_collect())
        assert [(r["session_id"], r["seq"]) for r in collected] == [
            (_UUID_SESSION_1, 1),
            (_UUID_SESSION_1, 2),
            (_UUID_SESSION_2, 1),
        ]
        assert all("search_vector" not in r for r in collected)
        assert len(raw_conn.state["executed"]) == 2


def test_iter_bank_row_pages_sessions_binds_uuid_bank_and_session_as_varchar_on_oracle(monkeypatch):
    """Multi-page export of sessions binds UUID bank_id and session_id cursor as str on Oracle."""
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", _fake_oracledb_module)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    monkeypatch.setattr(export_mod, "_ROW_PAGE", 1)

    pages = [
        [(_UUID_BANK, _UUID_SESSION_1, _UUID_DOC_OLD)],
        [(_UUID_BANK, _UUID_SESSION_2, _UUID_DOC_NEW)],
        [],
    ]
    call_idx = 0

    def _handler(query: str, params: dict[str, Any] | None):
        nonlocal call_idx
        assert "FROM SESSIONS" in query.upper()
        _assert_varchar_uuid(params, "1", _UUID_BANK)
        if call_idx == 1:
            _assert_varchar_uuid(params, "2", _UUID_SESSION_1)
        elif call_idx == 2:
            _assert_varchar_uuid(params, "2", _UUID_SESSION_2)
        desc = [("BANK_ID",), ("SESSION_ID",), ("DOCUMENT_ID",)]
        rows = pages[call_idx]
        call_idx += 1
        return desc, rows, len(rows)

    raw_conn = _SimulatedRawOracleConn(_handler)
    oracle_conn = OracleConnection(raw_conn)

    async def _collect() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        async for page in export_mod._iter_bank_row_pages(oracle_conn, "sessions", _UUID_BANK):
            out.extend(page)
        return out

    collected = asyncio.run(_collect())
    assert [r["session_id"] for r in collected] == [_UUID_SESSION_1, _UUID_SESSION_2]
    assert len(raw_conn.state["executed"]) == 3


def test_imported_session_moments_remaps_record_and_thought_references():
    """_imported_session_moments remaps memory_ids, trace.memories[].id, and source.document_id."""
    unit_map = {_UUID_FACT_OLD: _UUID_FACT_NEW, _UUID_OBS_OLD: _UUID_OBS_NEW}
    doc_map = {_UUID_DOC_OLD: _UUID_DOC_NEW}

    rows = [
        {
            "bank_id": _UUID_BANK,
            "session_id": _UUID_SESSION_1,
            "seq": 1,
            "record": json.dumps(
                {
                    "at": _NOW.isoformat(),
                    "trigger": "work",
                    "moment": "edit",
                    "outcome": "repeat",
                    "thought": "plain repeat text",
                    "trace": {
                        "question": "q",
                        "context": "c",
                        "steps": [],
                        "memories": [
                            {"id": _UUID_FACT_OLD, "text": "fact text"},
                            {"id": _UUID_MISSING, "text": "deleted fact"},
                        ],
                        "answer": "a",
                        "reflect_ms": 12,
                    },
                }
            ),
            "thought": None,
        },
        {
            "bank_id": _UUID_BANK,
            "session_id": _UUID_SESSION_1,
            "seq": 2,
            "record": {
                "at": _NOW.isoformat(),
                "trigger": "request",
                "moment": "ask",
                "outcome": "thought",
                "thought_number": 7,
            },
            "thought": json.dumps(
                {
                    "seq": 1,
                    "number": 7,
                    "text": "Use floor rounding.",
                    "trigger": "request",
                    "memory_ids": [_UUID_FACT_OLD, _UUID_OBS_OLD, _UUID_MISSING],
                    "source": {"document_id": _UUID_DOC_OLD, "quote": "floor rounding"},
                    "trace": {
                        "question": "q",
                        "context": "c",
                        "steps": [],
                        "memories": [
                            {"id": _UUID_FACT_OLD, "text": "fact"},
                            {"id": _UUID_OBS_OLD, "text": "obs"},
                        ],
                        "answer": "Use floor rounding.",
                        "reflect_ms": 20,
                    },
                    "created_at": _NOW.isoformat(),
                }
            ),
        },
    ]

    remapped = list(importer_mod._imported_session_moments(rows, unit_map, doc_map))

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


def test_imported_sessions_remaps_watch_state_sent_memories_and_document_id():
    """_imported_sessions remaps document_id and watch_state.sent_memories while dropping in-flight fields."""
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
    out = list(
        importer_mod._imported_sessions(
            rows,
            {_UUID_DOC_OLD: _UUID_DOC_NEW},
            unit_id_map={_UUID_FACT_OLD: _UUID_FACT_NEW},
        )
    )
    assert out[0]["document_id"] == _UUID_DOC_NEW
    assert out[0]["save_plan"] is None
    assert out[0]["checking_since"] is None
    assert out[0]["pending_since"] is None
    assert out[0]["watch_state"] == {"goal": "ship fix", "sent_memories": [_UUID_FACT_NEW, _UUID_MISSING]}


def _build_session_bank_archive() -> bytes:
    buf = io.BytesIO()
    manifest = TransferManifest(
        schema_version=SCHEMA_VERSION,
        source_bank_id=_UUID_BANK,
        exported_at=_NOW,
        archive_type="bank",
        scope=TransferScopeManifest(data=True, bank_config=False, history=False),
        bank_rows_json_encoding="serialized",
    )
    sessions = [
        {
            "bank_id": _UUID_BANK,
            "session_id": _UUID_SESSION_1,
            "document_id": _UUID_DOC_OLD,
            "watch_state": json.dumps({"goal": "check", "sent_memories": [_UUID_FACT_OLD]}),
            "save_plan": json.dumps({"to_seq": 1}),
            "checking_since": _NOW.isoformat(),
            "pending_since": _NOW.isoformat(),
        }
    ]
    turns = [
        {
            "bank_id": _UUID_BANK,
            "session_id": _UUID_SESSION_1,
            "seq": 1,
            "role": "user",
            "created_at": _NOW.isoformat(),
            "text": _UUID_MSG,
            "data": json.dumps({"id": _UUID_MSG}),
            "message_id": _UUID_MSG,
        }
    ]
    moments = [
        {
            "bank_id": _UUID_BANK,
            "session_id": _UUID_SESSION_1,
            "seq": 1,
            "at": _NOW.isoformat(),
            "thought_seq": None,
            "thought_number": None,
            "record": json.dumps(
                {
                    "at": _NOW.isoformat(),
                    "trigger": "work",
                    "moment": "run",
                    "outcome": "silent",
                    "trace": {
                        "question": "q",
                        "context": "c",
                        "steps": [],
                        "memories": [{"id": _UUID_FACT_OLD, "text": "fact"}],
                        "answer": "",
                        "reflect_ms": 5,
                    },
                }
            ),
            "thought": None,
        },
        {
            "bank_id": _UUID_BANK,
            "session_id": _UUID_SESSION_1,
            "seq": 2,
            "at": _NOW.isoformat(),
            "thought_seq": 1,
            "thought_number": 7,
            "record": json.dumps(
                {
                    "at": _NOW.isoformat(),
                    "trigger": "request",
                    "moment": "ask",
                    "outcome": "thought",
                    "thought_number": 7,
                }
            ),
            "thought": json.dumps(
                {
                    "seq": 1,
                    "number": 7,
                    "text": "Remember the rule.",
                    "trigger": "request",
                    "memory_ids": [_UUID_FACT_OLD, _UUID_OBS_OLD, _UUID_MISSING],
                    "source": {"document_id": _UUID_DOC_OLD, "quote": "the rule"},
                    "trace": {
                        "question": "q",
                        "context": "c",
                        "steps": [],
                        "memories": [
                            {"id": _UUID_FACT_OLD, "text": "fact"},
                            {"id": _UUID_OBS_OLD, "text": "obs"},
                        ],
                        "answer": "Remember the rule.",
                        "reflect_ms": 9,
                    },
                    "created_at": _NOW.isoformat(),
                }
            ),
        },
    ]
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("manifest.json", manifest.model_dump_json())
        zf.writestr("knowledge_pages.json", "[]")
        zf.writestr("data/sessions.json", json.dumps(sessions))
        zf.writestr("data/session_turns.json", json.dumps(turns))
        zf.writestr("data/session_moments.json", json.dumps(moments))
    return buf.getvalue()


_ORACLE_TABLE_COLUMNS: dict[str, list[tuple[str, str, str]]] = {
    "sessions": [
        ("bank_id", "BANK_ID", "varchar2"),
        ("session_id", "SESSION_ID", "varchar2"),
        ("document_id", "DOCUMENT_ID", "varchar2"),
        ("watch_state", "WATCH_STATE", "clob"),
        ("save_plan", "SAVE_PLAN", "clob"),
        ("checking_since", "CHECKING_SINCE", "timestamp(6) with time zone"),
        ("pending_since", "PENDING_SINCE", "timestamp(6) with time zone"),
    ],
    "session_turns": [
        ("bank_id", "BANK_ID", "varchar2"),
        ("session_id", "SESSION_ID", "varchar2"),
        ("seq", "SEQ", "number"),
        ("role", "ROLE", "varchar2"),
        ("created_at", "CREATED_AT", "timestamp(6) with time zone"),
        ("text", "TEXT", "clob"),
        ("data", "DATA", "clob"),
        ("message_id", "MESSAGE_ID", "varchar2"),
    ],
    "session_moments": [
        ("bank_id", "BANK_ID", "varchar2"),
        ("session_id", "SESSION_ID", "varchar2"),
        ("seq", "SEQ", "number"),
        ("at", "AT", "timestamp(6) with time zone"),
        ("thought_seq", "THOUGHT_SEQ", "number"),
        ("thought_number", "THOUGHT_NUMBER", "number"),
        ("record", "RECORD", "clob"),
        ("thought", "THOUGHT", "clob"),
    ],
}


class _OracleBankRestoreHandler:
    """Simulated Oracle cursor handler for offline import_bank session restore."""

    def __init__(self) -> None:
        self.stored_internal_id: bytes | None = None

    def __call__(
        self, query: str, params: dict[str, Any] | None
    ) -> tuple[list[tuple[str]], list[tuple[Any, ...]], int]:
        upper = query.upper().strip()
        if upper.startswith("SAVEPOINT "):
            return [], [], 0
        if "FROM ALL_TAB_COLUMNS" in upper:
            assert params is not None
            table = str(params["1"]).lower()
            cols = _ORACLE_TABLE_COLUMNS[table]
            return [("COLUMN_NAME",), ("DB_COLUMN_NAME",), ("DATA_TYPE",)], cols, len(cols)
        if "SELECT 1 FROM BANKS WHERE BANK_ID = :1" in upper or "SELECT 1 FROM BANK_ALIASES WHERE ALIAS = :1" in upper:
            _assert_varchar_uuid(params, "1", _UUID_BANK)
            return [("1",)], [], 0
        if "INSERT INTO BANKS" in upper:
            _assert_varchar_uuid(params, "1", _UUID_BANK)
            assert params is not None and isinstance(params["5"], bytes)
            self.stored_internal_id = params["5"]
            return [], [], 1
        if "SELECT INTERNAL_ID FROM BANKS WHERE BANK_ID = :1" in upper:
            _assert_varchar_uuid(params, "1", _UUID_BANK)
            assert self.stored_internal_id is not None
            return [("INTERNAL_ID",)], [(self.stored_internal_id,)], 1
        return [], [], 0


def test_import_bank_preserves_session_unit_ids_and_remaps_moments_on_oracle(monkeypatch):
    """import_bank keeps session unit ids via keep_unit_ids and remaps moments/sessions into Oracle CLOBs."""
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", _fake_oracledb_module)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)

    captured_keep_unit_ids: set[str] = set()
    replay_mapping = {_UUID_FACT_OLD: _UUID_FACT_NEW, _UUID_OBS_OLD: _UUID_OBS_NEW}

    async def _fake_replay_documents(*_args: Any, keep_unit_ids: set[str], **_kwargs: Any):
        captured_keep_unit_ids.update(keep_unit_ids)
        return importer_mod.ImportResult(
            documents_imported=1,
            facts_imported=1,
            observations_imported=1,
            remapped_document_ids={_UUID_DOC_OLD: _UUID_DOC_NEW},
            remapped_unit_ids={k: v for k, v in replay_mapping.items() if k in keep_unit_ids},
        )

    async def _noop_async(*_args: Any, **_kwargs: Any):
        return None

    fake_memories = SimpleNamespace(
        ensure_bank_storage=_noop_async,
        store_owned_for=lambda _bank_id: False,
    )
    monkeypatch.setattr("hindsight_api.engine.memories.get_memories", lambda: fake_memories)
    monkeypatch.setattr(importer_mod, "_replay_documents", _fake_replay_documents)
    monkeypatch.setattr(importer_mod, "assert_job_bank_alive", _noop_async)
    monkeypatch.setattr(importer_mod, "assert_job_bank_alive_on_pool", _noop_async)
    monkeypatch.setattr("hindsight_api.engine.retain.bank_utils.create_bank_vector_indexes", _noop_async)
    monkeypatch.setattr("hindsight_api.engine.db._oracle_helpers.maybe_gather_oracle_post_load_stats", _noop_async)

    raw_conn = _SimulatedRawOracleConn(_OracleBankRestoreHandler())
    oracle_conn = OracleConnection(raw_conn)
    backend = _SingleConnOracleBackend(oracle_conn)

    async def _resolve_config():
        return SimpleNamespace()

    result = asyncio.run(
        importer_mod.import_bank(
            backend=backend,
            embeddings_model=None,
            entity_resolver=None,
            resolve_config=_resolve_config,
            format_date_fn=lambda d: str(d),
            archive=_build_session_bank_archive(),
            target_bank_id=_UUID_BANK,
        )
    )

    assert result.sessions_imported == 1
    assert {_UUID_FACT_OLD, _UUID_OBS_OLD, _UUID_MISSING} <= captured_keep_unit_ids

    batches_by_table: dict[str, list[dict[str, Any]]] = {}
    for query, rows, _inputsizes in raw_conn.state["executemany"]:
        upper = query.upper()
        for table in ("SESSION_MOMENTS", "SESSION_TURNS", "SESSIONS"):
            if f"INSERT INTO {table} " in upper:
                batches_by_table[table.lower()] = rows
                break

    session_row = batches_by_table["sessions"][0]
    _assert_varchar_uuid(session_row, "1", _UUID_BANK)
    _assert_varchar_uuid(session_row, "2", _UUID_SESSION_1)
    _assert_varchar_uuid(session_row, "3", _UUID_DOC_NEW)
    assert json.loads(session_row["4"]) == {"goal": "check", "sent_memories": [_UUID_FACT_NEW]}

    turn_row = batches_by_table["session_turns"][0]
    _assert_varchar_uuid(turn_row, "1", _UUID_BANK)
    _assert_varchar_uuid(turn_row, "2", _UUID_SESSION_1)
    _assert_varchar_uuid(turn_row, "6", _UUID_MSG)
    _assert_varchar_uuid(turn_row, "8", _UUID_MSG)

    moment_rows = batches_by_table["session_moments"]
    assert len(moment_rows) == 2
    for row in moment_rows:
        _assert_varchar_uuid(row, "1", _UUID_BANK)
        _assert_varchar_uuid(row, "2", _UUID_SESSION_1)

    rec_0 = json.loads(moment_rows[0]["7"])
    assert [m["id"] for m in rec_0["trace"]["memories"]] == [_UUID_FACT_NEW]
    assert moment_rows[0]["8"] is None

    thought_1 = json.loads(moment_rows[1]["8"])
    assert thought_1["memory_ids"] == [_UUID_FACT_NEW, _UUID_OBS_NEW, _UUID_MISSING]
    assert thought_1["source"] == {"document_id": _UUID_DOC_NEW, "quote": "the rule"}
    assert [m["id"] for m in thought_1["trace"]["memories"]] == [_UUID_FACT_NEW, _UUID_OBS_NEW]


def test_restore_rows_session_moments_remapped_json_for_pg_serialized_and_decoded(monkeypatch):
    """Remapped session_moments rows serialize once to JSONB under both archive encodings on PG."""
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: False)

    class _FakePgConn:
        def __init__(self) -> None:
            self.executes: list[tuple[str, tuple[Any, ...]]] = []

        async def fetch(self, _query: str, *_args: Any) -> list[dict[str, str]]:
            return [
                {"column_name": "bank_id", "data_type": "text"},
                {"column_name": "session_id", "data_type": "text"},
                {"column_name": "seq", "data_type": "bigint"},
                {"column_name": "record", "data_type": "jsonb"},
                {"column_name": "thought", "data_type": "jsonb"},
            ]

        async def executemany(self, query: str, rows: list[tuple[Any, ...]]) -> None:
            self.executes.extend((query, row) for row in rows)

    for encoding in ("serialized", "decoded"):
        conn = _FakePgConn()
        record_obj = {"outcome": "thought", "trace": {"memories": [{"id": _UUID_FACT_OLD, "text": "f"}]}}
        thought_obj = {
            "memory_ids": [_UUID_FACT_OLD],
            "source": {"document_id": _UUID_DOC_OLD, "quote": "q"},
            "trace": {"memories": [{"id": _UUID_OBS_OLD, "text": "o"}]},
        }
        row = {
            "bank_id": _UUID_BANK,
            "session_id": _UUID_SESSION_1,
            "seq": 1,
            "record": json.dumps(record_obj) if encoding == "serialized" else dict(record_obj),
            "thought": json.dumps(thought_obj) if encoding == "serialized" else dict(thought_obj),
        }
        remapped = importer_mod._imported_session_moments(
            [row],
            {_UUID_FACT_OLD: _UUID_FACT_NEW, _UUID_OBS_OLD: _UUID_OBS_NEW},
            {_UUID_DOC_OLD: _UUID_DOC_NEW},
        )
        assert (
            asyncio.run(importer_mod._restore_rows(conn, "session_moments", remapped, bank_rows_json_encoding=encoding))
            == 1
        )
        sql, values = conn.executes[0]
        assert "$4::jsonb" in sql and "$5::jsonb" in sql
        assert json.loads(values[3]) == {
            "outcome": "thought",
            "trace": {"memories": [{"id": _UUID_FACT_NEW, "text": "f"}]},
        }
        assert json.loads(values[4]) == {
            "memory_ids": [_UUID_FACT_NEW],
            "source": {"document_id": _UUID_DOC_NEW, "quote": "q"},
            "trace": {"memories": [{"id": _UUID_OBS_NEW, "text": "o"}]},
        }
