"""Regression tests for LIN-499, LIN-501, LIN-504, LIN-502, upstream #7290 and #7388."""

from __future__ import annotations

import asyncio
import threading
import types
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hindsight_api.engine.db.oracle import OracleConnection
from hindsight_api.engine.memories.pg import entity_resolver as entity_resolver_module
from hindsight_api.engine.memories.pg.entity_resolver import (
    EntityResolver,
    _build_cooccurrence_index,
)
from hindsight_api.engine.memories.pg.writes import invalidate_memory


class _NoOracledbCursor:
    def __init__(self) -> None:
        self.executemany_calls: list[tuple[str, list[dict[str, Any]], bool]] = []
        self.execute_calls: list[tuple[str, dict[str, Any]]] = []
        self.inputsizes_calls: list[dict[str, Any]] = []

    def setinputsizes(self, **kwargs: Any) -> None:
        self.inputsizes_calls.append(kwargs)

    async def executemany(self, query: str, params_list: list[dict[str, Any]], batcherrors: bool = False) -> None:
        self.executemany_calls.append((query, list(params_list), batcherrors))

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        self.execute_calls.append((query, params or {}))

    def getbatcherrors(self) -> list[Any]:
        return []

    def close(self) -> None:
        pass


class _FakeLob:
    def __init__(self, lob_type: Any) -> None:
        self.lob_type = lob_type
        self.written: list[Any] = []

    async def write(self, data: Any) -> None:
        self.written.append(data)


class _NoOracledbRawConn:
    def __init__(self) -> None:
        self.call_timeout = 0
        self.cursor_obj = _NoOracledbCursor()
        self.created_lobs: list[_FakeLob] = []

    def cursor(self) -> _NoOracledbCursor:
        return self.cursor_obj

    async def createlob(self, lob_type: Any) -> _FakeLob:
        lob = _FakeLob(lob_type)
        self.created_lobs.append(lob)
        return lob


@pytest.mark.asyncio
async def test_oracle_executemany_does_not_import_oracledb_without_lob_binds() -> None:
    """LIN-504 High 1: non-Oracle callers/tests without oracledb must not fail when no LOB binds exist."""
    raw = _NoOracledbRawConn()
    conn = OracleConnection(raw)

    def _forbid_import() -> Any:
        raise AssertionError("oracledb must not be imported when no LOB types are needed")

    with patch("hindsight_api.engine.db.oracle._import_oracledb", side_effect=_forbid_import):
        await conn.executemany("INSERT INTO t (a, b) VALUES ($1, $2)", [("x", 1), ("y", 2)])
        await conn.executemany(
            "INSERT INTO t (a, b) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            [("x", 1), ("y", 2)],
        )
        await conn.executemany_filtered(
            "INSERT INTO t (a, b) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            [("x", 1)],
            is_ignored_error=lambda _err: False,
        )

    assert len(raw.cursor_obj.executemany_calls) == 3


@pytest.mark.asyncio
async def test_oracle_executemany_ignore_dup_routes_large_bytes_to_temporary_blob() -> None:
    """LIN-504 Low 2: >2 KB bytes payloads use execute() with a temporary DB_TYPE_BLOB, not executemany()."""
    raw = _NoOracledbRawConn()
    conn = OracleConnection(raw)
    fake_oracledb = types.SimpleNamespace(
        DB_TYPE_BLOB="DB_TYPE_BLOB",
        DB_TYPE_CLOB="DB_TYPE_CLOB",
    )
    large_payload = b"x" * 3000

    with patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=fake_oracledb):
        await conn.executemany(
            "INSERT INTO blobs (id, payload) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            [("small-1", b"ok"), ("big-1", large_payload), ("small-2", b"ok2")],
        )

    assert len(raw.cursor_obj.executemany_calls) == 2
    assert raw.cursor_obj.executemany_calls[0][1] == [{"1": "small-1", "2": b"ok"}]
    assert raw.cursor_obj.executemany_calls[1][1] == [{"1": "small-2", "2": b"ok2"}]
    assert len(raw.cursor_obj.execute_calls) == 1
    assert len(raw.created_lobs) == 1
    assert raw.created_lobs[0].lob_type == "DB_TYPE_BLOB"
    assert raw.created_lobs[0].written == [large_payload]
    assert raw.cursor_obj.execute_calls[0][1]["2"] is raw.created_lobs[0]


@pytest.mark.asyncio
async def test_invalidate_memory_locks_unit_for_update_and_orders_unit_entities() -> None:
    """Upstream #7388: invalidate_memory locks the memory_units row first and orders entity reads."""
    calls: list[tuple[str, str]] = []

    class _FakeOps:
        async def delete_unit_links(self, conn: Any, table: str, bank_id: str, unit_ids: list[str]) -> None:
            calls.append(("delete_unit_links", table))

    class _FakeConn:
        backend_type = "postgresql"
        ops = _FakeOps()

        async def fetchval(self, sql: str, *args: Any) -> Any:
            calls.append(("fetchval", sql))
            return "unit-1"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            calls.append(("fetch", sql))
            if "unit_entities" in sql:
                return [{"entity_id": "e1"}, {"entity_id": "e2"}]
            return []

        async def execute(self, sql: str, *args: Any) -> str:
            calls.append(("execute", sql))
            return "DELETE 1"

    with (
        patch("hindsight_api.engine.memories.pg.writes._archive_columns", AsyncMock(return_value="id, bank_id")),
        patch("hindsight_api.engine.memories.pg.links.snapshot_causal_links", AsyncMock(return_value=[])),
        patch("hindsight_api.engine.memories.pg.graph._ops_for", return_value=_FakeOps()),
    ):
        ok = await invalidate_memory(
            conn=_FakeConn(),
            fq_table=lambda name: name,
            bank_id="bank-1",
            unit_id="unit-1",
            reason="retired",
        )

    assert ok is True
    assert calls[0][0] == "fetchval"
    assert "FOR UPDATE" in calls[0][1]
    assert "memory_units" in calls[0][1]
    assert calls[1][0] == "fetch"
    assert "ORDER BY entity_id" in calls[1][1]


@pytest.mark.asyncio
async def test_build_cooccurrence_index_parity_and_offloaded_off_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream #7290: _build_cooccurrence_index preserves exact parity and runs in a worker thread."""
    rows = [
        {"entity_id_1": "e1", "entity_id_2": "e2"},
        {"entity_id_1": "e1", "entity_id_2": "unnamed-a"},
        {"entity_id_1": "unnamed-b", "entity_id_2": "e1"},
        {"entity_id_1": "e3", "entity_id_2": "e1"},
        {"entity_id_1": "e2", "entity_id_2": "e3"},
    ]
    id_to_name = {"e1": "alice", "e2": "bob", "e3": "alice"}

    result = _build_cooccurrence_index(rows, id_to_name)
    assert result.by_entity["e1"] == {"bob", "alice"}
    assert result.by_entity["e2"] == {"alice"}
    assert result.by_entity["e3"] == {"alice", "bob"}
    # e1 has 4 distinct partners (e2, unnamed-a, unnamed-b, e3), e3 has 2 -> max("alice") = 4
    assert result.degree_by_name == {"alice": 4, "bob": 2}

    loop_thread_id = threading.get_ident()
    observed_threads: list[int] = []
    real_build = entity_resolver_module._build_cooccurrence_index

    def _recording_build(cooc_rows: list[Any], mapping: dict[str, str]) -> Any:
        observed_threads.append(threading.get_ident())
        return real_build(cooc_rows, mapping)

    monkeypatch.setattr(entity_resolver_module, "_build_cooccurrence_index", _recording_build)

    conn = MagicMock()

    async def _fake_fetch(sql: str, *args: Any) -> list[dict[str, Any]]:
        if "entity_cooccurrences" in sql:
            return [{"entity_id_1": "e1", "entity_id_2": "e2"}]
        return [
            {
                "id": "e1",
                "canonical_name": "Alice",
                "metadata": {},
                "last_seen": datetime.now(UTC),
                "mention_count": 3,
                "entity_kind": "regular",
            }
        ]

    conn.fetch = AsyncMock(side_effect=_fake_fetch)

    @asynccontextmanager
    async def _acquire(_pool: Any, _conn: Any = None):
        yield conn

    monkeypatch.setattr(entity_resolver_module, "use_or_acquire", _acquire)
    pool = MagicMock()
    pool.ops = MagicMock()
    pool.ops.bulk_insert_entities = AsyncMock(return_value={})
    pool.ops.fetch_missing_entity_ids = AsyncMock(return_value=[])
    resolver = EntityResolver(pool=pool, entity_lookup="full")  # type: ignore[arg-type]

    await resolver.resolve_entities_batch(
        bank_id="bank-1",
        entities_data=[{"text": "Alice", "nearby_entities": []}],
        context="",
        unit_event_date=datetime.now(UTC),
        conn=None,
    )
    assert observed_threads, "_build_cooccurrence_index was not called"
    assert all(tid != loop_thread_id for tid in observed_threads)


def _make_deadlock_retry_engine(memory_uuid: uuid.UUID) -> Any:
    from hindsight_api.engine.memory_engine import MemoryEngine

    class _FakeTxConn:
        @asynccontextmanager
        async def transaction(self):
            yield self

    class _FakeBackend:
        backend_type = "postgresql"
        _wraps_backend = True

        @asynccontextmanager
        async def acquire(self):
            yield _FakeTxConn()

    engine = MemoryEngine.__new__(MemoryEngine)
    engine._initialized = True
    engine._db_backend = _FakeBackend()
    engine._operation_validator = None
    engine._config_resolver = MagicMock()
    engine._config_resolver.resolve_full_config = AsyncMock(
        return_value=types.SimpleNamespace(enable_auto_consolidation=False)
    )
    engine.entity_resolver = MagicMock()
    engine.entity_resolver.snapshot_pending_stats.return_value = None
    engine.entity_resolver.discard_pending_stats = MagicMock()
    engine._delete_stale_observations_for_memories = AsyncMock(return_value=0)
    engine.submit_async_graph_maintenance = AsyncMock()
    engine._submit_refreshes_for_retracted_grounding = AsyncMock()
    engine.get_memory_unit = AsyncMock(return_value={"id": str(memory_uuid), "state": "invalidated"})
    engine._authenticate_tenant = AsyncMock()
    engine._get_backend = AsyncMock(return_value=engine._db_backend)
    engine._ensure_initialized = AsyncMock()
    return engine


@pytest.mark.asyncio
async def test_update_memory_retries_phase2_on_deadlock() -> None:
    """Upstream #7388: transient DeadlockDetectedError during invalidate_memory retries and succeeds."""

    class DeadlockDetectedError(Exception):
        pass

    attempts = 0
    memory_uuid = uuid.uuid4()
    live_record = types.SimpleNamespace(
        id=str(memory_uuid),
        document_id="doc-1",
        text="fact text",
        context="",
        fact_type="world",
        occurred_start=None,
        occurred_end=None,
        event_date=datetime.now(UTC),
        mentioned_at=datetime.now(UTC),
        tags=[],
        entity_ids=[],
        invalidated_at=None,
        invalidation_reason=None,
    )

    class _FakeStore:
        async def get_memories(self, **_kwargs: Any) -> list[Any]:
            return [live_record]

        async def get_archived_memory(self, **_kwargs: Any) -> Any:
            return None

        async def invalidate_memory(self, **_kwargs: Any) -> bool:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise DeadlockDetectedError("deadlock detected")
            return True

    engine = _make_deadlock_retry_engine(memory_uuid)
    with (
        patch("hindsight_api.engine.memories.get_memories", return_value=_FakeStore()),
        patch("hindsight_api.engine.graph_maintenance.enqueue_relink_victims", AsyncMock()),
        patch("hindsight_api.engine.graph_maintenance.enqueue_entity_prune_candidates", AsyncMock()),
        patch("hindsight_api.engine.db_utils.asyncio.sleep", AsyncMock()),
    ):
        result = await engine.update_memory_unit(
            bank_id="bank-1",
            memory_id=str(memory_uuid),
            state="invalidated",
            reason="retired",
            request_context=MagicMock(),
        )

    assert attempts == 2
    assert result == {"id": str(memory_uuid), "state": "invalidated"}
