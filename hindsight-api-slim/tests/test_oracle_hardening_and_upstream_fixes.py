"""Regression tests for LIN-499, LIN-501, LIN-504, LIN-502, upstream #7290 and #7388."""

from __future__ import annotations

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
async def test_mixed_chunk_insert_binds_only_oversized_text_as_temporary_clobs() -> None:
    from hindsight_api.engine.db.ops_oracle import OracleOps

    raw = _NoOracledbRawConn()
    texts = ["", "字" * 12000, "a" * 32767, "b" * 32768, "fim"]
    driver = MagicMock(DB_TYPE_CLOB="DB_TYPE_CLOB")
    with patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=driver):
        await OracleOps().bulk_upsert_chunks(
            OracleConnection(raw),
            "chunks",
            [f"chunk-{idx}" for idx in range(len(texts))],
            ["doc"] * len(texts),
            ["bank"] * len(texts),
            texts,
            list(range(len(texts))),
            ["digest"] * len(texts),
        )

    cursor = raw.cursor_obj
    assert [[row["5"] for row in rows] for _, rows, _ in cursor.executemany_calls] == [[0], [2], [4]]
    assert [params["5"] for _, params in cursor.execute_calls] == [1, 3]
    assert [params["4"] for _, params in cursor.execute_calls] == raw.created_lobs
    assert [lob.lob_type for lob in raw.created_lobs] == ["DB_TYPE_CLOB", "DB_TYPE_CLOB"]
    assert [lob.written for lob in raw.created_lobs] == [[texts[1]], [texts[3]]]


@pytest.mark.asyncio
async def test_invalidate_memory_locks_unit_for_update_and_orders_unit_entities() -> None:
    """Upstream #7388: invalidate_memory locks the memory_units row first and orders entity reads."""
    calls: list[tuple[str, str]] = []

    class _FakeOps:
        async def delete_unit_links(self, conn: Any, table: str, bank_id: str, unit_ids: list[str]) -> None:
            calls.append(("delete_unit_links", table))

    unit_id = str(uuid.uuid4())

    class _FakeConn:
        backend_type = "postgresql"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            calls.append(("fetch", sql))
            if "unit_entities" in sql:
                return [{"unit_id": unit_id, "entity_id": "e1"}, {"unit_id": unit_id, "entity_id": "e2"}]
            return [{"id": unit_id}]

        async def execute(self, sql: str, *args: Any) -> str:
            calls.append(("execute", sql))
            return "DELETE 1"

        async def executemany(self, sql: str, rows: list[tuple]) -> None:
            calls.append(("executemany", sql))
            assert rows[0][2] == ["e1", "e2"]

    with (
        patch("hindsight_api.engine.memories.pg.writes._archive_columns", AsyncMock(return_value="id, bank_id")),
        patch("hindsight_api.engine.memories.pg.links.snapshot_causal_links", AsyncMock(return_value={unit_id: []})),
        patch("hindsight_api.engine.memories.pg.graph._ops_for", return_value=_FakeOps()),
    ):
        ok = await invalidate_memory(
            conn=_FakeConn(), fq_table=str, bank_id="bank-1", unit_id=unit_id, reason="retired"
        )

    assert ok is True
    assert "ORDER BY id FOR UPDATE" in calls[0][1]
    assert "memory_units" in calls[0][1]
    assert "ORDER BY unit_id, entity_id" in calls[2][1]
    assert calls[3][0] == "executemany"
    assert calls[4][0] == "delete_unit_links"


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
        async def fetchrow(self, sql, bank_id):
            assert "FOR NO KEY UPDATE" in sql
            return {"bank_id": bank_id}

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


def _make_live_record(memory_uuid: uuid.UUID) -> Any:
    return types.SimpleNamespace(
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


@pytest.mark.asyncio
async def test_update_memory_restores_pending_stats_on_deadlock_retry() -> None:
    """Goldfish F9: Phase 2 restores captured pending_stats_snapshot on deadlock retry."""
    memory_uuid = uuid.uuid4()
    live_record = _make_live_record(memory_uuid)
    snapshot_token = {"pending": [("e1", 1)]}

    class DeadlockDetectedError(Exception):
        pass

    attempts = 0

    class _DeadlockStore:
        async def get_memories(self, **_kwargs: Any) -> list[Any]:
            return [live_record]

        async def get_archived_memory(self, **_kwargs: Any) -> Any:
            return None

        async def invalidate_memory(self, **_kwargs: Any) -> bool:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise DeadlockDetectedError("deadlock")
            return True

    engine = _make_deadlock_retry_engine(memory_uuid)
    engine.entity_resolver.snapshot_pending_stats.return_value = snapshot_token
    engine.entity_resolver.restore_pending_stats = MagicMock()
    with (
        patch("hindsight_api.engine.memories.get_memories", return_value=_DeadlockStore()),
        patch("hindsight_api.engine.graph_maintenance.enqueue_relink_victims", AsyncMock()),
        patch("hindsight_api.engine.graph_maintenance.enqueue_entity_prune_candidates", AsyncMock()),
        patch("hindsight_api.engine.db_utils.asyncio.sleep", AsyncMock()),
    ):
        await engine.update_memory_unit(
            bank_id="bank-1",
            memory_id=str(memory_uuid),
            state="invalidated",
            reason="retired",
            request_context=MagicMock(),
        )
    assert attempts == 2
    assert engine.entity_resolver.restore_pending_stats.call_count == 2
    engine.entity_resolver.restore_pending_stats.assert_called_with(snapshot_token)


@pytest.mark.asyncio
async def test_update_memory_phase2_does_not_retry_non_deadlock_errors() -> None:
    """Goldfish F3: Phase 2 must not retry TimeoutError/ConnectionError/OSError."""
    memory_uuid = uuid.uuid4()
    live_record = _make_live_record(memory_uuid)
    timeout_attempts = 0

    class _TimeoutStore:
        async def get_memories(self, **_kwargs: Any) -> list[Any]:
            return [live_record]

        async def get_archived_memory(self, **_kwargs: Any) -> Any:
            return None

        async def invalidate_memory(self, **_kwargs: Any) -> bool:
            nonlocal timeout_attempts
            timeout_attempts += 1
            raise TimeoutError("commit reply lost")

    engine = _make_deadlock_retry_engine(memory_uuid)
    with (
        patch("hindsight_api.engine.memories.get_memories", return_value=_TimeoutStore()),
        patch("hindsight_api.engine.graph_maintenance.enqueue_relink_victims", AsyncMock()),
        patch("hindsight_api.engine.graph_maintenance.enqueue_entity_prune_candidates", AsyncMock()),
    ):
        with pytest.raises(TimeoutError, match="commit reply lost"):
            await engine.update_memory_unit(
                bank_id="bank-1",
                memory_id=str(memory_uuid),
                state="invalidated",
                reason="retired",
                request_context=MagicMock(),
            )
    assert timeout_attempts == 1


@pytest.mark.asyncio
async def test_oracle_consolidation_and_stale_obs_use_lock_rows_in_id_order() -> None:
    """Goldfish F1: Oracle consolidation fold and stale-observation sweep lock via lock_rows_in_id_order."""
    from hindsight_api.engine.memories.ora.consolidation import fold_observation_into_twin
    from hindsight_api.engine.memories.pg.writes import delete_stale_observations

    src_b = uuid.UUID("00000000-0000-0000-0000-000000000002")
    src_a = uuid.UUID("00000000-0000-0000-0000-000000000001")
    obs_id = uuid.UUID("00000000-0000-0000-0000-000000000020")
    twin_id = uuid.UUID("00000000-0000-0000-0000-000000000010")

    class _OracleConn:
        backend_type = "oracle"

        def __init__(self) -> None:
            self.executemany_calls: list[tuple[str, list[tuple[Any, ...]]]] = []
            self.fetched_sql: list[str] = []

        async def fetchrow(self, _sql: str, *_args: Any) -> dict[str, Any]:
            return {"text": "obs", "source_memory_ids": [str(src_b), str(src_a)]}

        async def fetch(self, sql: str, *_args: Any) -> list[dict[str, Any]]:
            self.fetched_sql.append(sql)
            if "WHERE id = ANY" in sql:
                return [{"id": src_a}, {"id": src_b}]
            return []

        async def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
            self.executemany_calls.append((sql, list(rows)))

        async def execute(self, _sql: str, *_args: Any) -> None:
            pass

    conn = _OracleConn()
    await fold_observation_into_twin(
        conn=conn,
        fq_table=lambda name: name,
        bank_id="bank-1",
        observation_id=str(obs_id),
        observation_text="obs",
        twin_id=str(twin_id),
        twin_text="twin",
        merged_text="merged",
    )
    assert len(conn.executemany_calls) == 2
    assert conn.executemany_calls[0][1] == [(str(src_a),), (str(src_b),)]
    assert conn.executemany_calls[1][1] == [(str(twin_id),), (str(obs_id),)]
    assert all("FOR UPDATE" not in sql for sql in conn.fetched_sql)

    sweep_conn = _OracleConn()
    with patch("hindsight_api.engine.memories.pg.writes.observations_for_sources", AsyncMock(return_value=[])):
        deleted = await delete_stale_observations(
            conn=sweep_conn,
            ops=MagicMock(),
            fq_table=lambda name: name,
            bank_id="bank-1",
            fact_ids=[src_b, src_a],
        )
    assert deleted == 0
    assert len(sweep_conn.executemany_calls) == 1
    assert sweep_conn.executemany_calls[0][1] == [(str(src_a),), (str(src_b),)]
    assert sweep_conn.fetched_sql == []


@pytest.mark.asyncio
async def test_delete_unit_links_in_order_sorts_globally_across_chunks() -> None:
    """Goldfish F2: link deletes are globally sorted across in_list_limit chunks."""
    from hindsight_api.engine.db._oracle_helpers import LinkDeleteSpec, delete_unit_links_in_order

    u1 = "00000000-0000-0000-0000-000000000001"
    u2 = "00000000-0000-0000-0000-000000000002"
    u3 = "00000000-0000-0000-0000-000000000003"
    chunk_responses = [
        [{"rid": "RID_HIGH", "from_unit_id": u2, "to_unit_id": u3, "link_type": "semantic", "entity_id": None}],
        [{"rid": "RID_LOW", "from_unit_id": u1, "to_unit_id": u3, "link_type": "semantic", "entity_id": None}],
    ]
    deleted_batches: list[list[tuple[Any, ...]]] = []

    class _Conn:
        async def fetch(self, _sql: str, *_args: Any) -> list[dict[str, Any]]:
            return chunk_responses.pop(0)

        async def executemany(self, _sql: str, rows: list[tuple[Any, ...]]) -> None:
            deleted_batches.append(list(rows))

    await delete_unit_links_in_order(
        _Conn(),
        LinkDeleteSpec(
            table="memory_links", lit_bank_id="bank-1", unit_ids=[u1, u2], keep_link_types=None, in_list_limit=1
        ),
    )
    assert [row[0] for row in deleted_batches[0]] == ["RID_LOW", "RID_HIGH"]


@pytest.mark.asyncio
async def test_post_load_stats_cooldown_is_per_schema_and_set_on_error() -> None:
    """Goldfish F4 + F5: cooldown isolates schemas and still engages after failure/timeout."""
    from hindsight_api.engine.db._oracle_helpers import maybe_gather_oracle_post_load_stats

    executed: list[str] = []
    fail_next = False

    class _Conn:
        backend_type = "oracle"

        async def execute(self, sql: str, **_kwargs: Any) -> None:
            if fail_next:
                raise TimeoutError("stats timed out")
            executed.append(sql)

    class _Backend:
        backend_type = "oracle"

        @asynccontextmanager
        async def acquire(self):
            yield _Conn()

    backend = _Backend()
    with patch("hindsight_api.engine.memory_engine.get_current_schema", return_value="TENANT_A"):
        assert await maybe_gather_oracle_post_load_stats(backend, 150) is True
        assert await maybe_gather_oracle_post_load_stats(backend, 150) is False

    # Different schema on the same backend is NOT blocked by TENANT_A's cooldown.
    with patch("hindsight_api.engine.memory_engine.get_current_schema", return_value="TENANT_B"):
        fail_next = True
        assert await maybe_gather_oracle_post_load_stats(backend, 150) is False
        # Failure still recorded cooldown in finally, so immediate retry skips.
        fail_next = False
        assert await maybe_gather_oracle_post_load_stats(backend, 150) is False

    assert len(executed) == 1


@pytest.mark.asyncio
async def test_retain_batch_schedules_oracle_stats_once_across_small_documents() -> None:
    """Goldfish F6: batch of small documents sums unit counts once at retain_batch completion."""
    from hindsight_api.engine.memory_engine import MemoryEngine
    from hindsight_api.engine.retain.types import RetainBatchResult, TokenUsage

    engine = MemoryEngine.__new__(MemoryEngine)
    fake_pool = types.SimpleNamespace(backend_type="oracle")
    batch_result = RetainBatchResult(
        memory_ids=[[f"u{d}-{i}" for i in range(40)] for d in range(3)],
        usage=TokenUsage(),
        processed_content_tokens=0,
    )
    scheduled: list[tuple[Any, int]] = []

    def _record_schedule(pool: Any, count: int) -> None:
        scheduled.append((pool, count))

    with (
        patch("hindsight_api.engine.retain.orchestrator.retain_batch", AsyncMock(return_value=batch_result)),
        patch("hindsight_api.engine.db._oracle_helpers.schedule_oracle_post_load_stats", side_effect=_record_schedule),
    ):
        out = await engine._retain_batch_with_append_retry(
            pool=fake_pool,
            contents_dicts=[{"content": "a"}, {"content": "b"}, {"content": "c"}],
        )

    assert out is batch_result
    assert scheduled == [(fake_pool, 120)]


def test_oracle_knowledge_store_mapping_falls_back_to_global_vector_config() -> None:
    """Goldfish F10: partial Mapping config falls back to global oracle_vector_search settings."""
    from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore

    global_cfg = types.SimpleNamespace(oracle_vector_search="approx", oracle_vector_target_accuracy=88)
    with patch("hindsight_api.config.get_config", return_value=global_cfg):
        store = OracleKnowledgeStore(AsyncMock(), config={"unrelated_key": "value"})
    assert store._vector_mode == "approx"
    assert store._vector_target_accuracy == 88
