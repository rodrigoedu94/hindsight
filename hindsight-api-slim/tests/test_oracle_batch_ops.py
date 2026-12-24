"""Unit tests and deterministic round-trip benchmark for Oracle O(1) batch ops and DBMS_STATS helper."""

from __future__ import annotations

import asyncio
import sys
import time
import types
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.db._oracle_helpers import (
    ORACLE_POST_LOAD_STATS_TABLES,
    ReassertEntityRecord,
    TemporalNeighborSeed,
    build_gather_table_stats_plsql,
    build_temporal_neighbor_payload,
    dedup_sorted_reassert_items,
    gather_oracle_table_stats,
    maybe_gather_oracle_post_load_stats,
    schedule_oracle_post_load_stats,
)
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleConnection, OracleLiteralStr

_UUID_BANK = "11111111-2222-3333-4444-555555555555"
_ID_A = "00000000-0000-0000-0000-000000000001"
_ID_B = "00000000-0000-0000-0000-000000000002"


@contextmanager
def _fake_oracledb_module():
    if "oracledb" in sys.modules:
        yield sys.modules["oracledb"]
        return

    class _DatabaseError(Exception):
        pass

    mod = types.ModuleType("oracledb")
    mod.defaults = SimpleNamespace(fetch_lobs=False)
    mod.DB_TYPE_CLOB = "DB_TYPE_CLOB"
    mod.DB_TYPE_BLOB = "DB_TYPE_BLOB"
    mod.DB_TYPE_VARCHAR = "DB_TYPE_VARCHAR"
    mod.DB_TYPE_NUMBER = "DB_TYPE_NUMBER"
    mod.DB_TYPE_TIMESTAMP_TZ = "DB_TYPE_TIMESTAMP_TZ"
    mod.DB_TYPE_JSON = "DB_TYPE_JSON"
    mod.PURITY_SELF = 2
    mod.POOL_GETMODE_TIMEDWAIT = 3
    mod.DatabaseError = _DatabaseError
    sys.modules["oracledb"] = mod
    try:
        yield mod
    finally:
        sys.modules.pop("oracledb", None)


def _stub_entity_lookup(n: int) -> tuple[list[tuple[str, ...]], list[tuple]]:
    desc = [("ID",), ("CANONICAL_NAME",), ("NAME_LOWER",), ("INPUT_NAME",)]
    return desc, [(uuid.uuid4().bytes, f"Entity {i}", f"entity {i}", f"Entity {i}") for i in range(n)]


def _stub_entity_locks(n: int) -> tuple[list[tuple[str, ...]], list[tuple]]:
    # Leave one row unreturned so reassert also exercises the batch re-insert path.
    return [("ID",)], [(uuid.uuid4().bytes,) for _ in range(max(0, n - 1))]


def _stub_unit_locks(n: int) -> tuple[list[tuple[str, ...]], list[tuple]]:
    return [("ID",)], [(uuid.uuid4().bytes,) for _ in range(n)]


def _stub_postings(n: int) -> tuple[list[tuple[str, ...]], list[tuple]]:
    return [("ENTITY_ID",), ("N",)], [(uuid.uuid4().bytes, 1) for _ in range(n)]


def _stub_temporal(_n: int) -> tuple[list[tuple[str, ...]], list[tuple]]:
    desc = [("FROM_ID",), ("ID",), ("EVENT_DATE",), ("TIME_DIFF_HOURS",)]
    return desc, [(str(uuid.uuid4()), uuid.uuid4().bytes, datetime.now(UTC), 1.0)]


_STUB_HANDLERS = (
    ("INPUT_NAME", _stub_entity_lookup),
    ("FROM ENTITIES", _stub_entity_locks),
    ("FROM MEMORY_UNITS", _stub_unit_locks),
    ("FROM UNIT_ENTITIES", _stub_postings),
    ("TIME_DIFF_HOURS", _stub_temporal),
)


def _stub_rows_for_query(upper: str, entity_count: int) -> tuple[list[tuple[str, ...]], list[tuple]]:
    for marker, builder in _STUB_HANDLERS:
        if marker in upper:
            return builder(entity_count)
    return [], []


class _CountingRawCursor:
    def __init__(self, conn: "_CountingRawConn") -> None:
        self._conn = conn
        self.arraysize = 50
        self.prefetchrows = 2
        self.rowcount = 1
        self.description: list[tuple[str, ...]] = []
        self._rows: list[tuple] = []

    def setinputsizes(self, **_kwargs) -> None:
        pass

    async def execute(self, query: str, params: dict | None = None) -> None:
        upper = query.lstrip().upper()
        if upper.startswith(("SAVEPOINT", "ROLLBACK")):
            return
        self._conn.execute_calls.append((query, params))
        self.description, self._rows = _stub_rows_for_query(upper, self._conn.entity_count)

    async def executemany(self, query: str, params_list: list[dict], batcherrors: bool = False) -> None:
        self._conn.executemany_calls.append((query, params_list, batcherrors))
        self.rowcount = len(params_list)

    def getbatcherrors(self) -> list:
        return []

    async def fetchone(self):
        return self._rows.pop(0) if self._rows else None

    async def fetchall(self) -> list[tuple]:
        rows, self._rows = self._rows, []
        return rows

    async def fetchmany(self) -> list[tuple]:
        if not self._rows:
            return []
        rows, self._rows = self._rows, []
        return rows

    def close(self) -> None:
        pass


class _CountingRawConn:
    def __init__(self, entity_count: int) -> None:
        self.version = "23.26.4.1.0"
        self.call_timeout = 0
        self.entity_count = entity_count
        self.execute_calls: list[tuple[str, dict | None]] = []
        self.executemany_calls: list[tuple[str, list[dict], bool]] = []

    def cursor(self) -> _CountingRawCursor:
        return _CountingRawCursor(self)

    @property
    def total_round_trips(self) -> int:
        return len(self.execute_calls) + len(self.executemany_calls)


class _RecordingConn:
    def __init__(self, backend_type: str | None = None) -> None:
        self.backend_type = backend_type
        self.executed: list[tuple[str, tuple, dict]] = []
        self.fetched: list[tuple[str, tuple]] = []
        self.executemany_calls: list[tuple[str, list[tuple]]] = []
        self.fetch_responses: list[list[dict]] = []

    async def execute(self, query: str, *args, **kwargs) -> str:
        self.executed.append((query, args, kwargs))
        return "OK"

    async def executemany(self, query: str, rows: list[tuple], **_kwargs) -> None:
        self.executemany_calls.append((query, rows))

    async def fetch(self, query: str, *args, **_kwargs) -> list[dict]:
        self.fetched.append((query, args))
        return self.fetch_responses.pop(0) if self.fetch_responses else []


@pytest.mark.asyncio
async def test_oracle_batch_ops_empty_inputs_are_noops() -> None:
    ops = OracleOps()
    empty_conn = _RecordingConn()
    assert await ops.bulk_insert_entities(empty_conn, "entities", "b", [], [], []) == {}
    assert await ops.fetch_missing_entity_ids(empty_conn, "entities", "b", []) == []
    await ops.bulk_reassert_entities(empty_conn, "entities", "b", [], [], [])
    assert await ops.release_entity_postings(empty_conn, "q", "entities", "ue", "mu", "b", []) == 0
    assert await ops.fetch_temporal_neighbors(empty_conn, "mu", "b", [], [], [], 5) == []
    assert not empty_conn.executed
    assert not empty_conn.fetched
    assert not empty_conn.executemany_calls


@pytest.mark.asyncio
async def test_oracle_bulk_insert_entities_sorts_and_wraps_bank_id() -> None:
    ops = OracleOps()
    conn = _RecordingConn()
    conn.fetch_responses.append(
        [
            {"id": "e-a", "canonical_name": "Alice", "name_lower": "alice", "input_name": "Alice"},
            {"id": "e-b", "canonical_name": "Bob", "name_lower": "bob", "input_name": "Bob"},
        ]
    )
    out = await ops.bulk_insert_entities(
        conn, "entities", _UUID_BANK, ["Bob", "Alice"], [None, None], ["label", "regular"]
    )
    assert out == {"alice": "e-a", "bob": "e-b"}
    assert len(conn.executemany_calls) == 1
    assert [row[1] for row in conn.executemany_calls[0][1]] == ["Alice", "Bob"]
    assert isinstance(conn.executemany_calls[0][1][0][0], OracleLiteralStr)
    assert len(conn.fetched) == 1
    assert "JSON_TABLE" in conn.fetched[0][0]
    assert isinstance(conn.fetched[0][1][0], OracleLiteralStr)


@pytest.mark.asyncio
async def test_oracle_bulk_reassert_entities_locks_in_id_order() -> None:
    ops = OracleOps()
    conn = _RecordingConn()
    await ops.bulk_reassert_entities(
        conn,
        "entities",
        _UUID_BANK,
        [_ID_B, _ID_A, _ID_B],
        ["Bob", "Alice", "Bob"],
        ["label", "regular", "label"],
    )
    assert conn.fetched == []
    assert len(conn.executemany_calls) == 1
    reassert_sql, reassert_rows = conn.executemany_calls[0]
    assert "WHERE id = $1 FOR UPDATE" in reassert_sql
    assert "WHEN NO_DATA_FOUND THEN" in reassert_sql
    assert "WHEN DUP_VAL_ON_INDEX THEN" in reassert_sql
    assert [row[0] for row in reassert_rows] == [_ID_A, _ID_B]
    assert all(isinstance(row[1], OracleLiteralStr) for row in reassert_rows)


@pytest.mark.asyncio
async def test_oracle_release_entity_postings_locks_units_before_postings() -> None:
    ops = OracleOps()
    conn = _RecordingConn()
    conn.fetch_responses.append([{"entity_id": _ID_B, "n": 2}, {"entity_id": _ID_A, "n": 1}])
    enqueued = await ops.release_entity_postings(
        conn, "entity_maintenance_queue", "entities", "unit_entities", "memory_units", _UUID_BANK, ["u2", "u1", "u2"]
    )
    assert enqueued == 2
    assert len(conn.executemany_calls) == 3
    lock_sql, lock_rows = conn.executemany_calls[0]
    assert "WHERE id = $1 FOR UPDATE" in lock_sql
    assert lock_rows == [("u1",), ("u2",)]
    assert "FROM unit_entities" in conn.fetched[0][0]


@pytest.mark.asyncio
async def test_oracle_delete_unit_links_deletes_in_canonical_rowid_order() -> None:
    ops = OracleOps()
    conn = _RecordingConn()
    conn.fetch_responses.append(
        [
            {"rid": "AAAR1", "from_unit_id": _ID_A, "to_unit_id": _ID_B, "link_type": "semantic"},
            {"rid": "AAAR2", "from_unit_id": _ID_B, "to_unit_id": _ID_A, "link_type": "entity"},
        ]
    )
    await ops.delete_unit_links(conn, "memory_links", _UUID_BANK, [_ID_B, _ID_A], keep_link_types=["causal"])
    assert len(conn.fetched) == 1
    sel_sql, sel_args = conn.fetched[0]
    assert "LEAST(from_unit_id, to_unit_id)" in sel_sql
    assert "GREATEST(from_unit_id, to_unit_id)" in sel_sql
    assert sel_args[0] == [_ID_A, _ID_B]
    assert isinstance(sel_args[1], OracleLiteralStr)
    assert len(conn.executemany_calls) == 1
    del_sql, del_rows = conn.executemany_calls[0]
    assert "CHARTOROWID($1)" in del_sql
    assert "bank_id = $2" in del_sql
    assert "from_unit_id = $3" in del_sql
    assert "to_unit_id = $4" in del_sql
    assert "link_type = $5" in del_sql
    assert len(del_rows) == 2
    # Global canonical order sorts link_type 'entity' before 'semantic' for the same pair.
    assert del_rows[0][0] == "AAAR2"
    assert isinstance(del_rows[0][1], OracleLiteralStr)
    assert del_rows[0][2:] == (_ID_B, _ID_A, "entity")
    assert del_rows[1][0] == "AAAR1"
    assert del_rows[1][2:] == (_ID_A, _ID_B, "semantic")


def test_oracle_named_helper_records_replace_untyped_tuples_and_dicts() -> None:
    records = dedup_sorted_reassert_items([_ID_B, _ID_A, _ID_B], ["Bob", "Alice", "Bob"], ["label", "regular", "label"])
    assert records == [
        ReassertEntityRecord(entity_id=_ID_A, canonical_name="Alice", entity_kind="regular"),
        ReassertEntityRecord(entity_id=_ID_B, canonical_name="Bob", entity_kind="label"),
    ]
    seeds = build_temporal_neighbor_payload([_ID_A], [datetime(2026, 12, 11, 10, 0, 0)], ["world"])
    assert seeds == [TemporalNeighborSeed(id=_ID_A, edate="2026-12-11T10:00:00.000000+00:00", ftype="world")]
    assert seeds[0].to_json_dict() == {"id": _ID_A, "edate": "2026-12-11T10:00:00.000000+00:00", "ftype": "world"}


@pytest.mark.asyncio
async def test_maybe_gather_oracle_post_load_stats_guards_backend_and_threshold() -> None:
    from contextlib import asynccontextmanager

    oracle_conn = _RecordingConn(backend_type="oracle")

    class _FakeBackend:
        def __init__(self, backend_type: str) -> None:
            self.backend_type = backend_type

        @asynccontextmanager
        async def acquire(self):
            yield oracle_conn

    oracle_backend = _FakeBackend("oracle")
    assert await maybe_gather_oracle_post_load_stats(_FakeBackend("postgresql"), 500) is False
    assert await maybe_gather_oracle_post_load_stats(oracle_backend, 50) is False
    assert oracle_conn.executed == []

    assert await maybe_gather_oracle_post_load_stats(oracle_backend, 100) is True
    assert len(oracle_conn.executed) == 1
    assert "DBMS_STATS.GATHER_TABLE_STATS" in oracle_conn.executed[0][0]
    # Cooldown prevents back-to-back gathers on the same backend.
    assert await maybe_gather_oracle_post_load_stats(oracle_backend, 200) is False
    assert len(oracle_conn.executed) == 1

    # Background scheduler runs without blocking and respects the threshold/cooldown.
    bg_backend = _FakeBackend("oracle")
    assert schedule_oracle_post_load_stats(bg_backend, 10) is None
    task = schedule_oracle_post_load_stats(bg_backend, 120)
    assert task is not None
    assert await task is True
    assert len(oracle_conn.executed) == 2
    assert schedule_oracle_post_load_stats(bg_backend, 120) is None


@pytest.mark.asyncio
async def test_shutdown_waits_for_the_background_stats_before_closing_the_pool() -> None:
    from hindsight_api.engine.db.oracle import OracleBackend

    events: list[str] = []

    class _Backend(OracleBackend):
        @asynccontextmanager
        async def acquire(self):
            yield _RecordingConn(backend_type="oracle")
            await asyncio.sleep(0.05)
            events.append("stats released the connection")

    class _Pool:
        async def close(self, force: bool = False) -> None:
            events.append("pool closed")

    backend = _Backend()
    backend._pool = _Pool()
    assert schedule_oracle_post_load_stats(backend, 120) is not None
    await backend.shutdown()
    assert events == ["stats released the connection", "pool closed"]


@pytest.mark.asyncio
async def test_shutdown_cancels_stats_that_outlast_the_wait_and_ignores_other_backends() -> None:
    from hindsight_api.engine.db._oracle_helpers import finish_oracle_post_load_stats

    class _SlowBackend:
        backend_type = "oracle"
        released = False

        @asynccontextmanager
        async def acquire(self):
            try:
                await asyncio.sleep(60)
                yield
            finally:
                self.released = True

    closing, other = _SlowBackend(), _SlowBackend()
    late = schedule_oracle_post_load_stats(closing, 120)
    unrelated = schedule_oracle_post_load_stats(other, 120)
    assert late is not None and unrelated is not None
    assert await finish_oracle_post_load_stats(closing, timeout=0.01)
    assert late.cancelled() and closing.released
    assert not unrelated.done()
    unrelated.cancel()


@pytest.mark.asyncio
async def test_stats_scheduled_during_shutdown_never_reach_the_pool(monkeypatch) -> None:
    from hindsight_api.engine.db import _oracle_helpers
    from hindsight_api.engine.db.oracle import OracleBackend

    schema = "first"
    monkeypatch.setattr(_oracle_helpers, "_current_stats_schema", lambda: schema)
    holding, release, reached = asyncio.Event(), asyncio.Event(), []

    class _Backend(OracleBackend):
        @asynccontextmanager
        async def acquire(self):
            reached.append(self.get_pool())
            holding.set()
            await release.wait()
            yield _RecordingConn(backend_type="oracle")

    backend, pool = _Backend(), AsyncMock()
    backend._pool = pool
    schedule_oracle_post_load_stats(backend, 120)
    await holding.wait()
    closing = asyncio.create_task(backend.shutdown())
    await asyncio.sleep(0)
    schema = "second"
    late = schedule_oracle_post_load_stats(backend, 120)
    assert late is not None and await asyncio.wait_for(late, 5) is False
    release.set()
    await closing
    assert reached == [pool]
    pool.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_shutdown_leaves_the_pool_open_while_cancelled_stats_hold_a_connection(monkeypatch) -> None:
    from hindsight_api.engine.db import _oracle_helpers, oracle
    from hindsight_api.engine.db.oracle import OracleBackend

    release = asyncio.Event()

    class _Backend(OracleBackend):
        @asynccontextmanager
        async def acquire(self):
            try:
                await asyncio.sleep(60)
                yield
            finally:
                await release.wait()

    async def finish_at_once(backend):
        return await _oracle_helpers.finish_oracle_post_load_stats(backend, timeout=0.01)

    monkeypatch.setattr(_oracle_helpers, "_CANCELLED_STATS_GRACE_S", 0.01)
    monkeypatch.setattr(oracle, "finish_oracle_post_load_stats", finish_at_once)
    backend, pool = _Backend(), AsyncMock()
    backend._pool = pool
    late = schedule_oracle_post_load_stats(backend, 120)
    assert late is not None
    await backend.shutdown()
    pool.close.assert_not_awaited()
    assert not backend.is_ready

    release.set()
    await asyncio.wait([late])


@pytest.mark.asyncio
async def test_oracle_fetch_temporal_neighbors_batches_with_utc_iso() -> None:
    ops = OracleOps()
    conn = _RecordingConn()
    t0 = datetime(2026, 12, 11, 10, 0, 0)  # naive datetime normalized to UTC
    t1 = datetime(2026, 12, 11, 11, 0, 0, tzinfo=UTC)
    await ops.fetch_temporal_neighbors(
        conn,
        "memory_units",
        _UUID_BANK,
        ["00000000-0000-0000-0000-000000000010", "00000000-0000-0000-0000-000000000011"],
        [t0, t1],
        ["world", "experience"],
        5,
    )
    assert len(conn.fetched) == 1
    t_sql, t_args = conn.fetched[0]
    assert "JSON_TABLE" in t_sql
    assert "CROSS APPLY" in t_sql
    assert "PARTITION BY combined.from_id" in t_sql
    assert t_args[0][0]["edate"] == "2026-12-11T10:00:00.000000+00:00"
    assert isinstance(t_args[1], OracleLiteralStr)
    assert t_args[2] == 5


@pytest.mark.asyncio
async def test_oracle_gather_table_stats_helper() -> None:
    with pytest.raises(ValueError, match="Invalid Oracle table identifier"):
        build_gather_table_stats_plsql(["memory_units; DROP TABLE x"])

    assert build_gather_table_stats_plsql([]) == "BEGIN NULL; END;"

    default_plsql = build_gather_table_stats_plsql()
    assert "DBMS_STATS.GATHER_TABLE_STATS" in default_plsql
    for tbl in ORACLE_POST_LOAD_STATS_TABLES:
        assert f"'{tbl}'" in default_plsql
    guard = default_plsql.index("SYS_CONTEXT('USERENV', 'SESSION_USER')")
    assert guard < default_plsql.index("RETURN;") < default_plsql.index("DBMS_STATS.GATHER_TABLE_STATS")

    non_oracle_conn = _RecordingConn()
    await gather_oracle_table_stats(non_oracle_conn, ["memory_units"], timeout=15.0)
    assert len(non_oracle_conn.executed) == 1
    assert "DBMS_STATS.GATHER_TABLE_STATS" in non_oracle_conn.executed[0][0]
    assert non_oracle_conn.executed[0][2] == {}

    postgres_conn = _RecordingConn(backend_type="postgresql")
    await gather_oracle_table_stats(postgres_conn, ["memory_units"], timeout=15.0)
    assert postgres_conn.executed == []

    oracle_conn = _RecordingConn(backend_type="oracle")
    await gather_oracle_table_stats(oracle_conn, ["memory_units"], timeout=15.0)
    assert len(oracle_conn.executed) == 1
    assert oracle_conn.executed[0][2] == {"timeout": 15.0}


def _build_ops_benchmark_cases(ops: OracleOps, n: int) -> dict[str, Any]:
    now = datetime.now(UTC)
    names = [f"Entity {i}" for i in range(n)]
    dates = [now] * n
    kinds = ["regular"] * n
    eids = sorted(str(uuid.uuid4()) for _ in range(n))
    uids = [uuid.uuid4() for _ in range(n)]
    edates = [now + timedelta(minutes=i) for i in range(n)]
    ftypes = ["world"] * n
    return {
        "bulk_insert_entities": lambda c: ops.bulk_insert_entities(c, "entities", "bank-1", names, dates, kinds),
        "fetch_missing_entity_ids": lambda c: ops.fetch_missing_entity_ids(c, "entities", "bank-1", names),
        "bulk_reassert_entities": lambda c: ops.bulk_reassert_entities(c, "entities", "bank-1", eids, names, kinds),
        "release_entity_postings": lambda c: ops.release_entity_postings(
            c, "entity_maintenance_queue", "entities", "unit_entities", "memory_units", "bank-1", [str(u) for u in uids]
        ),
        "fetch_temporal_neighbors": lambda c: ops.fetch_temporal_neighbors(
            c, "memory_units", "bank-1", uids, edates, ftypes, 5
        ),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [50, 200])
async def test_oracle_ops_batch_round_trip_benchmark_is_bounded_per_chunk(n: int) -> None:
    """Deterministic round-trip proof: all 5 ops stay bounded per chunk for N=50 and N=200."""
    expected_counts = {
        "bulk_insert_entities": (1, 1, 2),
        "fetch_missing_entity_ids": (1, 0, 1),
        "bulk_reassert_entities": (0, 1, 1),
        "release_entity_postings": (1, 3, 4),
        "fetch_temporal_neighbors": (1, 0, 1),
    }
    with _fake_oracledb_module():
        cases = _build_ops_benchmark_cases(OracleOps(), n)
        total_round_trips = 0
        for label, fn in cases.items():
            raw = _CountingRawConn(n)
            t0 = time.perf_counter()
            await fn(OracleConnection(raw))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            actual = (len(raw.execute_calls), len(raw.executemany_calls), raw.total_round_trips)
            assert actual == expected_counts[label], (
                f"{label} (N={n}) exceeded bounded per-chunk round-trip budget in {elapsed_ms:.3f} ms"
            )
            total_round_trips += raw.total_round_trips
        assert total_round_trips == 9
