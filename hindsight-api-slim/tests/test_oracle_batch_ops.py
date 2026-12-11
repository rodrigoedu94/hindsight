"""Unit tests and deterministic round-trip benchmark for Oracle O(1) batch ops and DBMS_STATS helper."""

from __future__ import annotations

import sys
import time
import types
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from hindsight_api.engine.db._oracle_helpers import (
    ORACLE_POST_LOAD_STATS_TABLES,
    build_gather_table_stats_plsql,
    gather_oracle_table_stats,
)
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleConnection, OracleLiteralStr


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
        if upper.startswith("SAVEPOINT") or upper.startswith("ROLLBACK"):
            return
        self._conn.execute_calls.append((query, params))
        self._rows = []
        if "FROM ENTITIES" in upper and "INPUT_NAME" in upper:
            self.description = [("ID",), ("CANONICAL_NAME",), ("NAME_LOWER",), ("INPUT_NAME",)]
            self._rows = [
                (uuid.uuid4().bytes, f"Entity {i}", f"entity {i}", f"Entity {i}")
                for i in range(self._conn.entity_count)
            ]
        elif "FROM ENTITIES" in upper and "FOR UPDATE" in upper:
            self.description = [("ID",)]
            # Leave one row unreturned so reassert also exercises the batch re-insert path.
            self._rows = [(uuid.uuid4().bytes,) for _ in range(max(0, self._conn.entity_count - 1))]
        elif "FROM MEMORY_UNITS" in upper and "FOR UPDATE" in upper:
            self.description = [("ID",)]
            self._rows = [(uuid.uuid4().bytes,) for _ in range(self._conn.entity_count)]
        elif "FROM UNIT_ENTITIES" in upper:
            self.description = [("ENTITY_ID",), ("N",)]
            self._rows = [(uuid.uuid4().bytes, 1) for _ in range(self._conn.entity_count)]
        elif "TIME_DIFF_HOURS" in upper:
            self.description = [("FROM_ID",), ("ID",), ("EVENT_DATE",), ("TIME_DIFF_HOURS",)]
            now = datetime.now(UTC)
            self._rows = [(str(uuid.uuid4()), uuid.uuid4().bytes, now, 1.0)]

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
async def test_oracle_ops_batch_methods_o1_behavior_and_lock_ordering() -> None:
    ops = OracleOps()

    # Empty inputs cost zero DB round-trips.
    empty_conn = _RecordingConn()
    assert await ops.bulk_insert_entities(empty_conn, "entities", "b", [], [], []) == {}
    assert await ops.fetch_missing_entity_ids(empty_conn, "entities", "b", []) == []
    await ops.bulk_reassert_entities(empty_conn, "entities", "b", [], [], [])
    assert await ops.release_entity_postings(empty_conn, "q", "entities", "ue", "mu", "b", []) == 0
    assert await ops.fetch_temporal_neighbors(empty_conn, "mu", "b", [], [], [], 5) == []
    assert not empty_conn.executed and not empty_conn.fetched and not empty_conn.executemany_calls

    # bulk_insert_entities sorts deterministically and uses OracleLiteralStr(bank_id).
    uuid_bank = "11111111-2222-3333-4444-555555555555"
    conn = _RecordingConn()
    conn.fetch_responses.append(
        [
            {"id": "e-a", "canonical_name": "Alice", "name_lower": "alice", "input_name": "Alice"},
            {"id": "e-b", "canonical_name": "Bob", "name_lower": "bob", "input_name": "Bob"},
        ]
    )
    out = await ops.bulk_insert_entities(
        conn, "entities", uuid_bank, ["Bob", "Alice"], [None, None], ["label", "regular"]
    )
    assert out == {"alice": "e-a", "bob": "e-b"}
    assert len(conn.executemany_calls) == 1
    assert [row[1] for row in conn.executemany_calls[0][1]] == ["Alice", "Bob"]
    assert isinstance(conn.executemany_calls[0][1][0][0], OracleLiteralStr)
    assert len(conn.fetched) == 1 and "JSON_TABLE" in conn.fetched[0][0]
    assert isinstance(conn.fetched[0][1][0], OracleLiteralStr)

    # bulk_reassert_entities locks ascending ORDER BY id FOR UPDATE and re-inserts only missing rows.
    id_a = "00000000-0000-0000-0000-000000000001"
    id_b = "00000000-0000-0000-0000-000000000002"
    reassert_conn = _RecordingConn()
    reassert_conn.fetch_responses.append([{"id": id_a}])
    await ops.bulk_reassert_entities(
        reassert_conn,
        "entities",
        uuid_bank,
        [id_b, id_a, id_b],
        ["Bob", "Alice", "Bob"],
        ["label", "regular", "label"],
    )
    assert len(reassert_conn.fetched) == 1
    lock_sql, lock_args = reassert_conn.fetched[0]
    assert "ORDER BY id FOR UPDATE" in lock_sql
    assert lock_args == ([id_a, id_b],)
    assert len(reassert_conn.executemany_calls) == 1
    reinsert_rows = reassert_conn.executemany_calls[0][1]
    assert len(reinsert_rows) == 1
    assert reinsert_rows[0][0] == id_b
    assert isinstance(reinsert_rows[0][1], OracleLiteralStr)

    # release_entity_postings locks units ascending ORDER BY id FOR UPDATE before reading unit_entities.
    rel_conn = _RecordingConn()
    rel_conn.fetch_responses.append([{"id": "u1"}, {"id": "u2"}])
    rel_conn.fetch_responses.append([{"entity_id": id_b, "n": 2}, {"entity_id": id_a, "n": 1}])
    enqueued = await ops.release_entity_postings(
        rel_conn, "entity_maintenance_queue", "entities", "unit_entities", "memory_units", uuid_bank, ["u2", "u1", "u2"]
    )
    assert enqueued == 2
    assert "ORDER BY id FOR UPDATE" in rel_conn.fetched[0][0]
    assert rel_conn.fetched[0][1] == (["u1", "u2"],)
    assert "FROM unit_entities" in rel_conn.fetched[1][0]
    assert len(rel_conn.executemany_calls) == 2

    # fetch_temporal_neighbors batches into JSON_TABLE + CROSS APPLY with UTC ISO timestamps.
    t_conn = _RecordingConn()
    t0 = datetime(2026, 12, 11, 10, 0, 0)  # naive datetime normalized to UTC
    t1 = datetime(2026, 12, 11, 11, 0, 0, tzinfo=UTC)
    await ops.fetch_temporal_neighbors(
        t_conn,
        "memory_units",
        uuid_bank,
        ["00000000-0000-0000-0000-000000000010", "00000000-0000-0000-0000-000000000011"],
        [t0, t1],
        ["world", "experience"],
        5,
    )
    assert len(t_conn.fetched) == 1
    t_sql, t_args = t_conn.fetched[0]
    assert "JSON_TABLE" in t_sql and "CROSS APPLY" in t_sql and "PARTITION BY combined.from_id" in t_sql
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

    non_oracle_conn = _RecordingConn()
    await gather_oracle_table_stats(non_oracle_conn, ["memory_units"], timeout=15.0)
    assert len(non_oracle_conn.executed) == 1
    assert "DBMS_STATS.GATHER_TABLE_STATS" in non_oracle_conn.executed[0][0]
    assert non_oracle_conn.executed[0][2] == {}

    oracle_conn = _RecordingConn(backend_type="oracle")
    await gather_oracle_table_stats(oracle_conn, ["memory_units"], timeout=15.0)
    assert len(oracle_conn.executed) == 1
    assert oracle_conn.executed[0][2] == {"timeout": 15.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [50, 200])
async def test_oracle_ops_batch_round_trip_benchmark_is_o1(n: int) -> None:
    """Deterministic round-trip count & timing proof: all 5 operations stay O(1) for N=50 and N=200."""
    ops = OracleOps()
    now = datetime.now(UTC)
    names = [f"Entity {i}" for i in range(n)]
    dates = [now for _ in range(n)]
    kinds = ["regular" for _ in range(n)]
    eids = sorted(str(uuid.uuid4()) for _ in range(n))
    uids = [uuid.uuid4() for _ in range(n)]
    edates = [now + timedelta(minutes=i) for i in range(n)]
    ftypes = ["world" for _ in range(n)]

    expected_counts = {
        "bulk_insert_entities": (1, 1, 2),
        "fetch_missing_entity_ids": (1, 0, 1),
        "bulk_reassert_entities": (1, 1, 2),
        "release_entity_postings": (2, 2, 4),
        "fetch_temporal_neighbors": (1, 0, 1),
    }

    with _fake_oracledb_module():
        cases = {
            "bulk_insert_entities": lambda c: ops.bulk_insert_entities(c, "entities", "bank-1", names, dates, kinds),
            "fetch_missing_entity_ids": lambda c: ops.fetch_missing_entity_ids(c, "entities", "bank-1", names),
            "bulk_reassert_entities": lambda c: ops.bulk_reassert_entities(c, "entities", "bank-1", eids, names, kinds),
            "release_entity_postings": lambda c: ops.release_entity_postings(
                c,
                "entity_maintenance_queue",
                "entities",
                "unit_entities",
                "memory_units",
                "bank-1",
                [str(u) for u in uids],
            ),
            "fetch_temporal_neighbors": lambda c: ops.fetch_temporal_neighbors(
                c, "memory_units", "bank-1", uids, edates, ftypes, 5
            ),
        }
        total_round_trips = 0
        for label, fn in cases.items():
            raw = _CountingRawConn(n)
            conn = OracleConnection(raw)
            t0 = time.perf_counter()
            await fn(conn)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            exp_exec, exp_em, exp_tot = expected_counts[label]
            assert (len(raw.execute_calls), len(raw.executemany_calls), raw.total_round_trips) == (
                exp_exec,
                exp_em,
                exp_tot,
            ), f"{label} (N={n}) exceeded O(1) round-trip budget in {elapsed_ms:.3f} ms"
            total_round_trips += raw.total_round_trips
        assert total_round_trips == 10
