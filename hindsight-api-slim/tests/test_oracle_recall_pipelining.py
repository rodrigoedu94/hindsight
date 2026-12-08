"""Oracle recall pipelining: same results as the sequential path, one session, safe fallback.

Every test goes through ``recall_unified``. The first group wraps a scripted driver in the
real ``OracleConnection`` and builds real ``oracledb`` pipelines; the ``oracle``-marked group
runs against a live database (``ORACLE_TEST_DSN``).
"""

import asyncio
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import oracledb
import pytest

from hindsight_api.engine.db.oracle import OracleConnection
from hindsight_api.engine.db_utils import acquire_with_retry
from hindsight_api.engine.memories.postgres import PostgresMemories
from hindsight_api.engine.search.retrieval import set_default_graph_retriever

WINDOW = (datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 3, 1, tzinfo=timezone.utc))
FACT_TYPES = ["world", "experience"]
TEXT_ERROR = "ORA-29902: error in executing ODCIIndexStart() routine"
COLUMNS = (
    "id text context event_date occurred_start occurred_end mentioned_at fact_type "
    "document_id chunk_id tags metadata proof_count similarity"
).split()


def _row(n: int, fact_type: str, similarity: float | None) -> tuple:
    when = WINDOW[0] + timedelta(days=n)
    values = [uuid.UUID(int=n).bytes, f"fact {n}", None, when, when, when, when, fact_type]
    return (*values, None, None, '["t"]', "{}", 1, similarity)


def _dense_rows(sql: str) -> tuple[list[str], list[tuple]]:
    rows = [(*_row(1, "world", 0.9), None, "semantic"), (*_row(2, "experience", 0.8), None, "semantic")]
    if "CONTAINS(" in sql:
        rows.append((*_row(3, "world", None), 7.5, "bm25"))
    return [*COLUMNS, "bm25_score", "source"], rows


def _is_temporal(sql: str) -> bool:
    return "occurred_start BETWEEN" in sql


class _Driver:
    """Scripted ``oracledb.AsyncConnection``: cursors for the sequential path, no pipeline."""

    version = "23.26.4.0.0"

    def __init__(self, failures: dict[str, str] | None = None) -> None:
        self.call_timeout = 0
        self.failures = failures or {}
        self.executed: list[str] = []
        self.released = False

    def answer(self, sql: str) -> tuple[list[str], list[tuple]]:
        assert not self.released, "statement ran after the connection went back to the pool"
        arm = "temporal" if _is_temporal(sql) else "text" if "CONTAINS(" in sql else "semantic"
        if arm in self.failures:
            raise oracledb.DatabaseError(self.failures[arm])
        if arm == "temporal":
            return COLUMNS, [_row(4, "world", 0.7), _row(5, "experience", 0.6)]
        return _dense_rows(sql)

    def cursor(self) -> "_Cursor":
        return _Cursor(self)


class _Cursor:
    def __init__(self, driver: _Driver) -> None:
        self.driver = driver
        self.description: list[tuple] = []
        self.rows: list[tuple] = []

    async def execute(self, sql: str, params: Any = None) -> None:
        self.driver.executed.append(sql)
        columns, self.rows = self.driver.answer(sql)
        self.description = [(name.upper(),) for name in columns]

    async def fetchall(self) -> list[tuple]:
        return self.rows

    def setinputsizes(self, **_sizes: Any) -> None:
        pass

    def close(self) -> None:
        pass


class _PipelineDriver(_Driver):
    def __init__(self, failures: dict[str, str] | None = None, broken: BaseException | None = None) -> None:
        super().__init__(failures)
        self.broken = broken
        self.pipelines: list[list[str]] = []

    async def run_pipeline(self, pipeline: Any, continue_on_error: bool = False) -> list[Any]:
        assert continue_on_error
        self.pipelines.append([op.statement for op in pipeline.operations])
        if self.broken is not None:
            raise self.broken
        return [self._result(op.statement) for op in pipeline.operations]

    def _result(self, sql: str) -> SimpleNamespace:
        try:
            columns, rows = self.answer(sql)
        except oracledb.DatabaseError as exc:
            return SimpleNamespace(error=str(exc), columns=None, rows=None)
        return SimpleNamespace(error=None, columns=[SimpleNamespace(name=c.upper()) for c in columns], rows=rows)


class _Pool:
    """Backend that hands out one connection and counts how often it is asked."""

    _wraps_backend = True
    ops = None

    def __init__(self, driver: _Driver) -> None:
        self.driver = driver
        self.conn = OracleConnection(driver)
        self.acquisitions = 0

    @asynccontextmanager
    async def acquire(self):
        self.acquisitions += 1
        try:
            yield self.conn
        finally:
            self.driver.released = True


async def _recall(driver: _Driver, **overrides: Any) -> tuple[dict, _Pool]:
    pool = _Pool(driver)
    kwargs: dict[str, Any] = {
        "bank_id": "bank-1",
        "fact_types": FACT_TYPES,
        "query_embedding": "[0.1, 0.2]",
        "query_text": "oracle pipelining",
        "limit": 10,
        "temporal_window": WINDOW,
        "enable_graph": False,
    }
    arms = await PostgresMemories({}).recall_unified(conn=pool, **(kwargs | overrides))
    return {ft: asdict(value) for ft, value in arms.items()}, pool


def _ids(arms: dict, name: str) -> list[int]:
    return sorted(uuid.UUID(row["id"]).int for value in arms.values() for row in value[name])


@pytest.mark.asyncio
async def test_pipelined_rows_ids_and_scores_equal_sequential():
    sequential_driver, piped_driver = _Driver(), _PipelineDriver()
    sequential, _ = await _recall(sequential_driver)
    piped, _ = await _recall(piped_driver)

    assert piped == sequential
    assert (_ids(piped, "semantic"), _ids(piped, "bm25"), _ids(piped, "temporal")) == ([1, 2], [3], [4, 5])
    assert len(sequential_driver.executed) == 2
    assert [len(p) for p in piped_driver.pipelines] == [2]
    assert piped_driver.executed == []


class _GraphProbe:
    """Graph retriever that queries through whatever pool recall hands it."""

    def __init__(self, failing: str | None = None) -> None:
        self.failing = failing
        self.active = 0
        self.peak = 0

    async def retrieve(self, *, pool: Any, fact_type: str, **_kwargs: Any) -> SimpleNamespace:
        async with acquire_with_retry(pool) as conn:
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0)
            if fact_type == self.failing:
                self.active -= 1
                raise RuntimeError("graph expansion failed")
            await conn.fetch("SELECT 1 FROM DUAL")
            self.active -= 1
        return SimpleNamespace(results=[])


@pytest.fixture()
def graph_probe():
    probe = _GraphProbe()
    set_default_graph_retriever(probe)
    yield probe
    set_default_graph_retriever(None)


@pytest.mark.asyncio
async def test_graph_arm_shares_the_one_connection_one_call_at_a_time(graph_probe):
    driver = _PipelineDriver()

    _, pool = await _recall(driver, enable_graph=True)

    assert (pool.acquisitions, graph_probe.peak) == (1, 1)
    assert len(driver.executed) == len(FACT_TYPES)


@pytest.mark.asyncio
async def test_failed_graph_arm_leaves_nothing_running_on_the_released_connection(graph_probe):
    graph_probe.failing = FACT_TYPES[0]
    driver = _PipelineDriver()

    with pytest.raises(RuntimeError, match="graph expansion failed"):
        await _recall(driver, enable_graph=True)
    assert (driver.released, graph_probe.active) == (True, 0)
    ran_before_release = list(driver.executed)
    for _ in range(5):
        await asyncio.sleep(0)

    assert driver.executed == ran_before_release


@pytest.mark.asyncio
@pytest.mark.parametrize("driver_type", [_Driver, _PipelineDriver])
async def test_multi_arm_recall_acquires_one_connection(driver_type):
    arms, pool = await _recall(driver_type())

    assert pool.acquisitions == 1
    assert _ids(arms, "temporal") == [4, 5]


@pytest.mark.asyncio
async def test_driver_without_create_pipeline_runs_sequentially(monkeypatch):
    expected, _ = await _recall(_Driver())
    monkeypatch.delattr(oracledb, "create_pipeline")
    driver = _PipelineDriver()

    arms, _ = await _recall(driver)

    assert arms == expected
    assert driver.pipelines == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "broken",
    [oracledb.NotSupportedError("DPY-3001: not supported"), RuntimeError("pipeline protocol error")],
)
async def test_pipeline_that_fails_as_a_whole_falls_back(broken):
    expected, _ = await _recall(_Driver())
    driver = _PipelineDriver(broken=broken)

    arms, pool = await _recall(driver)

    assert arms == expected
    assert (len(driver.executed), pool.acquisitions) == (2, 1)


@pytest.mark.asyncio
async def test_one_failed_operation_is_the_only_one_run_again():
    expected, _ = await _recall(_Driver())
    driver = _PipelineDriver(failures={"temporal": "ORA-03113: transient"})
    original = driver._result

    def fail_only_in_the_pipeline(sql: str) -> SimpleNamespace:
        result = original(sql)
        driver.failures.clear()
        return result

    driver._result = lambda sql: fail_only_in_the_pipeline(sql) if _is_temporal(sql) else original(sql)

    arms, _ = await _recall(driver)

    assert arms == expected
    assert [_is_temporal(sql) for sql in driver.executed] == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("driver_type", [_Driver, _PipelineDriver])
async def test_oracle_text_error_keeps_semantic_and_temporal_arms(driver_type):
    arms, pool = await _recall(driver_type(failures={"text": TEXT_ERROR}))

    assert (_ids(arms, "semantic"), _ids(arms, "bm25"), _ids(arms, "temporal")) == ([1, 2], [], [4, 5])
    assert pool.acquisitions == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("driver_type", [_Driver, _PipelineDriver])
@pytest.mark.parametrize("arm", ["temporal", "semantic"])
async def test_persistent_arm_error_reaches_the_caller(driver_type, arm):
    driver = driver_type(failures={arm: "ORA-00942: table or view does not exist"})

    with pytest.raises(oracledb.DatabaseError, match="ORA-00942"):
        await _recall(driver, enable_text_search=False)


@pytest.mark.asyncio
async def test_bind_too_long_for_a_pipeline_operation_runs_sequentially():
    driver = _PipelineDriver()

    arms, _ = await _recall(driver, tags=[f"tag-{n:04d}" * 4 for n in range(200)])

    assert _ids(arms, "temporal") == [4, 5]
    assert (driver.pipelines, len(driver.executed)) == ([], 2)


@pytest.mark.asyncio
async def test_without_temporal_window_there_is_nothing_to_pipeline():
    driver = _PipelineDriver()

    await _recall(driver, temporal_window=None)

    assert (driver.pipelines, len(driver.executed)) == ([], 1)


@pytest.mark.asyncio
async def test_cancellation_invalidates_the_connection_without_retrying():
    started = asyncio.Event()

    class _Hanging(_PipelineDriver):
        async def run_pipeline(self, pipeline: Any, continue_on_error: bool = False) -> list[Any]:
            started.set()
            await asyncio.Event().wait()

    driver = _Hanging()
    pool = _Pool(driver)
    task = asyncio.create_task(
        PostgresMemories({}).recall_unified(
            conn=pool,
            bank_id="bank-1",
            fact_types=FACT_TYPES,
            query_embedding="[0.1, 0.2]",
            query_text="oracle",
            limit=10,
            temporal_window=WINDOW,
            enable_graph=False,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)

    assert driver.executed == []
    with pytest.raises(ConnectionError):
        await pool.conn.fetch("SELECT 1 FROM DUAL")


# ---------------------------------------------------------------------------
# Live database
# ---------------------------------------------------------------------------


async def _seed(backend: Any, bank_id: str, embeddings: Any) -> str:
    from hindsight_api.engine.retain.types import embedding_to_pgvector

    # More units per fact type than GRAPH_SEED_LIMIT, so the graph arm has non-seeds to reach.
    texts = [f"The Oracle pipelining project reached milestone {n}." for n in range(60)]
    vectors = await embeddings.encode(texts)
    # Direct SQL: the arms need exact dates, tags and links that retain would decide on its own.
    async with backend.acquire() as conn:
        for n, (text, vector) in enumerate(zip(texts, vectors)):
            when = WINDOW[0] + timedelta(days=n % 50)
            await conn.execute(
                "INSERT INTO memory_units (id, bank_id, text, embedding, fact_type, event_date, "
                "occurred_start, occurred_end, mentioned_at, tags) "
                "VALUES ($1, $2, $3, $4, $5, $6, $6, $6, $6, $7)",
                uuid.uuid4(),
                bank_id,
                text,
                embedding_to_pgvector(vector),
                FACT_TYPES[n % 2],
                when,
                ["milestone"] if n % 3 else ["other"],
            )
        await conn.execute(
            "INSERT INTO memory_links (from_unit_id, to_unit_id, link_type, weight, bank_id) "
            "SELECT a.id, b.id, 'semantic', 0.9, a.bank_id FROM memory_units a JOIN memory_units b "
            "ON b.bank_id = a.bank_id AND b.fact_type = a.fact_type AND b.id <> a.id WHERE a.bank_id = $1",
            bank_id,
        )
    query = await embeddings.encode(["Oracle pipelining milestone"])
    return embedding_to_pgvector(query[0])


class _CountingBackend:
    _wraps_backend = True

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.ops = backend.ops
        self.acquisitions = 0

    @asynccontextmanager
    async def acquire(self):
        self.acquisitions += 1
        async with self.backend.acquire() as conn:
            yield conn


@pytest.fixture()
async def live_bank(oracle_memory, request_context, embeddings):
    bank_id = f"test-pipeline-{uuid.uuid4().hex[:8]}"
    await oracle_memory.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
    backend = oracle_memory._backend
    try:
        query_embedding = await _seed(backend, bank_id, embeddings)
        yield SimpleNamespace(backend=backend, bank_id=bank_id, query_embedding=query_embedding)
    finally:
        await oracle_memory.delete_bank(bank_id, request_context=request_context)


async def _live_recall(bank: SimpleNamespace, **overrides: Any) -> tuple[dict, int]:
    backend = _CountingBackend(bank.backend)
    kwargs: dict[str, Any] = {
        "bank_id": bank.bank_id,
        "fact_types": FACT_TYPES,
        "query_embedding": bank.query_embedding,
        "query_text": "Oracle pipelining milestone",
        "limit": 20,
        "temporal_window": WINDOW,
        "enable_graph": False,
        "min_semantic": 0.0,
    }
    arms = await PostgresMemories({}).recall_unified(conn=backend, **(kwargs | overrides))
    return {ft: asdict(value) for ft, value in arms.items()}, backend.acquisitions


@pytest.fixture()
def live_pipelines(monkeypatch):
    """Statement count of every pipeline the real driver ran, with its per-operation errors."""
    runs: list[SimpleNamespace] = []
    original = oracledb.AsyncConnection.run_pipeline

    async def spy(self, pipeline, continue_on_error=False):
        results = await original(self, pipeline, continue_on_error)
        runs.append(SimpleNamespace(size=len(results), errors=[str(r.error) for r in results if r.error]))
        return results

    monkeypatch.setattr(oracledb.AsyncConnection, "run_pipeline", spy)
    return runs


@pytest.mark.oracle
@pytest.mark.asyncio
@pytest.mark.parametrize("filters", [{}, {"tags": ["milestone"], "created_after": WINDOW[0]}], ids=["all", "tagged"])
async def test_live_pipelined_recall_equals_sequential(live_bank, live_pipelines, monkeypatch, filters):
    from hindsight_api.engine.memories.ora import pipeline

    piped, acquisitions = await _live_recall(live_bank, **filters)
    assert [(run.size, run.errors) for run in live_pipelines] == [(2, [])]
    assert acquisitions == 1

    monkeypatch.setattr(pipeline, "supports_pipeline", lambda _conn: False)
    sequential, _ = await _live_recall(live_bank, **filters)

    assert len(live_pipelines) == 1
    assert piped == sequential
    assert all(_ids(piped, arm) for arm in ("semantic", "bm25", "temporal"))


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_live_recall_with_graph_uses_one_session(live_bank):
    arms, acquisitions = await _live_recall(live_bank, enable_graph=True)

    assert acquisitions == 1
    assert all(arms[fact_type]["graph"] for fact_type in FACT_TYPES)


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_live_oracle_text_error_keeps_the_other_arms(live_bank, live_pipelines, monkeypatch):
    from hindsight_api.engine.memories.ora import recall

    async def unparsable_text_query(*_args: Any, **_kwargs: Any) -> str:
        return "(("

    healthy, _ = await _live_recall(live_bank)
    live_pipelines.clear()
    monkeypatch.setattr(recall, "build_bm25_query_text", unparsable_text_query)

    arms, acquisitions = await _live_recall(live_bank)

    assert "ORA-29902" in live_pipelines[0].errors[0]
    assert acquisitions == 1
    assert _ids(arms, "bm25") == []
    assert _ids(arms, "semantic") == _ids(healthy, "semantic")
    assert _ids(arms, "temporal") == _ids(healthy, "temporal")
