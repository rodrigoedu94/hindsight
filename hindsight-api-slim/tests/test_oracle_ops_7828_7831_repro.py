"""Reproduction of issues #7828, #7829, #7830 and #7831 against a real Oracle database.

Every test states the behaviour PostgreSQL already has, so a failure on the official code is the
reproduction and a pass means the claim does not hold.

    ORACLE_ADMIN_DSN=oracle://system:oracle@localhost:1521/FREEPDB1 \
    uv run pytest tests/test_oracle_ops_7828_7831_repro.py -n0

The admin user only creates and drops a disposable schema. On Autonomous, set
ORACLE_TEST_TABLESPACE=DATA.
"""

import asyncio
import json
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import httpx
import pytest
import pytest_asyncio

from hindsight_api import MemoryEngine, RequestContext
from hindsight_api.api import create_app
from hindsight_api.config import clear_config_cache
from hindsight_api.engine.cross_encoder import RRFPassthroughCrossEncoder
from hindsight_api.engine.db.oracle import OracleBackend, _oracle_connect_params
from hindsight_api.engine.embeddings import Embeddings
from hindsight_api.engine.task_backend import WorkerTaskBackend

oracledb = pytest.importorskip("oracledb")

ADMIN_DSN = os.getenv("ORACLE_ADMIN_DSN")
TABLESPACE = os.getenv("ORACLE_TEST_TABLESPACE", "USERS")
T0 = datetime(2026, 1, 1, tzinfo=UTC)

pytestmark = [
    pytest.mark.oracle,
    pytest.mark.memory_backend_incompatible,
    pytest.mark.skipif(not ADMIN_DSN, reason="ORACLE_ADMIN_DSN not set"),
]


@contextmanager
def _connect(url: str):
    conn = oracledb.connect(**_oracle_connect_params(url))
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture(scope="module")
def schema_url():
    """A migrated schema of its own, exactly as the code under test creates it."""
    from hindsight_api.migrations import run_migrations

    owner, password = f"HS_{secrets.token_hex(5).upper()}", "Hs9" + secrets.token_hex(11)
    with _connect(ADMIN_DSN) as admin:
        cursor = admin.cursor()
        cursor.execute(
            f'CREATE USER {owner} IDENTIFIED BY "{password}" '
            f"DEFAULT TABLESPACE {TABLESPACE} QUOTA UNLIMITED ON {TABLESPACE}"
        )
        cursor.execute(
            "GRANT CREATE SESSION, CREATE TABLE, CREATE SEQUENCE, CREATE VIEW, CREATE PROCEDURE, "
            f"CREATE TRIGGER, CREATE TYPE, CTXAPP TO {owner}"
        )
    parsed = urlparse(ADMIN_DSN)
    url = parsed._replace(netloc=f"{owner}:{password}@{parsed.netloc.rpartition('@')[2]}").geturl()
    try:
        run_migrations(url)
        yield url
    finally:
        with _connect(ADMIN_DSN) as admin:
            try:
                admin.cursor().execute(f"DROP USER {owner} CASCADE")
            except oracledb.DatabaseError as exc:
                print(f"{owner} was not dropped: {exc}")


@pytest.fixture(autouse=True)
def _oracle_config(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    clear_config_cache()
    yield
    clear_config_cache()


@asynccontextmanager
async def _backend(url: str, **pool):
    backend = OracleBackend()
    await backend.initialize(url, min_size=1, **pool)
    try:
        yield backend
    finally:
        await backend.shutdown()


class _FakeEmbeddings(Embeddings):
    provider_name = "fake"
    dimension = 384

    async def initialize(self) -> None:
        pass

    async def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 383 for _ in texts]


@pytest.fixture
async def engine(schema_url):
    """The engine as an API process runs it: operations are queued, and nothing here claims them."""
    engine = MemoryEngine(
        db_url=schema_url,
        memory_llm_provider="mock",
        memory_llm_api_key="mock",
        memory_llm_model="mock",
        embeddings=_FakeEmbeddings(),
        cross_encoder=RRFPassthroughCrossEncoder(),
        pool_min_size=1,
        pool_max_size=4,
        run_migrations=False,
        task_backend=WorkerTaskBackend(),
        skip_llm_verification=True,
    )
    await engine.initialize()
    yield engine
    await engine.close()


@pytest.fixture
async def bank(engine):
    bank_id = f"bank-{secrets.token_hex(4)}"
    await engine.ensure_bank_profile(bank_id, request_context=RequestContext())
    return bank_id


# --- #7828: a UUID string compared with a JSON text field ----------------------------------------

SESSION_IDS = pytest.mark.parametrize(
    "session_id", [str(uuid.uuid4()), "plain-session"], ids=["uuid-session", "plain-session"]
)


async def _syncs(engine, bank: str) -> list[dict]:
    async with engine._backend.acquire() as conn:
        rows = await conn.fetch(
            "SELECT operation_id, next_retry_at FROM async_operations "
            "WHERE bank_id = $1 AND operation_type = 'session_sync' AND status = 'pending' ORDER BY created_at",
            bank,
        )
    return [dict(row) for row in rows]


async def _park(engine, bank: str) -> None:
    async with engine._backend.acquire() as conn:
        await conn.execute(
            "UPDATE async_operations SET next_retry_at = $2 WHERE bank_id = $1",
            bank,
            datetime.now(UTC) + timedelta(minutes=10),
        )


@SESSION_IDS
async def test_7828_a_waiting_session_sync_is_not_queued_twice(engine, bank, session_id):
    for _ in range(3):
        await engine.sessions._queue_sync(bank, session_id, RequestContext())
    assert len(await _syncs(engine, bank)) == 1


@SESSION_IDS
async def test_7828_a_parked_sync_is_brought_forward(engine, bank, session_id):
    await engine.sessions._queue_sync(bank, session_id, RequestContext())
    await _park(engine, bank)
    [parked] = await _syncs(engine, bank)
    await engine.sessions._queue_sync(bank, session_id, RequestContext(), now=True)
    after = {row["operation_id"]: row["next_retry_at"] for row in await _syncs(engine, bank)}
    assert after[parked["operation_id"]] is None, f"still parked, with {len(after)} syncs queued"


@SESSION_IDS
async def test_7828_a_due_sync_can_run_now(engine, bank, session_id):
    """What the user sees: some sync of the session is free to run, the parked one or another."""
    await engine.sessions._queue_sync(bank, session_id, RequestContext())
    await _park(engine, bank)
    await engine.sessions._queue_sync(bank, session_id, RequestContext(), now=True)
    assert any(row["next_retry_at"] is None for row in await _syncs(engine, bank))


# --- #7828 and #7829: webhook deliveries over HTTP -----------------------------------------------


async def _webhook(engine, bank: str, deliveries: int) -> uuid.UUID:
    webhook_id = uuid.uuid4()
    await engine.create_webhook(
        bank,
        webhook_id=webhook_id,
        url="https://example.com/hook",
        secret=None,
        event_types=["retain.completed"],
        enabled=True,
        http_config_json="{}",
        request_context=RequestContext(),
    )
    async with engine._backend.acquire() as conn:
        for n in range(deliveries):
            await engine._backend.ops.insert_webhook_delivery_task(
                conn,
                "async_operations",
                uuid.uuid4(),
                bank,
                json.dumps({"webhook_id": str(webhook_id), "event_type": "retain.completed", "url": "https://e.co"}),
                T0 - timedelta(minutes=n),
            )
    return webhook_id


async def test_7828_webhook_deliveries_are_listed(engine, bank):
    webhook_id = await _webhook(engine, bank, deliveries=3)
    app = create_app(engine, initialize_memory=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(f"/v1/default/banks/{bank}/webhooks/{webhook_id}/deliveries")
    assert response.status_code == 200, response.text
    assert len(response.json()["items"]) == 3


async def test_7829_every_page_of_webhook_deliveries_can_be_read(engine, bank):
    webhook_id = await _webhook(engine, bank, deliveries=5)
    app = create_app(engine, initialize_memory=False)
    seen, cursor = [], None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for _ in range(5):
            params = {"limit": 2} | ({"cursor": cursor} if cursor else {})
            response = await client.get(f"/v1/default/banks/{bank}/webhooks/{webhook_id}/deliveries", params=params)
            assert response.status_code == 200, response.text
            seen += [item["id"] for item in response.json()["items"]]
            cursor = response.json()["next_cursor"]
            if not cursor:
                break
    assert len(seen) == len(set(seen)) == 5


@pytest.mark.parametrize("cursor", ["2026-01-01 00:00:00.000000 +00:00", "2026-01-01T00:00:00+00:00"])
async def test_7829_a_text_cursor_is_accepted(schema_url, cursor):
    """Apart from #7828, which empties the first page: a webhook id that is not a UUID."""
    bank_id = f"bank-{secrets.token_hex(4)}"
    async with _backend(schema_url, max_size=2) as backend, backend.acquire() as conn:
        await conn.execute("INSERT INTO banks (bank_id) VALUES ($1)", bank_id)
        for n in range(3):
            await backend.ops.insert_webhook_delivery_task(
                conn, "async_operations", uuid.uuid4(), bank_id, '{"webhook_id": "plain"}', T0 - timedelta(minutes=n)
            )
        rows = await backend.ops.list_webhook_deliveries(conn, "async_operations", "plain", bank_id, 10, cursor)
    assert len(rows) == 2


# --- #7830: acquire timeout ----------------------------------------------------------------------


async def test_7830_a_full_pool_gives_up_after_the_acquire_timeout(schema_url):
    async with _backend(schema_url, max_size=1, acquire_timeout=2) as backend:

        async def acquire():
            async with backend.acquire() as conn:
                return await conn.fetchval("SELECT 1 FROM dual")

        async with backend.acquire():
            start = time.monotonic()
            try:
                await asyncio.wait_for(acquire(), 12)
                error = "acquired a connection from a full pool"
            except TimeoutError:
                error = "still waiting after 12 s with acquire_timeout=2"
            except oracledb.Error as exc:
                error = str(exc)
            waited = time.monotonic() - start
        assert "DPY-4005" in error, error
        assert 1.5 < waited < 6
        assert await acquire() == 1


# --- #7831: round trips per item -----------------------------------------------------------------


def _uid(kind: str, n: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"{kind}-{n}"))


BENCH = "bench"
SMALL, LARGE = 20, 100


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def bench_url(schema_url):
    async with _backend(schema_url, max_size=1) as backend, backend.acquire() as conn:
        await conn.execute("INSERT INTO banks (bank_id) VALUES ($1)", BENCH)
        await conn.executemany(
            "INSERT INTO entities (id, bank_id, canonical_name) VALUES ($1, $2, $3)",
            [(_uid("e", i), BENCH, f"entity {i}") for i in range(200)],
        )
        await conn.executemany(
            "INSERT INTO memory_units (id, bank_id, text, event_date, fact_type) VALUES ($1, $2, $3, $4, 'world')",
            [(_uid("u", i), BENCH, f"fact {i}", T0 + timedelta(hours=i)) for i in range(400)],
        )
        await conn.executemany(
            "INSERT INTO unit_entities (unit_id, entity_id) VALUES ($1, $2)",
            [(_uid("u", i), _uid("e", i % 200)) for i in range(400)],
        )
    return schema_url


def _bulk_insert_entities(ops, conn, n):
    names = [f"new {i}" if i % 2 else f"entity {i}" for i in range(n)]
    return ops.bulk_insert_entities(conn, "entities", BENCH, names, [T0] * n, ["regular"] * n)


def _fetch_missing_entity_ids(ops, conn, n):
    return ops.fetch_missing_entity_ids(conn, "entities", BENCH, [f"Entity {i}" for i in range(n)])


def _bulk_reassert_entities(ops, conn, n):
    pairs = sorted((_uid("e", i), f"entity {i}") for i in range(n))
    return ops.bulk_reassert_entities(
        conn, "entities", BENCH, [i for i, _ in pairs], [name for _, name in pairs], ["regular"] * n
    )


def _release_entity_postings(ops, conn, n):
    return ops.release_entity_postings(
        conn,
        "entity_maintenance_queue",
        "entities",
        "unit_entities",
        "memory_units",
        BENCH,
        [_uid("u", i) for i in range(n)],
    )


def _fetch_temporal_neighbors(ops, conn, n):
    return ops.fetch_temporal_neighbors(
        conn,
        "memory_units",
        BENCH,
        [_uid("u", i * 2) for i in range(n)],
        [T0 + timedelta(hours=i * 2) for i in range(n)],
        ["world"] * n,
        4,
    )


# Each call, and how many results it must report for n items.
HELPERS = {
    "bulk_insert_entities": (_bulk_insert_entities, len, lambda n: n),
    "fetch_missing_entity_ids": (_fetch_missing_entity_ids, len, lambda n: n),
    "bulk_reassert_entities": (_bulk_reassert_entities, lambda result: result, lambda n: None),
    "release_entity_postings": (_release_entity_postings, lambda result: result, lambda n: n),
    "fetch_temporal_neighbors": (_fetch_temporal_neighbors, len, lambda n: 4 * n),
}


def _trips(admin, sid) -> int:
    """Read from the admin session: Autonomous hides v$statname from ordinary users."""
    cursor = admin.cursor()
    cursor.execute(
        "SELECT s.value FROM v$sesstat s JOIN v$statname n ON n.statistic# = s.statistic# "
        "WHERE n.name = 'SQL*Net roundtrips to/from client' AND s.sid = :1",
        [int(sid)],
    )
    return cursor.fetchone()[0]


@pytest.mark.parametrize("name", HELPERS)
async def test_7831_round_trips_do_not_grow_with_the_items(bench_url, name):
    call, measure, expected = HELPERS[name]
    used = {}
    with _connect(ADMIN_DSN) as admin:
        async with _backend(bench_url, max_size=1) as backend:
            for n in (SMALL, LARGE):
                async with backend.acquire() as conn:
                    sid = await conn.fetchval("SELECT SYS_CONTEXT('USERENV', 'SID') FROM dual")
                    before = _trips(admin, sid)
                    result = await call(backend.ops, conn, n)
                    used[n] = _trips(admin, sid) - before
                    assert measure(result) == expected(n)
                    await conn._conn.rollback()
    print(f"{name}: {used[SMALL]} round trips for {SMALL} items, {used[LARGE]} for {LARGE}")
    assert used[LARGE] - used[SMALL] < (LARGE - SMALL) / 4, used
