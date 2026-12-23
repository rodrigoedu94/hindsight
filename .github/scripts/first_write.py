"""Time synthetic session writes on a disposable schema. Codex 2026-12-23 18:51 UTC. Updated 19:02 UTC."""

import asyncio
import logging
import os
import re
import time
from collections import Counter
from contextlib import contextmanager
from functools import wraps

import oracledb
import pytest

TABLES = "('SESSIONS','SESSION_TURNS','SESSION_MOMENTS')"
BANK = "synthetic-latency"
CLOCK = time.perf_counter


def emit(*values):
    print("METRIC", *values, flush=True)


def require(value):
    if not value:
        raise AssertionError("Unexpected benchmark state")


def sql_tag(statement):
    sql = str(statement).upper()
    op = re.match(r"\s*(\w+)", sql)
    table = re.search(r"\b(SESSION_TURNS|SESSION_MOMENTS|SESSIONS|BANKS|ASYNC_OPERATIONS)\b", sql)
    return "sql_" + (op[1] if op else "reuse") + "_" + (table[1] if table else "other")


class Timings:
    def __init__(self):
        self.active = None
        self.ms = Counter()
        self.calls = Counter()

    @contextmanager
    def stage(self, name):
        start = CLOCK()
        ms, calls = self.ms, self.calls
        try:
            yield
        finally:
            ms[name] += (CLOCK() - start) * 1000
            calls[name] += 1

    def wrap(self, patch, target, name, label=None):
        method = getattr(target, name)

        @wraps(method)
        async def trace(*args, **kwargs):
            if not self.active:
                return await method(*args, **kwargs)
            key = label or name
            if key == "sql":
                key = sql_tag(args[1] if len(args) > 1 else kwargs.get("statement"))
            if self.active is not asyncio.current_task():
                key = "concurrent_" + key
            with self.stage(key):
                return await method(*args, **kwargs)

        patch.setattr(target, name, trace)

    def report(self, case):
        for label, value in self.ms.items():
            emit(case, label, self.calls[label], round(value, 3))
        self.ms = Counter()
        self.calls = Counter()


def instrument(patch, meter, engine):
    from hindsight_api.engine.db import oracle
    from hindsight_api.engine.sessions import _append, service

    for name in ("execute", "executemany"):
        meter.wrap(patch, oracledb.AsyncCursor, name, "sql")
    meter.wrap(patch, oracledb.AsyncConnection, "commit")
    meter.wrap(patch, oracle, "acquire_conn")
    meter.wrap(patch, oracle.OracleBackend, "_set_session_schema")
    meter.wrap(patch, oracle.OracleBackend, "_release_or_drop_conn")
    for name in ("_ensure_bank_exists", "_write_in_bank"):
        meter.wrap(patch, engine, name)
    for name in ("_authorize", "_defaults", "_turns_appended", "_maybe_queue_sync"):
        meter.wrap(patch, engine.sessions, name)
    for name in (
        "insert_session_row",
        "lock_session_for_append",
        "_ensure_locked_row",
        "_apply_turn_end",
        "_apply_and_save_feedback",
        "_deliver_waiting_thoughts",
        "update_session_after_append",
    ):
        meter.wrap(patch, _append, name)
    meter.wrap(patch, service, "execute_append_tx")
    meter.wrap(patch, engine.sessions.turns, "stored_ids")
    meter.wrap(patch, engine.sessions.turns, "append", "insert_turns")


def segments(cur, case):
    for kind, view in (("table", "user_tables"), ("lob", "user_lobs"), ("index", "user_indexes")):
        rows = cur.execute(
            f"SELECT table_name, segment_created, COUNT(*) FROM {view} WHERE table_name IN {TABLES} "
            "GROUP BY table_name, segment_created ORDER BY 1,2"
        ).fetchall()
        for table, created, count in rows:
            emit(case, kind, table, created, count)


def verify(cur, sid, expected):
    args = [BANK, sid]
    ids = cur.execute("SELECT message_id FROM session_turns WHERE bank_id=:1 AND session_id=:2", args).fetchall()
    require(len(ids) == len(expected) and {row[0] for row in ids} == expected)
    start = CLOCK()
    hits = cur.execute(
        "SELECT COUNT(*) FROM session_turns WHERE bank_id=:1 AND session_id=:2 AND CONTAINS(text,'juniper')>0",
        args,
    ).fetchone()[0]
    require(hits == len(expected))
    emit("verified", sid, len(ids), hits, round((CLOCK() - start) * 1000, 3))


def reserve(cur, mode):
    # Materialize segments without storing fixture rows. Use different SQL from the engine.
    inserts = {
        "session_turns": "INSERT INTO session_turns (bank_id,session_id,seq,role,text,data,message_id) "
        "VALUES (:1,'preflight',1,'user','juniper preflight','{}','prime')",
        "sessions": "INSERT INTO sessions (bank_id,session_id,document_id) VALUES (:1,'preflight','prime')",
        "session_moments": "INSERT INTO session_moments (bank_id,session_id,seq,record) VALUES (:1,'preflight',1,'{}')",
    }
    targets = ["session_turns"] if mode == "prime" else list(inserts)
    for table in targets:
        start = CLOCK()
        try:
            cur.execute(inserts[table], [BANK])
        finally:
            cur.connection.rollback()
        emit("preflight", table, 1, round((CLOCK() - start) * 1000, 3))
        require(cur.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0)


def batch(number):
    from hindsight_api.engine.sessions.models import SessionAppendRequest, SessionMessage, SessionOptions

    return SessionAppendRequest(
        messages=[
            SessionMessage(
                id=f"turn-{number}-{i}", role=role, content=f"Juniper synthetic release review item {number} step {i}"
            )
            for i, role in enumerate(("user", "assistant", "assistant"))
        ],
        session=SessionOptions(document=True, thoughts=True),
    )


async def exercise(engine, rc, cur, mode):
    # No asynchronous inference, retention or worker polling inside the measurement.
    from unittest.mock import AsyncMock

    meter = Timings()

    async def append(label, sid, request):
        cpu = time.process_time()
        meter.active = asyncio.current_task()
        try:
            with meter.stage("wall"):
                await engine.sessions.append(BANK, sid, request, request_context=rc)
        finally:
            meter.active = None
        emit(label, "cpu", 1, round((time.process_time() - cpu) * 1000, 3))
        meter.report(label)

    segments(cur, "before")
    if mode != "cold":
        # The observer connection is dedicated. Do not block the engine's event loop.
        await asyncio.to_thread(reserve, cur, mode)
        segments(cur, "reserved")
    first, second = batch(1), batch(2)
    first_ids = {m.id for m in first.messages}
    all_ids = first_ids | {m.id for m in second.messages}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine.sessions, "_queue", AsyncMock(return_value=None))
        instrument(patch, meter, engine)
        for i in range(5):
            sid = f"sample-{i}"
            await append(f"new{i}", sid, first)
            if i == 0:
                segments(cur, "after")
            verify(cur, sid, first_ids)
            await append(f"next{i}", sid, second)
            await append(f"retry{i}", sid, second)
            verify(cur, sid, all_ids)
    segments(cur, "final")
    emit("complete", mode, "sessions", 5, "unique", 30, "retried", 15)


def make_engine(url):
    from hindsight_api.engine.memory_engine import MemoryEngine
    from hindsight_api.engine.task_backend import SyncTaskBackend
    from tests.oracle_wave4_support import DateparserQueryAnalyzer, StubCrossEncoder, StubEmbeddings

    return MemoryEngine(
        db_url=url,
        memory_llm_provider="mock",
        memory_llm_model="mock",
        embeddings=StubEmbeddings(),
        cross_encoder=StubCrossEncoder("oracle", scores=[1.0] * 200, sigmoid_temperature=3.5),
        query_analyzer=DateparserQueryAnalyzer(),
        pool_min_size=1,
        pool_max_size=4,
        run_migrations=False,
        task_backend=SyncTaskBackend(),
        skip_llm_verification=True,
    )


async def test_flow(url, owner, mode="cold"):
    from hindsight_api.config import clear_config_cache
    from hindsight_api.engine.db.oracle import _oracle_connect_params
    from hindsight_api.models import RequestContext

    require(mode in ("cold", "prime", "all"))
    require(os.environ["HINDSIGHT_API_DATABASE_URL"] == url and os.environ["HINDSIGHT_API_DATABASE_SCHEMA"] == owner)
    require(owner == "HS_CI" or re.fullmatch(r"HS_TEST_133_[A-F0-9]{10}", owner))
    clear_config_cache()
    start = CLOCK()
    engine = make_engine(url)
    rc = RequestContext()
    try:
        await engine.initialize()
        emit(
            "init_ms", round(1000 * (CLOCK() - start), 2), "cores", os.cpu_count(), "load", round(os.getloadavg()[0], 2)
        )
        start = CLOCK()
        await engine.ensure_bank_profile(bank_id=BANK, request_context=rc)
        await engine.retain_async(
            BANK, "Synthetic Juniper policy requires a pinned digest.", document_id="seed", request_context=rc
        )
        emit("seed_ms", round(1000 * (CLOCK() - start), 2))
        with oracledb.connect(**_oracle_connect_params(url)) as conn:
            cur = conn.cursor()
            require(
                cur.execute("SELECT USER, SYS_CONTEXT('USERENV','CURRENT_SCHEMA') FROM dual").fetchone()
                == (owner, owner)
            )
            require(cur.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0)
            emit("version", conn.version, "mode", mode)
            await exercise(engine, rc, cur, mode)
    finally:
        await engine.close()
        clear_config_cache()


def container():
    from urllib.parse import quote, urlencode

    from adb_free_check import ALIAS, STATE, WALLET, secret

    require(os.environ.get("GITHUB_ACTIONS") == "true" and STATE.is_dir())
    query = urlencode(dict(dsn=ALIAS, config_dir=WALLET, wallet_location=WALLET, wallet_password=secret("WALLET")))
    url = f"oracle+oracledb://HS_CI:{quote(secret('OWNER'))}@/?{query}"
    os.environ.update(
        HINDSIGHT_API_DATABASE_URL=url,
        HINDSIGHT_API_DATABASE_SCHEMA="HS_CI",
        HINDSIGHT_API_DATABASE_BACKEND="oracle",
        HINDSIGHT_API_RUN_MIGRATIONS_ON_STARTUP="false",
        HINDSIGHT_API_WORKER_ENABLED="false",
        HINDSIGHT_API_LLM_PROVIDER="mock",
        HINDSIGHT_API_RETAIN_LLM_PROVIDER="mock",
        HINDSIGHT_API_REFLECT_LLM_PROVIDER="mock",
        HINDSIGHT_API_CONSOLIDATION_LLM_PROVIDER="mock",
        HINDSIGHT_API_RETAIN_EXTRACTION_MODE="chunks",
        HINDSIGHT_API_ENABLE_SESSIONS="true",
    )
    asyncio.run(test_flow(url, "HS_CI", os.environ["TRIAL"]))


if __name__ == "__main__":
    import traceback

    logging.disable(logging.CRITICAL)
    try:
        container()
    except Exception as exc:
        emit(
            "error",
            type(exc).__name__,
            *re.findall(r"(?:ORA|DPY|DRG)-[0-9]+", str(exc))[:5],
            *[f"{os.path.basename(f.filename)}:{f.lineno}" for f in traceback.extract_tb(exc.__traceback__)[-7:]],
        )
        raise SystemExit(1) from None
