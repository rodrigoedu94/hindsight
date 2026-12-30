"""Oracle Free regression only. The privileged setup process exits before pytest starts."""

import asyncio
import os
import sys
from array import array
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import oracledb
import pytest

DSN = "127.0.0.1:1521/FREEPDB1"
TABLES = ("MEMORY_UNITS", "MENTAL_MODELS")
COLUMNS = {"FIXED": "VECTOR(384,FLOAT32)", "FLEX": "VECTOR(*,*)"}


def create_schema(cursor: oracledb.Cursor, kind: str, definition: str, state: str) -> None:
    owner = f"HS_{kind}_{state}"
    cursor.execute(f"CREATE USER {owner} NO AUTHENTICATION DEFAULT TABLESPACE users QUOTA 10M ON users")
    for table in TABLES:
        name = f"{owner}.{table}"
        cursor.execute(f"CREATE TABLE {name} (embedding {definition})")
        if state == "FILLED":
            cursor.execute(f"INSERT INTO {name} VALUES (:v)", v=array("f", [0.1] * 384))
        cursor.execute(f"GRANT READ ON {name} TO HS_READER")


def prepare() -> None:
    with oracledb.connect(user="system", password=os.environ["ORACLE_PASSWORD"], dsn=DSN) as db:
        cursor = db.cursor()
        (banner,) = cursor.execute("SELECT banner_full FROM v$version").fetchone()
        print(banner)
        assert "Free" in banner and cursor.execute("SELECT sys_context('USERENV','CON_NAME')").fetchone() == (
            "FREEPDB1",
        )
        password = os.environ["READER_PASSWORD"]
        cursor.execute(f'CREATE USER HS_READER IDENTIFIED BY "{password}"')
        cursor.execute("GRANT CREATE SESSION TO HS_READER")
        for kind, definition in COLUMNS.items():
            for state in ("EMPTY", "FILLED"):
                create_schema(cursor, kind, definition, state)
        db.commit()


def audit_sql(monkeypatch: pytest.MonkeyPatch, owner: str) -> list[str]:
    execute = oracledb.AsyncCursor.execute
    reads: list[str] = []

    async def observe(cursor: oracledb.AsyncCursor, statement: str, *args: Any, **kwargs: Any) -> Any:
        sql = " ".join(statement.upper().split())
        if not (sql.startswith("SELECT ") or sql == "ALTER SESSION DISABLE PARALLEL DML"):
            pytest.fail("Unexpected statement on runtime connection")
        if "FROM ALL_TAB_COLUMNS" in sql:
            with cursor.connection.cursor() as identity:
                await execute(identity, "SELECT user, sys_context('USERENV','CURRENT_SCHEMA') FROM dual")
                assert await identity.fetchone() == ("HS_READER", owner)
                await execute(identity, "SELECT privilege FROM session_privs")
                assert await identity.fetchall() == [("CREATE SESSION",)]
            reads.append(args[0]["1"])
        return await execute(cursor, statement, *args, **kwargs)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Unexpected Oracle execution path during startup")

    monkeypatch.setattr(oracledb.AsyncCursor, "execute", observe)
    for target in (oracledb.Cursor, oracledb.AsyncCursor):
        for method in ("executemany", "callproc", "callfunc"):
            monkeypatch.setattr(target, method, forbidden)
    monkeypatch.setattr(oracledb.Cursor, "execute", forbidden)
    return reads


async def health(app: Any) -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["database"] == "connected"


async def api(engine: Any) -> None:
    from hindsight_api.api import create_app

    app = create_app(memory=engine, initialize_memory=True)
    async with app.router.lifespan_context(app):
        await health(app)


def worker(monkeypatch: pytest.MonkeyPatch) -> None:
    from hindsight_api.worker import main

    def server(app: Any, host: str, port: int) -> SimpleNamespace:
        async def serve() -> None:
            try:
                await health(app)
            finally:
                stop()

        return SimpleNamespace(serve=serve)

    def install(loop: Any, handler: Any) -> bool:
        nonlocal stop
        stop = handler
        return True

    stop = None
    monkeypatch.setattr(sys, "argv", ["hindsight-worker"])
    monkeypatch.setattr(main, "configure_stdio", lambda: None)
    monkeypatch.setattr(main, "print", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(main, "_install_shutdown_signal_handlers", install)
    monkeypatch.setattr(main, "_arm_exit_backstop", lambda seconds: None)
    monkeypatch.setattr(main, "_http_server", server)
    monkeypatch.setattr(main.WorkerPoller, "run", AsyncMock())
    main.main()


@pytest.mark.parametrize("kind", COLUMNS)
@pytest.mark.parametrize("scenario", ["empty", "matching", "mismatch"])
@pytest.mark.parametrize("role", ["api", "worker"])
def test_startup(monkeypatch: pytest.MonkeyPatch, role: str, scenario: str, kind: str) -> None:
    import hindsight_api
    from hindsight_api.config import clear_config_cache, get_config
    from hindsight_api.engine.memory_engine import MemoryEngine
    from tests.oracle_wave4_support import DateparserQueryAnalyzer, StubCrossEncoder, StubEmbeddings

    state = "EMPTY" if scenario == "empty" else "FILLED"
    model = 384 if scenario == "matching" else 1024
    owner = f"HS_{kind}_{state}"
    url = f"oracle://HS_READER:{os.environ['READER_PASSWORD']}@{DSN}"
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", url)
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", owner)
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    monkeypatch.setenv("HINDSIGHT_API_RUN_MIGRATIONS_ON_STARTUP", "false")
    monkeypatch.setenv("HINDSIGHT_API_WORKER_ENABLED", "false")
    monkeypatch.setenv("HINDSIGHT_API_LLM_PROVIDER", "mock")
    monkeypatch.setenv("HINDSIGHT_API_MENTAL_MODEL_REFRESH_TICK_SECONDS", "0")
    monkeypatch.setenv("HINDSIGHT_API_RETENTION_SWEEP_INTERVAL_SECONDS", "0")
    clear_config_cache()
    assert get_config().run_migrations_on_startup is False
    reads = audit_sql(monkeypatch, owner)

    def engine(**options: Any) -> MemoryEngine:
        instance = MemoryEngine(
            db_url=url,
            embeddings=StubEmbeddings(dim=model),
            cross_encoder=StubCrossEncoder("test"),
            query_analyzer=DateparserQueryAnalyzer(),
            skip_llm_verification=True,
            pool_min_size=1,
            pool_max_size=2,
            **options,
        )
        assert instance._run_migrations is False
        return instance

    ready = AsyncMock(wraps=health)
    monkeypatch.setattr(sys.modules[__name__], "health", ready)

    def start() -> None:
        if role == "worker":
            monkeypatch.setattr(hindsight_api, "MemoryEngine", engine)
            worker(monkeypatch)
        else:
            asyncio.run(api(engine(run_migrations=get_config().run_migrations_on_startup)))

    if scenario == "mismatch":
        with pytest.raises(RuntimeError, match=r"memory_units\.embedding.*\b384\b.*\b1024\b"):
            start()
        ready.assert_not_called()
        assert reads == ["MEMORY_UNITS"]
    else:
        start()
        ready.assert_awaited_once()
        assert reads == list(TABLES)


if __name__ == "__main__":
    prepare()
