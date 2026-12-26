"""API and worker startup must reject incompatible vectors without running migrations."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from hindsight_api import MemoryEngine
from hindsight_api.config import clear_config_cache
from hindsight_api.engine.db.oracle import OracleBackend
from hindsight_api.engine.task_backend import SyncTaskBackend, TaskBackend, WorkerTaskBackend
from hindsight_api.extensions.builtin.tenant import DefaultTenantExtension
from hindsight_api.extensions.tenant import Tenant
from hindsight_api.models import RequestContext
from hindsight_api.schema_context import _current_schema, get_current_schema


class _PoolExposed(Exception):
    """Stop the startup probe when the pool becomes available to the rest of the engine."""


@pytest.fixture(autouse=True)
def _oracle_config(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    monkeypatch.setenv("HINDSIGHT_API_WORKER_ENABLED", "false")
    monkeypatch.delenv("HINDSIGHT_API_MCP_AUTH_TOKEN", raising=False)
    clear_config_cache()
    yield
    clear_config_cache()


def _runtime_engine(monkeypatch, connection: AsyncMock, *, task_backend: TaskBackend | None = None) -> MemoryEngine:
    engine = MemoryEngine(
        db_url="oracle://localhost/unused",
        memory_llm_provider="none",
        memory_llm_model="none",
        embeddings=AsyncMock(provider_name="test", dimension=384),
        cross_encoder=AsyncMock(provider_name="test", blocking_init=False),
        query_analyzer=Mock(),
        run_migrations=False,
        task_backend=task_backend or SyncTaskBackend(),
        skip_llm_verification=True,
    )

    @asynccontextmanager
    async def acquire(self):
        yield connection

    monkeypatch.setattr(OracleBackend, "initialize", AsyncMock())
    monkeypatch.setattr(OracleBackend, "get_pool", Mock(side_effect=_PoolExposed))
    monkeypatch.setattr(OracleBackend, "acquire", acquire)
    monkeypatch.setattr(OracleBackend, "shutdown", AsyncMock())
    return engine


@pytest.mark.parametrize("column", ["VECTOR(1024,FLOAT32,DENSE)", "VECTOR(*,*,DENSE)"])
async def test_startup_refuses_incompatible_oracle_dimensions_without_migrations(monkeypatch, column):
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    original = get_current_schema()
    monkeypatch.setattr(engine._tenant_extension, "list_tenants", AsyncMock(return_value=[Tenant(schema="SECOND")]))

    async def fetchval(sql, *args):
        assert get_current_schema() == "SECOND"
        assert sql.lstrip().upper().startswith("SELECT ")
        if "VECTOR_DIMENSION_COUNT" in sql.upper():
            assert "MENTAL_MODELS" in sql.upper()
            assert "WHERE" in sql.upper() and "<>" in sql
            assert args == (384,)
            return 1024
        return column if args[0].upper() == "MENTAL_MODELS" else "VECTOR(384,FLOAT32,DENSE)"

    conn.fetchval.side_effect = fetchval
    with pytest.raises(RuntimeError, match="mental_models.*1024.*384"):
        await engine.initialize()
    assert get_current_schema() == original
    conn.execute.assert_not_called()
    OracleBackend.shutdown.assert_awaited_once()


async def test_empty_or_matching_flexible_vectors_allow_startup(monkeypatch):
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    conn.fetchval.side_effect = ["VECTOR(*,*,DENSE)", None, "VECTOR(*,*,DENSE)", None]
    with pytest.raises(_PoolExposed):
        await engine.initialize()
    assert conn.fetchval.await_count == 4
    conn.execute.assert_not_called()


async def test_checks_each_tenant_and_only_tables_owned_by_sql(monkeypatch):
    from hindsight_api.engine import memories

    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    tenants = [Tenant(schema="FIRST"), Tenant(schema="SECOND")]
    monkeypatch.setattr(engine._tenant_extension, "list_tenants", AsyncMock(return_value=tenants))
    store = memories.get_memories()
    monkeypatch.setattr(memories, "get_memories", Mock(return_value=Mock(wraps=store, store_owned=True)))
    probe = Mock()

    async def fetchval(sql, table):
        probe(get_current_schema(), table)
        return "VECTOR(384,FLOAT32,DENSE)"

    conn.fetchval.side_effect = fetchval
    with pytest.raises(_PoolExposed):
        await engine.initialize()
    assert probe.call_args_list == [call("FIRST", "MENTAL_MODELS"), call("SECOND", "MENTAL_MODELS")]


async def test_runtime_checks_configured_schema_when_the_tenant_list_is_empty(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    monkeypatch.setattr(engine._tenant_extension, "list_tenants", AsyncMock(return_value=[]))

    async def fetchval(sql, *args):
        assert get_current_schema() == "APP_DATA"
        return 1024 if "VECTOR_DIMENSION_COUNT" in sql else "VECTOR(*,*,DENSE)"

    conn.fetchval.side_effect = fetchval
    with pytest.raises(RuntimeError, match="memory_units.*1024.*384"):
        await engine.initialize()
    conn.execute.assert_not_called()
    OracleBackend.shutdown.assert_awaited_once()


@pytest.mark.parametrize("mode", ["api", "worker", "embedded"])
@pytest.mark.parametrize("incompatible", ["RUNTIME", "APP_DATA", None])
@pytest.mark.parametrize("tenant_schema", ["public", ""], ids=["public", "empty"])
async def test_runtime_checks_the_schemas_used_by_each_process(monkeypatch, mode, incompatible, tenant_schema):
    schemas = {"api": ["RUNTIME"], "worker": ["APP_DATA"], "embedded": ["RUNTIME", "APP_DATA"]}[mode]
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    monkeypatch.setenv("HINDSIGHT_API_WORKER_ENABLED", str(mode == "embedded"))
    clear_config_cache()
    conn = AsyncMock()
    task_backend = WorkerTaskBackend() if mode == "worker" else None
    engine = _runtime_engine(monkeypatch, conn, task_backend=task_backend)
    monkeypatch.setattr(engine, "_tenant_extension", DefaultTenantExtension({"schema": tenant_schema}))
    backend = OracleBackend()
    backend._default_schema = "RUNTIME"
    session = SimpleNamespace(current_schema="RUNTIME", stmtcachesize=0)
    checked = []

    async def fetchval(sql, *args):
        await backend._set_session_schema(session)
        schema = session.current_schema
        if "VECTOR_DIMENSION_COUNT" in sql:
            return 1024
        if args[0] == "MEMORY_UNITS":
            checked.append(schema)
        return "VECTOR(*,*,DENSE)" if schema == incompatible else "VECTOR(384,FLOAT32,DENSE)"

    conn.fetchval.side_effect = fetchval
    if incompatible in schemas:
        with pytest.raises(RuntimeError, match="memory_units.*1024.*384"):
            await engine.initialize()
        OracleBackend.shutdown.assert_awaited_once()
        assert checked[-1] == incompatible
    else:
        with pytest.raises(_PoolExposed):
            await engine.initialize()
        assert checked == schemas
    assert get_current_schema() == "APP_DATA"
    conn.execute.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "auth", "needs_default"),
    [
        ("api", "static", True),
        ("embedded", "static", True),
        ("worker", "static", True),
        ("api", "disabled", False),
        ("api", "tenant", False),
    ],
)
async def test_workers_and_legacy_mcp_need_the_default_outside_listed_tenants(monkeypatch, mode, auth, needs_default):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    monkeypatch.setenv("HINDSIGHT_API_WORKER_ENABLED", str(mode == "embedded"))
    monkeypatch.setenv("HINDSIGHT_API_MCP_ENABLED", str(auth != "disabled"))
    if auth != "tenant":
        monkeypatch.setenv("HINDSIGHT_API_MCP_AUTH_TOKEN", "test-only")
    clear_config_cache()
    conn = AsyncMock()
    task_backend = WorkerTaskBackend() if mode == "worker" else None
    engine = _runtime_engine(monkeypatch, conn, task_backend=task_backend)
    monkeypatch.setattr(engine, "_tenant_extension", DefaultTenantExtension({"schema": "TENANT_X"}))

    async def fetchval(sql, *args):
        if get_current_schema() == "TENANT_X":
            return "VECTOR(384,FLOAT32,DENSE)"
        assert get_current_schema() == "APP_DATA"
        return 1024 if "VECTOR_DIMENSION_COUNT" in sql else "VECTOR(*,*,DENSE)"

    conn.fetchval.side_effect = fetchval
    if needs_default:
        with pytest.raises(RuntimeError, match="memory_units.*1024.*384"):
            await engine.initialize()
        OracleBackend.shutdown.assert_awaited_once()
    else:
        with pytest.raises(_PoolExposed):
            await engine.initialize()
        assert conn.fetchval.await_count == 2
    conn.execute.assert_not_called()


@pytest.mark.parametrize(("configured", "mounted"), [(True, False), (False, True)])
async def test_app_mount_overrides_mcp_environment_for_runtime_schemas(monkeypatch, configured, mounted):
    from hindsight_api.api import create_app, mcp

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    monkeypatch.setenv("HINDSIGHT_API_MCP_ENABLED", str(configured))
    monkeypatch.setenv("HINDSIGHT_API_MCP_AUTH_TOKEN", "test-only")
    clear_config_cache()
    engine = _runtime_engine(monkeypatch, AsyncMock())
    monkeypatch.setattr(engine, "_tenant_extension", DefaultTenantExtension({"schema": "TENANT_X"}))
    monkeypatch.setattr(mcp, "MCP_AUTH_TOKEN", "test-only")
    monkeypatch.setattr(mcp, "create_mcp_servers", Mock())

    create_app(engine, http_api_enabled=False, mcp_api_enabled=mounted)
    expected = ["APP_DATA"] if mounted else ["TENANT_X"]
    assert await engine._oracle_runtime_schemas() == expected

    # Both the authenticated tenant and the default are reachable once HTTP is mounted.
    create_app(engine, http_api_enabled=True, mcp_api_enabled=False)
    assert await engine._oracle_runtime_schemas() == (["TENANT_X", "APP_DATA"] if mounted else ["TENANT_X"])


@pytest.mark.parametrize("worker_enabled", [True, False])
async def test_static_mcp_alone_never_enumerates_unused_tenants(monkeypatch, worker_enabled):
    from hindsight_api.api import create_app, mcp

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    monkeypatch.setenv("HINDSIGHT_API_WORKER_ENABLED", str(worker_enabled))
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    monkeypatch.setattr(engine._tenant_extension, "list_tenants", AsyncMock(side_effect=AssertionError("unused")))
    monkeypatch.setattr(mcp, "MCP_AUTH_TOKEN", "test-only")
    monkeypatch.setattr(mcp, "create_mcp_servers", Mock())
    create_app(engine, http_api_enabled=False, mcp_api_enabled=True)

    async def fetchval(sql, table):
        assert get_current_schema() == "APP_DATA"
        return "VECTOR(384,FLOAT32,DENSE)"

    conn.fetchval.side_effect = fetchval
    with pytest.raises(_PoolExposed):
        await engine.initialize()
    assert conn.fetchval.await_count == 2


@pytest.mark.parametrize("late_mcp", [True, False], ids=["http-first", "mcp-first"])
@pytest.mark.parametrize("explicit_init", [True, False], ids=["initialize", "request"])
async def test_late_mount_checks_only_new_schemas_and_keeps_the_first_app_running(monkeypatch, late_mcp, explicit_init):
    from hindsight_api.api import create_app, mcp
    from hindsight_api.engine.retain import bank_utils

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    monkeypatch.setenv("HINDSIGHT_API_WORKER_ENABLED", "false")
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    monkeypatch.setattr(engine, "_tenant_extension", DefaultTenantExtension({"schema": "TENANT_X"}))
    monkeypatch.setattr(mcp, "MCP_AUTH_TOKEN", "test-only")
    monkeypatch.setattr(mcp, "create_mcp_servers", Mock())
    first, late = ("TENANT_X", "APP_DATA") if late_mcp else ("APP_DATA", "TENANT_X")
    bad = late
    checked = []
    listing = AsyncMock(return_value=bank_utils.BankPage(banks=[], total=0))
    monkeypatch.setattr(bank_utils, "list_banks_page", listing)
    monkeypatch.setattr(engine, "_config_resolver", AsyncMock(), raising=False)

    async def fetchval(sql, table):
        if "VECTOR_DIMENSION_COUNT" in sql:
            return 1024
        if table == "MEMORY_UNITS":
            checked.append(get_current_schema())
            await asyncio.sleep(0)
        return "VECTOR(*,*,DENSE)" if get_current_schema() == bad else "VECTOR(384,FLOAT32,DENSE)"

    async def request(static):
        token = _current_schema.set(None)
        try:
            page = await engine.list_banks(request_context=RequestContext(mcp_authenticated=static))
            assert page["banks"] == [] and page["total"] == 0
        finally:
            _current_schema.reset(token)

    conn.fetchval.side_effect = fetchval
    create_app(engine, http_api_enabled=late_mcp, mcp_api_enabled=not late_mcp)
    with pytest.raises(_PoolExposed):
        await engine.initialize()
    assert checked == [first]
    # Simulate the rest of startup completing after the pool is exposed.
    engine._initialized = True
    create_app(engine, http_api_enabled=not late_mcp, mcp_api_enabled=late_mcp, initialize_memory=False)
    with pytest.raises(RuntimeError, match="memory_units.*1024.*384"):
        if explicit_init:
            await engine.initialize()
        else:
            await request(late_mcp)
    listing.assert_not_awaited()
    await request(not late_mcp)
    listing.assert_awaited_once()
    OracleBackend.shutdown.assert_not_awaited()
    assert checked == [first, late]

    bad = None
    await asyncio.gather(*(request(late_mcp) for _ in range(8)))
    await engine.initialize()
    await request(late_mcp)
    assert checked == [first, late, late]


async def test_a_slow_dimension_scan_does_not_block_another_tenant(monkeypatch):
    from hindsight_api.engine.db.oracle_migrations import OracleRuntimeDimensions

    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    dimensions = OracleRuntimeDimensions(engine._require_backend(), 384, store_owned_memories=False)
    scanning = asyncio.Event()
    release = asyncio.Event()

    async def fetchval(sql, table):
        if get_current_schema() == "SLOW":
            scanning.set()
            await release.wait()
        return "VECTOR(384,FLOAT32,DENSE)"

    async def check(schema):
        token = _current_schema.set(schema)
        try:
            await dimensions.check_current_schema()
        finally:
            _current_schema.reset(token)

    conn.fetchval.side_effect = fetchval
    slow = asyncio.create_task(check("SLOW"))
    try:
        await asyncio.wait_for(scanning.wait(), timeout=2)
        await asyncio.wait_for(check("FAST"), timeout=2)
        assert not slow.done()
    finally:
        release.set()
        await slow
    assert conn.fetchval.await_count == 4


@pytest.mark.parametrize("direct", [True, False])
async def test_http_only_ignores_static_mcp_settings(monkeypatch, direct):
    from hindsight_api.api import create_app, http

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    monkeypatch.setenv("HINDSIGHT_API_MCP_ENABLED", "true")
    monkeypatch.setenv("HINDSIGHT_API_MCP_AUTH_TOKEN", "test-only")
    monkeypatch.setenv("HINDSIGHT_API_WORKER_ENABLED", "false")
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    monkeypatch.setattr(engine, "_tenant_extension", DefaultTenantExtension({"schema": "TENANT_X"}))
    (http.create_app if direct else create_app)(memory=engine)

    async def fetchval(sql, table):
        assert get_current_schema() == "TENANT_X"
        return "VECTOR(384,FLOAT32,DENSE)"

    conn.fetchval.side_effect = fetchval
    with pytest.raises(_PoolExposed):
        await engine.initialize()
    assert conn.fetchval.await_count == 2


def _simulate_startup(monkeypatch, engine):
    async def initialize():
        await engine._check_runtime_dimensions()
        engine._initialized = True

    start = AsyncMock(side_effect=initialize)
    monkeypatch.setattr(engine, "_initialize", start)
    return start


async def test_first_authenticated_use_validates_an_unlisted_tenant_before_reading(monkeypatch):
    from hindsight_api.engine.retain import bank_utils

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    tenant = DefaultTenantExtension({"schema": "TENANT_X"})
    monkeypatch.setattr(tenant, "list_tenants", AsyncMock(return_value=[]))
    monkeypatch.setattr(engine, "_tenant_extension", tenant)
    listing = AsyncMock(return_value=bank_utils.BankPage(banks=[], total=0))
    monkeypatch.setattr(bank_utils, "list_banks_page", listing)
    monkeypatch.setattr(engine, "_config_resolver", AsyncMock(), raising=False)

    async def fetchval(sql, table):
        if "VECTOR_DIMENSION_COUNT" in sql:
            return 1024
        return "VECTOR(*,*,DENSE)" if get_current_schema() == "TENANT_X" else "VECTOR(384,FLOAT32,DENSE)"

    conn.fetchval.side_effect = fetchval
    _simulate_startup(monkeypatch, engine)
    with pytest.raises(RuntimeError, match="memory_units.*1024.*384"):
        await engine.list_banks(request_context=RequestContext())
    listing.assert_not_awaited()
    assert engine._initialized
    OracleBackend.shutdown.assert_not_awaited()


async def test_concurrent_first_requests_share_initialization_and_a_tenant_scan(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    tenant = DefaultTenantExtension({"schema": "TENANT_X"})
    monkeypatch.setattr(tenant, "list_tenants", AsyncMock(return_value=[]))
    monkeypatch.setattr(engine, "_tenant_extension", tenant)
    checked = []

    async def fetchval(sql, table):
        if table == "MEMORY_UNITS":
            checked.append(get_current_schema())
        await asyncio.sleep(0)
        return "VECTOR(384,FLOAT32,DENSE)"

    conn.fetchval.side_effect = fetchval
    start = _simulate_startup(monkeypatch, engine)
    schemas = await asyncio.gather(*(engine._authenticate_tenant(RequestContext()) for _ in range(8)))
    assert schemas == ["TENANT_X"] * 8
    start.assert_awaited_once()
    assert checked == ["APP_DATA", "TENANT_X"]


@pytest.mark.parametrize("already_running", [True, False])
async def test_standalone_mcp_lifespan_closes_only_the_engine_it_started(monkeypatch, already_running):
    from hindsight_api.api import create_app, mcp

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    clear_config_cache()
    conn = AsyncMock()
    conn.fetchval.return_value = "VECTOR(384,FLOAT32,DENSE)"
    engine = _runtime_engine(monkeypatch, conn)
    monkeypatch.setattr(mcp, "MCP_AUTH_TOKEN", "test-only")

    _simulate_startup(monkeypatch, engine)
    close = AsyncMock()
    monkeypatch.setattr(engine, "close", close)
    app = create_app(engine, http_api_enabled=False, mcp_api_enabled=True)
    if already_running:
        await engine.initialize()
    async with app.router.lifespan_context(app):
        assert engine._initialized
        assert conn.fetchval.await_count == 2
        close.assert_not_awaited()
    assert close.await_count == int(not already_running)


@pytest.mark.parametrize("initialize", [True, False])
async def test_mcp_only_lifespan_checks_dimensions_before_readiness(monkeypatch, initialize):
    from hindsight_api.api import create_app, mcp

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    monkeypatch.setattr(mcp, "MCP_AUTH_TOKEN", "test-only")
    conn.fetchval.side_effect = ["VECTOR(*,*,DENSE)", 1024]
    app = create_app(engine, http_api_enabled=False, mcp_api_enabled=True, initialize_memory=initialize)
    if initialize:
        with pytest.raises(RuntimeError, match="memory_units.*1024.*384"):
            async with app.router.lifespan_context(app):
                pytest.fail("MCP reported readiness before checking dimensions")
        OracleBackend.shutdown.assert_awaited_once()
    else:
        async with app.router.lifespan_context(app):
            assert not engine._initialized
        OracleBackend.initialize.assert_not_awaited()
        OracleBackend.shutdown.assert_not_awaited()


async def test_mcp_schema_is_checked_before_best_effort_alias_lookup(monkeypatch):
    import httpx

    from hindsight_api.api import create_app, mcp

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    tenant = DefaultTenantExtension({"schema": "TENANT_X"})
    monkeypatch.setattr(tenant, "list_tenants", AsyncMock(return_value=[]))
    monkeypatch.setattr(engine, "_tenant_extension", tenant)
    monkeypatch.setattr(mcp, "MCP_AUTH_TOKEN", None)
    lookup = AsyncMock(return_value="fixture")
    monkeypatch.setattr(engine, "resolve_bank_alias", lookup)
    conn.fetchval.side_effect = ["VECTOR(384,FLOAT32,DENSE)", "VECTOR(384,FLOAT32,DENSE)", "VECTOR(*,*,DENSE)", 1024]
    app = create_app(engine, http_api_enabled=False, mcp_api_enabled=True, initialize_memory=False)
    with pytest.raises(_PoolExposed):
        await engine.initialize()
    engine._initialized = True
    original = get_current_schema()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", trust_env=False) as client:
            with pytest.raises(RuntimeError, match="memory_units.*1024.*384"):
                await client.post("/mcp/fixture/", json={})
    assert get_current_schema() == original
    lookup.assert_not_awaited()
    OracleBackend.shutdown.assert_not_awaited()


@pytest.mark.parametrize("worker_only", [False, True], ids=["embedded", "standalone"])
async def test_worker_checks_queue_schema_even_when_only_named_tenants_are_listed(monkeypatch, worker_only):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    monkeypatch.setenv("HINDSIGHT_API_WORKER_ENABLED", str(not worker_only))
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn, task_backend=WorkerTaskBackend() if worker_only else None)
    monkeypatch.setattr(engine, "_tenant_extension", DefaultTenantExtension({"schema": "TENANT_X"}))

    async def fetchval(sql, table):
        assert sql.lstrip().upper().startswith("SELECT ")
        return "VECTOR(1024,FLOAT32,DENSE)" if get_current_schema() == "APP_DATA" else "VECTOR(384,FLOAT32,DENSE)"

    conn.fetchval.side_effect = fetchval
    with pytest.raises(RuntimeError, match="memory_units.*1024.*384"):
        await engine.initialize()
    conn.execute.assert_not_called()
    OracleBackend.shutdown.assert_awaited_once()


async def test_new_worker_tenant_is_checked_before_dispatch_and_can_retry(monkeypatch):
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn, task_backend=WorkerTaskBackend())
    _simulate_startup(monkeypatch, engine)
    dispatch = AsyncMock()
    monkeypatch.setattr(engine, "_run_task", dispatch)
    conn.fetchval.return_value = "VECTOR(384,FLOAT32,DENSE)"
    await engine.initialize()
    conn.fetchval.reset_mock()
    conn.fetchval.side_effect = ["VECTOR(*,*,DENSE)", 1024]
    task = {"type": "consolidation", "_schema": "LATE", "bank_id": "fixture"}
    original = _current_schema.set("OUTER")
    try:
        with pytest.raises(RuntimeError, match="memory_units.*1024.*384"):
            await engine.execute_task(task)
        dispatch.assert_not_awaited()
        assert get_current_schema() == "OUTER"
        assert task["_schema"] == "LATE"
        conn.fetchval.side_effect = None
        await engine.execute_task(task)
        assert get_current_schema() == "OUTER"
        assert dispatch.await_args.args[-1] == "LATE"
        dispatch.assert_awaited_once()
        assert conn.fetchval.await_count == 4
    finally:
        _current_schema.reset(original)


@pytest.mark.parametrize("tenant", ["", None], ids=["empty-tenant", "legacy"])
async def test_mcp_activates_the_same_schema_as_startup_even_with_an_ambient_tenant(monkeypatch, tenant):
    from hindsight_api.api import mcp

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "APP_DATA")
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    expected = "APP_DATA" if tenant is None else tenant
    monkeypatch.setattr(
        engine, "_tenant_extension", DefaultTenantExtension({"schema": "TENANT_X" if tenant is None else tenant})
    )
    engine._register_api_mount("static_mcp" if tenant is None else "tenant_mcp")
    _simulate_startup(monkeypatch, engine)
    conn.fetchval.return_value = "VECTOR(384,FLOAT32,DENSE)"
    await engine.initialize()
    conn.fetchval.side_effect = AssertionError("unexpected scan of an unrelated tenant")
    middleware = mcp.MCPMiddleware.__new__(mcp.MCPMiddleware)
    middleware.memory = engine
    previous = _current_schema.set("OUTER")
    try:
        token = await middleware._activate_schema(tenant)
        assert token is not None
        try:
            assert get_current_schema() == expected
        finally:
            _current_schema.reset(token)
        assert get_current_schema() == "OUTER"
    finally:
        _current_schema.reset(previous)


@pytest.mark.parametrize("with_http", [False, True], ids=["two-mcp", "http-and-mcp"])
@pytest.mark.parametrize("close_first", [0, 1])
async def test_shared_api_lifespans_start_once_and_close_after_the_last_user(monkeypatch, with_http, close_first):
    from fastapi import FastAPI

    from hindsight_api.api import create_app, mcp

    monkeypatch.setattr("gc.freeze", Mock())
    monkeypatch.setattr("hindsight_api.loop_watchdog.start_loop_watchdog", Mock(return_value=None))
    monkeypatch.setattr("hindsight_api.loop_lag.install", Mock())
    monkeypatch.setenv("HINDSIGHT_API_WORKER_ENABLED", "false")
    clear_config_cache()
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    start = _simulate_startup(monkeypatch, engine)
    close = AsyncMock()
    monkeypatch.setattr(engine, "close", close)
    servers = Mock(multi_bank_app=FastAPI(), single_bank_app=FastAPI(), knowledge_bank_app=FastAPI())
    monkeypatch.setattr(mcp, "create_mcp_servers", Mock(return_value=servers))
    apps = [
        create_app(engine, http_api_enabled=with_http, mcp_api_enabled=not with_http),
        create_app(engine, http_api_enabled=False, mcp_api_enabled=True),
    ]

    async def fetchval(sql, table):
        await asyncio.sleep(0)
        return "VECTOR(384,FLOAT32,DENSE)"

    conn.fetchval.side_effect = fetchval
    ready = [asyncio.Event(), asyncio.Event()]
    done = [asyncio.Event(), asyncio.Event()]

    async def serve(index):
        app = apps[index]
        async with app.router.lifespan_context(app):
            ready[index].set()
            await done[index].wait()

    tasks = [asyncio.create_task(serve(i)) for i in range(2)]
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in ready)), timeout=5)
        start.assert_awaited_once()
        done[close_first].set()
        await tasks[close_first]
        close.assert_not_awaited()
        await engine._check_authenticated_schema()
        assert conn.fetchval.await_count == 2
    finally:
        for event in done:
            event.set()
        await asyncio.gather(*tasks)
    close.assert_awaited_once()


async def test_failed_read_closes_the_runtime_pool(monkeypatch):
    conn = AsyncMock()
    engine = _runtime_engine(monkeypatch, conn)
    conn.fetchval.side_effect = TimeoutError("catalog unavailable")
    with pytest.raises(TimeoutError, match="catalog unavailable"):
        await engine.initialize()
    OracleBackend.shutdown.assert_awaited_once()
