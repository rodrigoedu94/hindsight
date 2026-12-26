"""Oracle rename-bank connection selection. Updated 2026-12-26 21:36 UTC by Codex (LIN-547)."""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from hindsight_api.admin import cli as admin_cli
from hindsight_api.admin import rename_oracle
from hindsight_api.admin.rename_oracle import OracleRenameRequest, RenameBankError, rename_bank_oracle
from hindsight_api.engine.db import oracle as oracle_db
from hindsight_api.schema_context import _current_schema, get_current_schema
from tests.test_oracle_26ai_pool_and_fetch_tuning import _DrcpReattachedConnection
from tests.test_oracle_rename_bank import UUID_BANK_A, UUID_BANK_B, _ctx, _make_rename_harness


@pytest.mark.asyncio
@pytest.mark.parametrize(("schema", "expected"), [("Owner", "Owner"), ("OWNER", None), ("public", None)])
async def test_migration_session_preserves_the_exact_tenant_schema(monkeypatch, schema, expected):
    monkeypatch.setattr(rename_oracle, "_disable_parallel_dml", AsyncMock())
    conn = AsyncMock()
    target = expected or "OWNER"
    conn.fetchrow.side_effect = [{"schema_name": "OWNER"}, {"schema_name": target}]
    resolved = await rename_oracle._configure_oracle_session(conn, object(), schema)
    assert resolved.owner == expected
    assert resolved.label == target
    conn.execute_ddl.assert_awaited_once_with(f'ALTER SESSION SET CURRENT_SCHEMA = "{target}"')


@pytest.mark.asyncio
@pytest.mark.parametrize("login", ["ABCDEF0123456789ABCDEF0123456789", "tenant::internal", "TEAM LIMIT 1"])
@pytest.mark.parametrize("kind", ["default", "owner", "tenant"])
async def test_login_and_schema_are_literal_in_the_real_oracle_adapter(monkeypatch, login, kind):
    schema = {"default": "public", "owner": login, "tenant": "Tenant"}[kind]
    statements = []
    current = "TENANT_B"

    async def execute(sql, *args):
        nonlocal current
        statements.append(sql)
        if sql.startswith("ALTER SESSION"):
            current = sql.split('"')[1]

    async def fetchone():
        return (login if "SESSION_USER" in statements[-1] else current,)

    cursor = SimpleNamespace(
        execute=execute, rowcount=0, description=[("SCHEMA_NAME",)], fetchone=fetchone, close=lambda: None
    )
    raw = SimpleNamespace(cursor=lambda: cursor)
    monkeypatch.setattr(rename_oracle, "_disable_parallel_dml", AsyncMock())
    resolved = await rename_oracle._configure_oracle_session(oracle_db.OracleConnection(raw), raw, schema)
    assert current == resolved.label == (login if schema == "public" else schema)
    assert resolved.owner == ("Tenant" if schema == "Tenant" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["TENANT::text", "TEAM LIMIT 1"])
async def test_qualified_ddl_keeps_literal_owners_during_prepare_and_restore(monkeypatch, owner):
    statements = []

    async def execute(sql, *args):
        statements.append(sql)

    cursor = SimpleNamespace(execute=execute, rowcount=0, close=lambda: None)
    conn = oracle_db.OracleConnection(SimpleNamespace(cursor=lambda: cursor))
    table = rename_oracle.OracleBankTable("MEMORY_UNITS", True, False, owner)
    fk = rename_oracle.OracleForeignKey(
        table_name="MEMORY_UNITS",
        constraint_name="FK_BANK",
        columns=("BANK_ID",),
        r_owner="PARENT::text",
        r_table_name="BANKS",
        r_columns=("BANK_ID",),
        delete_rule="NO ACTION",
        status="ENABLED",
        owner=owner,
    )
    plan = rename_oracle._SchemaRestorePlan(owner=owner)
    await rename_oracle._enable_row_movement(conn, [table], plan.row_movement)
    await rename_oracle._prepare_oracle_fks(conn, [fk], plan.fks)
    monkeypatch.setattr(rename_oracle, "_current_bank_id_fks", AsyncMock(return_value={fk.key: object()}))
    assert await rename_oracle._undo_schema_changes(conn, plan) == {}
    assert statements == [
        f'ALTER TABLE "{owner}"."MEMORY_UNITS" ENABLE ROW MOVEMENT',
        fk.drop_constraint_sql(),
        fk.add_constraint_sql("DEFERRABLE INITIALLY IMMEDIATE"),
        fk.drop_constraint_sql(),
        fk.add_constraint_sql("NOT DEFERRABLE"),
        f'ALTER TABLE "{owner}"."MEMORY_UNITS" DISABLE ROW MOVEMENT',
    ]
    assert all('REFERENCES "PARENT::text"."BANKS"' in sql for sql in statements if "ADD CONSTRAINT" in sql)


@pytest.mark.asyncio
async def test_missing_session_user_prevents_rename(monkeypatch):
    monkeypatch.setattr(rename_oracle, "_disable_parallel_dml", AsyncMock())
    conn = AsyncMock()
    conn.fetchrow.return_value = None
    with pytest.raises(RenameBankError, match="SESSION_USER"):
        await rename_oracle._configure_oracle_session(conn, object(), "public")
    conn.execute_ddl.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("schema", ["OWNER", "public", "Owner"])
async def test_native_files_use_the_resolved_tenant_even_for_the_connected_owner(monkeypatch, schema):
    conn = AsyncMock()
    conn.fetchrow.side_effect = [{"schema_name": "OWNER"}, {"schema_name": "Owner" if schema == "Owner" else "OWNER"}]
    session = rename_oracle.OracleAdminSession(conn=conn, raw_conn=AsyncMock())
    monkeypatch.setattr(rename_oracle._OwnedOracleSessions, "open", AsyncMock(return_value=session))
    monkeypatch.setattr(rename_oracle, "_disable_parallel_dml", AsyncMock())
    monkeypatch.setattr(rename_oracle, "rename_bank_oracle", AsyncMock(return_value={"banks": 1}))
    monkeypatch.setattr(rename_oracle, "OracleBackend", AsyncMock)
    keys = AsyncMock(return_value=[{"table_name": "attachments", "key": f"tenants/{schema}/banks/old/file"}])
    catalog = SimpleNamespace(admin_bank_file_keys=keys, admin_repoint_file_key=AsyncMock())
    monkeypatch.setattr(rename_oracle, "sql_memories", lambda: catalog)
    seen = []

    async def record_tenant(*args, **kwargs):
        seen.append(get_current_schema())
        return b"payload"

    storage = SimpleNamespace(retrieve=record_tenant, store=record_tenant, delete_prefix=record_tenant)
    monkeypatch.setattr(rename_oracle, "create_file_storage", lambda **kwargs: storage)
    token = _current_schema.set("TENANT_B")
    try:
        request = OracleRenameRequest("oracle://owner@db.invalid/TEST", schema, "old", "new", False)
        await rename_oracle.run_rename_bank_oracle(request)
        assert get_current_schema() == "TENANT_B"
        assert seen == ["Owner" if schema == "Owner" else "OWNER"] * 3
        catalog.admin_repoint_file_key.assert_awaited_once()
        session.raw_conn.commit.assert_awaited_once()
    finally:
        _current_schema.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("schema", "active"), [("Owner", "OWNER"), ("Owner", None), ("OWNER", "TENANT_B"), ("public", None)]
)
async def test_migration_session_refuses_an_unconfirmed_tenant(monkeypatch, schema, active):
    monkeypatch.setattr(rename_oracle, "_disable_parallel_dml", AsyncMock())
    conn = AsyncMock()
    conn.fetchrow.side_effect = [{"schema_name": "OWNER"}, {"schema_name": active}]
    with pytest.raises(RenameBankError, match="CURRENT_SCHEMA"):
        await rename_oracle._configure_oracle_session(conn, object(), schema)


@pytest.mark.asyncio
async def test_restore_after_rollback_failure_reselects_the_original_owner(monkeypatch):
    initial = _make_rename_harness()
    initial.current_schema = "TENANT_B"
    initial.fail_rollback = RuntimeError("lost connection")
    clean = _make_rename_harness()
    clean.fks, clean.tables, clean.current_schema = initial.fks, initial.tables, "TENANT_B"

    async def check_target(sql):
        if sql.startswith(("UPDATE", "ALTER TABLE")):
            assert (clean if initial.closed else initial).current_schema == "HINDSIGHT"

    initial.before_execute = clean.before_execute = check_target
    driver = SimpleNamespace(connect_async=AsyncMock(side_effect=[initial, clean]))
    monkeypatch.setattr(rename_oracle, "_import_oracledb", lambda: driver)
    monkeypatch.setattr(rename_oracle, "OracleConnection", lambda raw: raw)
    monkeypatch.setattr(rename_oracle, "_disable_parallel_dml", AsyncMock())
    request = OracleRenameRequest("oracle://owner@db.invalid/TEST", "HINDSIGHT", UUID_BANK_A, UUID_BANK_B, True)
    with pytest.raises(rename_oracle.OracleSessionTaintedError, match="rollback"):
        await rename_oracle.run_rename_bank_oracle(request)
    assert initial.closed and clean.closed
    assert initial.tables["MEMORY_UNITS"]["row_movement"] is False
    assert 'ALTER TABLE "MEMORY_UNITS" DISABLE ROW MOVEMENT' in clean.executed


@pytest.mark.asyncio
@pytest.mark.parametrize("identity", [["TENANT_B"], ["OWNER", "TENANT_B"]])
async def test_restore_refuses_unconfirmed_owner_before_ddl(identity):
    clean = AsyncMock()
    clean.fetchrow.side_effect = [{"schema_name": value} for value in identity]
    sessions = AsyncMock()
    sessions.open.return_value = rename_oracle.OracleAdminSession(conn=clean, raw_conn=clean)
    plan = rename_oracle._SchemaRestorePlan(owner=None)
    with pytest.raises(rename_oracle.OracleSchemaRestoreError, match="CRITICAL"):
        await rename_oracle._open_restore_session(sessions, plan, "OWNER")
    sessions.close.assert_awaited_once_with(clean)
    assert all(call.args[0].startswith("ALTER SESSION") for call in clean.execute.await_args_list)
    assert all(call.args[0].startswith("ALTER SESSION") for call in clean.execute_ddl.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("confirm", [True, False])
async def test_native_storage_verifies_the_server_schema_on_each_acquire(monkeypatch, confirm):
    raw = _DrcpReattachedConnection("TENANT_B")
    observed = []

    async def execute(sql, *args):
        if sql == 'ALTER SESSION SET CURRENT_SCHEMA = "OWNER"' and confirm:
            raw.server_schema = "OWNER"
        if sql.startswith("DELETE"):
            observed.append(raw.server_schema)

    cursor = SimpleNamespace(
        execute=execute,
        rowcount=1,
        description=[("SCHEMA_NAME",)],
        fetchone=AsyncMock(return_value=("OWNER" if confirm else "TENANT_B",)),
        close=lambda: None,
    )
    raw.cursor = lambda: cursor
    raw.rollback = AsyncMock()
    backend = oracle_db.OracleBackend()
    backend._default_schema = "OWNER"
    backend._pool = SimpleNamespace(acquire=AsyncMock(return_value=raw), release=AsyncMock())
    monkeypatch.setattr(backend, "initialize", AsyncMock())
    monkeypatch.setattr(backend, "shutdown", AsyncMock())
    monkeypatch.setattr(rename_oracle, "OracleBackend", lambda: backend)
    monkeypatch.setattr(
        rename_oracle, "sql_memories", lambda: SimpleNamespace(admin_bank_file_keys=AsyncMock(return_value=[]))
    )
    monkeypatch.setenv("HINDSIGHT_API_FILE_STORAGE_TYPE", "native")
    monkeypatch.setattr("hindsight_api.engine.storage._load_file_storage_extension", lambda: None)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    spec = rename_oracle.OracleFileMoveSpec("oracle://owner@db.invalid/TEST", "OWNER", "OWNER", "old", "new")
    for _ in range(2):
        raw.server_schema = "TENANT_B"
        await rename_oracle.move_bank_files_oracle(AsyncMock(), AsyncMock(), spec)
    assert observed == (["OWNER", "OWNER"] if confirm else [])
    assert raw.rollback.await_count == (0 if confirm else 2)


@pytest.mark.parametrize("target", ["db.invalid:1521/TEST", "/?dsn=TEST_ATP", "db.invalid:1521/TEST?dsn="])
@pytest.mark.parametrize("rename_case", [(["--dry-run"], (1, 0)), ([], (0, 1))])
def test_cli_oracle_rename_uses_migration_url_for_ddl(monkeypatch, capsys, rename_case, target):
    flags, transactions = rename_case
    harness = _make_rename_harness()
    original_fks = {key: dict(value) for key, value in harness.fks.items()}
    migration = f"oracle+oracledb://owner:migration-sample@{target}"
    opened = []

    async def _run_in_memory(request: OracleRenameRequest) -> dict[str, int]:
        opened.append(request.db_url)
        if request.db_url != migration:
            raise RenameBankError("The runtime user cannot alter tables")
        return await rename_bank_oracle(
            harness, _ctx(harness, request.old_bank_id, request.new_bank_id, dry_run=request.dry_run)
        )

    monkeypatch.setattr(admin_cli, "bank_indexes_are_store_owned", lambda _bid: False)
    monkeypatch.setattr(admin_cli, "run_rename_bank_oracle", _run_in_memory)
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", f"oracle://runtime:runtime-sample@{target}")
    monkeypatch.setenv("HINDSIGHT_API_MIGRATION_DATABASE_URL", migration)
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "HINDSIGHT")
    args = ["rename-bank", "--from", UUID_BANK_A, "--to", UUID_BANK_B]
    result = CliRunner().invoke(admin_cli.app, args + flags)

    assert result.exit_code == 0, result.output
    assert opened == [migration]
    captured = capsys.readouterr()
    output = result.output + captured.out + captured.err
    assert "migration-sample" not in output and "runtime-sample" not in output
    assert (harness.rollbacks, harness.commits) == transactions
    assert any("ENABLE ROW MOVEMENT" in sql for sql in harness.executed)
    assert any("DROP CONSTRAINT" in sql for sql in harness.executed)
    assert any("DEFERRABLE INITIALLY IMMEDIATE" in sql for sql in harness.executed)
    assert harness.fks == original_fks
    assert harness.tables["MEMORY_UNITS"]["row_movement"] is False


@pytest.mark.parametrize(
    "connection_case",
    [
        ("oracle://app@db.invalid/TEST", "", 0),
        ("oracle://app@db.invalid/TEST", "postgresql://owner@db.invalid/test", 1),
        ("oracle://app@db.invalid/TEST", "oracle-typo://owner@db.invalid/TEST", 1),
        ("oracle://app@db.invalid/TEST", "oracle://owner@db.invalid:invalid/TEST", 1),
        ("oracle-typo://app@db.invalid/TEST", "oracle://owner@db.invalid/TEST", 1),
        ("oracle://app@db.invalid:invalid/TEST", "oracle://owner@db.invalid/TEST", 1),
        (" oracle://app@db.invalid/TEST", "oracle://owner@db.invalid/TEST", 1),
        ("ora\tcle://app@db.invalid/TEST", "oracle://owner@db.invalid/TEST", 1),
        ("oracle://app@[invalid/TEST", "oracle://owner@db.invalid/TEST", 1),
        ("oracle://app@db.invalid/TEST", " oracle://owner@db.invalid/TEST", 1),
        ("oracle://", "oracle://owner@db.invalid/TEST", 1),
        ("oracle://app@db.invalid/TEST", "oracle://owner:fake@", 1),
        ("oracle://app@/?dsn=", "oracle://owner@db.invalid/TEST", 1),
        ("oracle://app@db.invalid/TEST", "oracle://owner@/?dsn=%20", 1),
        ("oracle://app@db.invalid/TEST", "oracle://owner@db.invalid:0/TEST", 1),
        ("postgresql://app@db.invalid/test", "postgresql://owner@db.invalid/test", 0),
        ("postgresql://app@db.invalid/test", "oracle://owner@db.invalid/TEST", 0),
    ],
)
def test_cli_rename_preserves_runtime_backend(monkeypatch, capsys, connection_case):
    runtime, migration, status = connection_case
    dispatched = []

    async def _record(db_url, *_args, **_kwargs):
        dispatched.append(db_url)
        return {}

    monkeypatch.setattr(admin_cli, "_run_rename_bank", _record)
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", runtime)
    monkeypatch.setenv("HINDSIGHT_API_MIGRATION_DATABASE_URL", migration)
    result = CliRunner().invoke(admin_cli.app, ["rename-bank", "--from", "old", "--to", "new", "--dry-run"])
    assert result.exit_code == status, result.output
    assert dispatched == ([] if status else [runtime])
    captured = capsys.readouterr()
    output = result.output + captured.out + captured.err
    if status:
        assert "Error:" in output
    assert "db.invalid" not in output


@pytest.mark.parametrize(
    "login_case",
    [
        ("app", "owner", [], False),
        ("app", "owner", ["--schema", "public"], False),
        ("app", "owner", ["--schema", "TENANT_A"], True),
        ("app", "APP", [], True),
        ("app", "%22App%22", [], False),
        ("app", "%22APP%22", [], True),
        ("stra%C3%9Fe", "STRASSE", [], False),
        ("proxy%5B%22Hindsight%22%5D", "proxy%5B%22HINDSIGHT%22%5D", [], False),
        ("proxy%5BTENANT_A%5D", "proxy%5BTENANT_A%5D", [], False),
        ("proxy%5BTENANT_A%5D", "owner", ["--schema", "TENANT_A"], True),
        ("app", "app", [], True),
        ("app", "", [], False),
    ],
)
def test_oracle_rename_requires_a_target_when_switching_users(monkeypatch, capsys, login_case):
    runtime, owner, flags, accepted = login_case
    migration = f"oracle://{owner}@db.invalid/TEST"
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", f"oracle://{runtime}@db.invalid/TEST")
    monkeypatch.setenv("HINDSIGHT_API_MIGRATION_DATABASE_URL", migration)
    monkeypatch.delenv("HINDSIGHT_API_DATABASE_SCHEMA", raising=False)
    dispatch = AsyncMock(return_value={})
    monkeypatch.setattr(admin_cli, "_run_rename_bank", dispatch)
    result = CliRunner().invoke(admin_cli.app, ["rename-bank", "--from", "old", "--to", "new", *flags])
    if accepted:
        assert result.exit_code == 0, result.output
        assert dispatch.await_args.args[:2] == (migration, flags[-1] if flags else "public")
    else:
        captured = capsys.readouterr()
        assert result.exit_code == 1 and "--schema" in (result.output + captured.err + captured.out)
        dispatch.assert_not_awaited()


def test_oracle_rename_connection_error_keeps_credentials_out_of_the_cli_traceback(monkeypatch, capsys):
    async def fail_connect(**kwargs):
        raise RuntimeError("Database is offline")

    secret = "fixture-" + "owner-547"
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", "oracle://app@db.invalid/TEST")
    monkeypatch.setenv("HINDSIGHT_API_MIGRATION_DATABASE_URL", f"oracle://owner:{secret}@db.invalid/TEST")
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_SCHEMA", "OWNER")
    monkeypatch.setattr(admin_cli, "load_dotenv_for_entrypoint", lambda: None)
    monkeypatch.setattr(admin_cli, "configure_stdio", lambda: None)
    monkeypatch.setattr(admin_cli, "bank_indexes_are_store_owned", lambda _bid: False)
    monkeypatch.setattr(rename_oracle, "_import_oracledb", lambda: SimpleNamespace(connect_async=fail_connect))
    monkeypatch.setattr(sys, "argv", ["hindsight-admin", "rename-bank", "--from", "old", "--to", "new"])
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    with pytest.raises(RuntimeError, match="Database is offline") as error:
        admin_cli.main()
    sys.excepthook(error.type, error.value, error.tb)
    output = capsys.readouterr()
    assert "Database is offline" in output.err
    assert secret not in output.err + output.out
