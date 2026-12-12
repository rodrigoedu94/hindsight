"""Tests for Oracle DDL race retries and multi-schema migration dispatch."""

from __future__ import annotations

import pytest


class _NullCursor:
    def execute(self, _sql: str, _binds: dict | None = None) -> None:
        return None


class _FakeOracleDriver:
    """Stands in for python-oracledb: a connection whose cursor accepts session setup."""

    class DatabaseError(Exception):
        pass

    class _Connection:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def cursor(self):
            return _NullCursor()

    def connect(self, **_):
        return self._Connection()


def _patch_reconcile(monkeypatch, outcomes: list[Exception | None]) -> list[str]:
    from hindsight_api.engine.db import oracle, oracle_migrations

    driver = _FakeOracleDriver()
    monkeypatch.setattr(oracle, "_import_oracledb", lambda: driver)
    monkeypatch.setattr(oracle, "_oracle_connect_params", lambda url: {})
    calls: list[str] = []

    def reconcile(_cursor, table_name, _required_dimension):
        calls.append(table_name)
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome

    monkeypatch.setattr(oracle_migrations, "_ensure_oracle_table_embedding_dimension", reconcile)
    return calls


def test_a_worker_that_raced_another_ddl_re_checks_and_converges(monkeypatch):
    from hindsight_api.engine.db import oracle_migrations

    race = _FakeOracleDriver.DatabaseError("ORA-01430: column being added already exists in table")
    calls = _patch_reconcile(monkeypatch, [race, None, None])
    oracle_migrations._ensure_embedding_dimension_oracle("oracle://x", 1536, None, store_owned_memories=False)
    assert calls == ["MEMORY_UNITS", "MEMORY_UNITS", "MENTAL_MODELS"]


def test_reconcile_gives_up_after_repeated_ddl_failures_and_never_retries_a_data_mismatch(monkeypatch):
    from hindsight_api.engine.db import oracle_migrations

    error = _FakeOracleDriver.DatabaseError("ORA-00054: resource busy")
    attempts = oracle_migrations._ORACLE_RECONCILE_ATTEMPTS
    calls = _patch_reconcile(monkeypatch, [error] * attempts)
    with pytest.raises(_FakeOracleDriver.DatabaseError):
        oracle_migrations._ensure_embedding_dimension_oracle("oracle://x", 1536, None, store_owned_memories=False)
    assert calls == ["MEMORY_UNITS"] * attempts

    calls = _patch_reconcile(monkeypatch, [RuntimeError("Cannot change embedding dimension")])
    with pytest.raises(RuntimeError):
        oracle_migrations._ensure_embedding_dimension_oracle("oracle://x", 1536, None, store_owned_memories=False)
    assert calls == ["MEMORY_UNITS"]


def test_admin_migration_of_an_oracle_url_skips_the_postgresql_steps(monkeypatch):
    """`hindsight-admin run-db-migration --embedding-dimension N` on Oracle."""
    from hindsight_api import migrations

    calls: list[str] = []
    monkeypatch.setattr(migrations, "_should_isolate_migrations", lambda: False)
    monkeypatch.setattr(
        migrations,
        "run_migrations",
        lambda url, *, schema=None, migration_database_url=None, **_: calls.append(
            f"migrate {url} schema={schema} as={migration_database_url}"
        ),
    )
    monkeypatch.setattr(
        migrations,
        "ensure_embedding_dimension",
        lambda url, dim, *, schema=None, store_owned_memories=False, **_: calls.append(
            f"dimension {url} {dim} schema={schema}"
        ),
    )
    monkeypatch.setattr(migrations, "_migrate_one_schema_pg", lambda *a, **k: calls.append("postgresql path"))

    migrations.run_migrations_for_schemas(
        "oracle+oracledb://app@/?dsn=x",
        ["public", "TENANT_B"],
        migration_database_url="oracle+oracledb://owner@/?dsn=x",
        embedding_dimension=1536,
    )

    assert calls == [
        "migrate oracle+oracledb://app@/?dsn=x schema=None as=oracle+oracledb://owner@/?dsn=x",
        "dimension oracle+oracledb://owner@/?dsn=x 1536 schema=None",
        "migrate oracle+oracledb://app@/?dsn=x schema=TENANT_B as=oracle+oracledb://owner@/?dsn=x",
        "dimension oracle+oracledb://owner@/?dsn=x 1536 schema=TENANT_B",
    ]


def test_admin_migration_of_an_oracle_url_aggregates_per_schema_errors(monkeypatch):
    """One failing tenant schema on Oracle does not abort the remaining schemas."""
    from hindsight_api import migrations

    calls: list[str] = []
    monkeypatch.setattr(migrations, "_should_isolate_migrations", lambda: False)

    def _run_migrations(_url, *, schema=None, **_):
        calls.append(f"migrate:{schema}")
        if schema == "TENANT_A":
            raise ValueError("bad tenant A")

    monkeypatch.setattr(migrations, "run_migrations", _run_migrations)
    monkeypatch.setattr(
        migrations,
        "ensure_embedding_dimension",
        lambda _url, _dim, *, schema=None, **_: calls.append(f"dimension:{schema}"),
    )

    with pytest.raises(RuntimeError, match=r"Database migrations failed for 1 of 2 schema\(s\): TENANT_A") as exc_info:
        migrations.run_migrations_for_schemas(
            "oracle+oracledb://app@/?dsn=x",
            ["TENANT_A", "TENANT_B"],
            embedding_dimension=1536,
        )

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert calls == ["migrate:TENANT_A", "migrate:TENANT_B", "dimension:TENANT_B"]
