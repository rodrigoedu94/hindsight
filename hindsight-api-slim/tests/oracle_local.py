"""Connection guards for integration tests on the local Oracle Free container."""

import os

import pytest


def require_local_oracle(dsn: str) -> None:
    if dsn not in ("localhost:1521/FREEPDB1", "127.0.0.1:1521/FREEPDB1"):
        pytest.fail("Expected an isolated local Oracle Free service")


def schema_credentials(dsn: str, user: str, password: str) -> tuple[str, str]:
    admin_url = os.getenv("ORACLE_TEST_SCHEMA_ADMIN_DSN")
    if not admin_url:
        return user, password

    from hindsight_api.engine.db.oracle import _oracle_connect_params

    require_local_oracle(dsn)
    admin = _oracle_connect_params(admin_url)
    if admin["dsn"] != dsn:
        pytest.fail("The schema admin DSN must point at the same local Oracle Free service")
    return admin["user"], admin["password"]
