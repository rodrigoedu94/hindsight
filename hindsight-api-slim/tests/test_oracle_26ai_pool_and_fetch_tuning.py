"""Unit tests for Oracle DRCP schema reset, wait_timeout, mTLS wallet masking, and fetch tuning."""

from __future__ import annotations

import asyncio
import os
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from hindsight_api.engine.db.oracle import (
    OracleBackend,
    OracleConnection,
    _apply_drcp_pool_kwargs,
    _is_drcp_dsn,
    _oracle_connect_params,
    _oracle_fetch_tuning,
)
from hindsight_api.utils import mask_network_location


class _DrcpReattachedConnection:
    """Fresh client handle attached to a server session that kept another tenant's schema."""

    def __init__(self, server_schema: str) -> None:
        self.server_schema = server_schema
        self.stmtcachesize = 0
        self._client_schema: str | None = None

    @property
    def current_schema(self) -> str | None:
        return self._client_schema

    @current_schema.setter
    def current_schema(self, value: str) -> None:
        self._client_schema = value
        self.server_schema = value

    async def commit(self) -> None:
        return None


class Oracle26aiPoolAndFetchTuningTests(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("HINDSIGHT_API_ORACLE_DRCP_CCLASS", None)
        for key in (
            "HINDSIGHT_API_ORACLE_CONFIG_DIR",
            "HINDSIGHT_API_ORACLE_WALLET_LOCATION",
            "HINDSIGHT_API_ORACLE_WALLET_PASSWORD",
        ):
            os.environ.pop(key, None)

    def _schema_seen_on_acquire(self, url: str, conn: _DrcpReattachedConnection) -> str:
        pool = types.SimpleNamespace(acquire=AsyncMock(return_value=conn), release=AsyncMock())
        fake_oracledb = types.SimpleNamespace(PURITY_SELF=2, create_pool_async=lambda **_: pool)
        fake_cfg = types.SimpleNamespace(db_acquire_warn_threshold_ms=1000)
        backend = OracleBackend()
        backend._default_schema = "APP_USER"

        async def _run() -> str:
            await backend.initialize(url, min_size=1, max_size=2)
            async with backend.acquire():
                return conn.server_schema

        with (
            patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=fake_oracledb),
            patch("hindsight_api.config.get_config", return_value=fake_cfg),
        ):
            return asyncio.run(_run())

    def test_drcp_acquire_resets_schema_left_by_another_tenant(self) -> None:
        conn = _DrcpReattachedConnection(server_schema="TENANT_A")
        url = "oracle://hindsight:secret@adb.example.com:1522/hindsight_low:pooled"
        self.assertEqual(self._schema_seen_on_acquire(url, conn), "APP_USER")

    def test_drcp_acquire_resets_schema_when_cclass_is_disabled(self) -> None:
        os.environ["HINDSIGHT_API_ORACLE_DRCP_CCLASS"] = ""
        conn = _DrcpReattachedConnection(server_schema="TENANT_A")
        url = "oracle://hindsight:secret@adb.example.com:1522/hindsight_low:pooled"
        self.assertEqual(self._schema_seen_on_acquire(url, conn), "APP_USER")

    def test_dedicated_acquire_does_not_reassign_matching_schema(self) -> None:
        conn = _DrcpReattachedConnection(server_schema="UNTOUCHED")
        url = "oracle://hindsight:secret@adb.example.com:1522/hindsight_low"
        self.assertEqual(self._schema_seen_on_acquire(url, conn), "UNTOUCHED")

    def test_bare_pooled_dsn_gets_cclass(self) -> None:
        for dsn in (
            "adb.example.com:1522/hindsight_low:pooled",
            "(DESCRIPTION=(CONNECT_DATA=(SERVER=POOLED)(SERVICE_NAME=hindsight_low)))",
        ):
            self.assertEqual(_oracle_connect_params(dsn), {"dsn": dsn, "cclass": "HINDSIGHT"})
        dedicated = "adb.example.com:1522/hindsight_low"
        self.assertEqual(_oracle_connect_params(dedicated), {"dsn": dedicated})

    def test_dedicated_dsn_ignores_explicit_cclass(self) -> None:
        params = _oracle_connect_params("oracle://u:p@adb.example.com:1522/hindsight_low?cclass=CUSTOM_POOL")
        self.assertNotIn("cclass", params)

    def test_invalid_fetch_tuning_env_warns_and_uses_default(self) -> None:
        os.environ["HINDSIGHT_API_ORACLE_FETCH_ARRAYSIZE"] = "5oo"
        os.environ.pop("HINDSIGHT_API_ORACLE_FETCH_PREFETCHROWS", None)
        with self.assertLogs("hindsight_api.engine.db.oracle", level="WARNING") as logs:
            self.assertEqual(_oracle_fetch_tuning(), (500, 500))
        self.assertIn("HINDSIGHT_API_ORACLE_FETCH_ARRAYSIZE", logs.output[0])
        self.assertIn("'5oo'", logs.output[0])

    def test_non_drcp_dsn_does_not_inject_cclass_or_purity(self) -> None:
        os.environ.pop("HINDSIGHT_API_ORACLE_DRCP_CCLASS", None)
        params = _oracle_connect_params("oracle://hindsight:secret@adb.example.com:1522/hindsight_low")
        self.assertNotIn("cclass", params)
        self.assertFalse(_is_drcp_dsn(params["dsn"]))
        fake_oracledb = types.SimpleNamespace(PURITY_SELF=2)
        _apply_drcp_pool_kwargs(params, fake_oracledb)
        self.assertNotIn("purity", params)

    def test_drcp_descriptor_and_easy_connect_inject_cclass_and_purity(self) -> None:
        descriptor = (
            "(DESCRIPTION=(ADDRESS=(PROTOCOL=tcps)(PORT=1522)(HOST=adb.example.com))"
            "(CONNECT_DATA=(SERVER=POOLED)(SERVICE_NAME=hindsight_low)))"
        )
        url = f"oracle://hindsight:secret@/?dsn={descriptor}"
        with patch.dict(os.environ, {"HINDSIGHT_API_ORACLE_DRCP_CCLASS": "HINDSIGHT_APP"}, clear=False):
            params = _oracle_connect_params(url)
            self.assertEqual(params["cclass"], "HINDSIGHT_APP")
            fake_oracledb = types.SimpleNamespace(PURITY_SELF=2)
            _apply_drcp_pool_kwargs(params, fake_oracledb)
            self.assertEqual(params["purity"], 2)

        easy_pooled = _oracle_connect_params("oracle://hindsight:secret@adb.example.com:1522/hindsight_low:pooled")
        self.assertEqual(easy_pooled["cclass"], "HINDSIGHT")

        explicit_cclass = _oracle_connect_params(f"{url}&cclass=CUSTOM_POOL")
        self.assertEqual(explicit_cclass["cclass"], "CUSTOM_POOL")

    def test_fetch_tuning_defaults_and_env_bounds(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HINDSIGHT_API_ORACLE_FETCH_ARRAYSIZE", None)
            os.environ.pop("HINDSIGHT_API_ORACLE_FETCH_PREFETCHROWS", None)
            self.assertEqual(_oracle_fetch_tuning(), (500, 500))

        with patch.dict(
            os.environ,
            {
                "HINDSIGHT_API_ORACLE_FETCH_ARRAYSIZE": "1000",
                "HINDSIGHT_API_ORACLE_FETCH_PREFETCHROWS": "250",
            },
            clear=False,
        ):
            self.assertEqual(_oracle_fetch_tuning(), (1000, 250))

        with patch.dict(
            os.environ,
            {
                "HINDSIGHT_API_ORACLE_FETCH_ARRAYSIZE": "0",
                "HINDSIGHT_API_ORACLE_FETCH_PREFETCHROWS": "-5",
            },
            clear=False,
        ):
            self.assertEqual(_oracle_fetch_tuning(), (1, 0))

    def test_oracle_connection_fetch_sets_arraysize_and_prefetchrows(self) -> None:
        fake_cursor = MagicMock()
        fake_cursor.execute = AsyncMock(return_value=None)
        fake_cursor.fetchall = AsyncMock(return_value=[(1, "alpha")])
        fake_cursor.description = [("ID",), ("NAME",)]
        fake_cursor.close = MagicMock()
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor

        conn = OracleConnection(fake_conn)
        with (
            patch.dict(
                os.environ,
                {
                    "HINDSIGHT_API_ORACLE_FETCH_ARRAYSIZE": "320",
                    "HINDSIGHT_API_ORACLE_FETCH_PREFETCHROWS": "160",
                },
                clear=False,
            ),
            patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=types.SimpleNamespace()),
        ):
            rows = asyncio.run(conn.fetch("SELECT id, name FROM test_tbl"))

        self.assertEqual(fake_cursor.arraysize, 320)
        self.assertEqual(fake_cursor.prefetchrows, 160)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["name"], "alpha")

    def test_oracle_backend_initialize_passes_drcp_and_wait_timeout_kwargs(self) -> None:
        captured: dict[str, object] = {}

        def fake_create_pool_async(**kwargs: object) -> object:
            captured.update(kwargs)
            return object()

        fake_oracledb = types.SimpleNamespace(
            PURITY_SELF=2,
            POOL_GETMODE_TIMEDWAIT=3,
            create_pool_async=fake_create_pool_async,
        )
        fake_cfg = types.SimpleNamespace(db_acquire_warn_threshold_ms=1000)
        descriptor = "(DESCRIPTION=(CONNECT_DATA=(SERVER=POOLED)(SERVICE_NAME=hindsight_low)))"
        url = f"oracle://hindsight:secret@/?dsn={descriptor}"
        backend = OracleBackend()

        with (
            patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=fake_oracledb),
            patch("hindsight_api.config.get_config", return_value=fake_cfg),
        ):
            asyncio.run(backend.initialize(url, min_size=1, max_size=8, acquire_timeout=12.5))

        self.assertEqual(captured.get("cclass"), "HINDSIGHT")
        self.assertEqual(captured.get("purity"), 2)
        self.assertEqual(captured.get("max"), 8)
        self.assertEqual(captured.get("wait_timeout"), 12500)
        self.assertEqual(captured.get("getmode"), 3)

        captured.clear()
        with (
            patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=fake_oracledb),
            patch("hindsight_api.config.get_config", return_value=fake_cfg),
        ):
            asyncio.run(backend.initialize("oracle://u:p@localhost:1521/FREEPDB1", acquire_timeout=0))

        self.assertNotIn("wait_timeout", captured)
        self.assertNotIn("getmode", captured)

    def test_wallet_params_from_url_and_env_are_optional_and_masked(self) -> None:
        base = "oracle://u:p@/?dsn=atp26ai_tp"
        self.assertEqual(_oracle_connect_params(base), {"user": "u", "password": "p", "dsn": "atp26ai_tp"})

        url_with_wallet = f"{base}&config_dir=/opt/atp-wallet&wallet_location=/opt/atp-wallet&wallet_password=s3cr3t"
        self.assertEqual(
            _oracle_connect_params(url_with_wallet),
            {
                "user": "u",
                "password": "p",
                "dsn": "atp26ai_tp",
                "config_dir": "/opt/atp-wallet",
                "wallet_location": "/opt/atp-wallet",
                "wallet_password": "s3cr3t",
            },
        )
        masked = mask_network_location(url_with_wallet)
        self.assertNotIn("s3cr3t", masked)
        self.assertIn("wallet_password=***", masked)

        for encoded_key in ("wallet%5Fpassword", "%77allet_password"):
            masked_encoded = mask_network_location(f"{base}&{encoded_key}=s3cr3t")
            self.assertNotIn("s3cr3t", masked_encoded)
            self.assertIn("wallet_password=***", masked_encoded)

        with patch.dict(
            os.environ,
            {
                "HINDSIGHT_API_ORACLE_CONFIG_DIR": " /env/wallet ",
                "HINDSIGHT_API_ORACLE_WALLET_LOCATION": " /env/wallet ",
                "HINDSIGHT_API_ORACLE_WALLET_PASSWORD": " env pw ",
            },
            clear=False,
        ):
            self.assertEqual(
                _oracle_connect_params(base),
                {
                    "user": "u",
                    "password": "p",
                    "dsn": "atp26ai_tp",
                    "config_dir": "/env/wallet",
                    "wallet_location": "/env/wallet",
                    "wallet_password": " env pw ",
                },
            )

    def test_drcp_flushes_statement_cache_on_every_schema_assignment(self) -> None:
        class _NativeConn:
            def __init__(self) -> None:
                self.current_schema = "TENANT_A"
                self.stmtcachesize = 50
                self.stmtcache_history: list[int] = []

            def __setattr__(self, name: str, value: Any) -> None:
                super().__setattr__(name, value)
                if name == "stmtcachesize" and hasattr(self, "stmtcache_history"):
                    self.stmtcache_history.append(value)

        class _AlterSessionConn:
            def __init__(self) -> None:
                self._hindsight_current_schema = "TENANT_A"
                self.stmtcachesize = 50
                self.stmtcache_history: list[int] = []
                self.executed: list[str] = []

            def __setattr__(self, name: str, value: Any) -> None:
                super().__setattr__(name, value)
                if name == "stmtcachesize" and hasattr(self, "stmtcache_history"):
                    self.stmtcache_history.append(value)

            def cursor(self) -> Any:
                parent = self

                class _Cur:
                    async def execute(self, sql: str) -> None:
                        parent.executed.append(sql)

                    def close(self) -> None:
                        pass

                return _Cur()

        backend = OracleBackend()
        backend._default_schema = "DEFAULT_SCHEMA"
        backend._drcp_enabled = True

        native_conn = _NativeConn()
        alter_conn = _AlterSessionConn()
        with patch("hindsight_api.engine.db.oracle.get_current_schema", return_value="TENANT_A"):
            asyncio.run(backend._set_session_schema(native_conn))
            asyncio.run(backend._set_session_schema(alter_conn))

        self.assertEqual(native_conn.stmtcache_history, [0, 50])
        self.assertEqual(alter_conn.stmtcache_history, [0, 50])
        self.assertEqual(alter_conn.executed, ['ALTER SESSION SET CURRENT_SCHEMA = "TENANT_A"'])


if __name__ == "__main__":
    unittest.main()
