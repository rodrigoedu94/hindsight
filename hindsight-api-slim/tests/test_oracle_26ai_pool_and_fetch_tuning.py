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
from hindsight_api.engine.oracle_indb import OracleInDbClient, _loop_pools
from hindsight_api.utils import mask_network_location


class _DrcpReattachedConnection:
    """Fresh client handle attached to a server session that kept another tenant's schema.

    The client side reports ``current_schema is None`` until it assigns one, and only an
    assignment changes the schema on the server session.
    """

    def __init__(self, server_schema: str) -> None:
        self.server_schema = server_schema
        self.stmtcachesize = 0
        self.call_timeout = 0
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

    def _schema_seen_on_acquire(self, url: str, conn: _DrcpReattachedConnection) -> str:
        pool = types.SimpleNamespace(acquire=AsyncMock(return_value=conn), release=AsyncMock())
        fake_oracledb = types.SimpleNamespace(PURITY_SELF=2, create_pool_async=lambda **_: pool)
        fake_cfg = types.SimpleNamespace(db_acquire_warn_threshold_ms=1000, oracle_statement_cache_size=0)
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
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HINDSIGHT_API_ORACLE_DRCP_CCLASS", None)
            params = _oracle_connect_params("oracle://hindsight:secret@adb.example.com:1522/hindsight_low")
            self.assertNotIn("cclass", params)
            self.assertFalse(_is_drcp_dsn(params["dsn"]))
            fake_oracledb = types.SimpleNamespace(PURITY_SELF=2)
            _apply_drcp_pool_kwargs(params, fake_oracledb)
            self.assertNotIn("purity", params)

    def test_drcp_descriptor_and_easy_connect_inject_cclass_and_purity(self) -> None:
        descriptor = "(DESCRIPTION=(ADDRESS=(PROTOCOL=tcps)(PORT=1522)(HOST=adb.example.com))(CONNECT_DATA=(SERVER=POOLED)(SERVICE_NAME=hindsight_low)))"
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
        fake_conn.call_timeout = 0

        conn = OracleConnection(fake_conn)
        with patch.dict(
            os.environ,
            {
                "HINDSIGHT_API_ORACLE_FETCH_ARRAYSIZE": "320",
                "HINDSIGHT_API_ORACLE_FETCH_PREFETCHROWS": "160",
            },
            clear=False,
        ):
            with patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=types.SimpleNamespace()):
                rows = asyncio.run(conn.fetch("SELECT id, name FROM test_tbl"))

        self.assertEqual(fake_cursor.arraysize, 320)
        self.assertEqual(fake_cursor.prefetchrows, 160)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["name"], "alpha")

    def test_oracle_indb_client_applies_drcp_kwargs_to_pool(self) -> None:
        captured: dict[str, object] = {}

        def fake_create_pool_async(**kwargs: object) -> object:
            captured.update(kwargs)
            return object()

        fake_oracledb = types.SimpleNamespace(
            PURITY_SELF=2,
            create_pool_async=fake_create_pool_async,
        )
        descriptor = "(DESCRIPTION=(CONNECT_DATA=(SERVER=POOLED)(SERVICE_NAME=hindsight_low)))"
        url = f"oracle://hindsight:secret@/?dsn={descriptor}"
        client = OracleInDbClient(database_url=url, max_concurrent=4)

        async def _run() -> None:
            loop = asyncio.get_running_loop()
            _loop_pools.pop(loop, None)
            with patch("hindsight_api.engine.oracle_indb._import_oracledb", return_value=fake_oracledb):
                await client._get_pool()

        asyncio.run(_run())
        self.assertEqual(captured.get("cclass"), "HINDSIGHT")
        self.assertEqual(captured.get("purity"), 2)

    def test_oracle_backend_initialize_passes_drcp_kwargs(self) -> None:
        captured: dict[str, object] = {}

        def fake_create_pool_async(**kwargs: object) -> object:
            captured.update(kwargs)
            return object()

        fake_oracledb = types.SimpleNamespace(
            PURITY_SELF=2,
            create_pool_async=fake_create_pool_async,
        )
        fake_cfg = types.SimpleNamespace(
            db_acquire_warn_threshold_ms=1000,
            oracle_statement_cache_size=0,
        )
        descriptor = "(DESCRIPTION=(CONNECT_DATA=(SERVER=POOLED)(SERVICE_NAME=hindsight_low)))"
        url = f"oracle://hindsight:secret@/?dsn={descriptor}"
        backend = OracleBackend()

        with (
            patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=fake_oracledb),
            patch("hindsight_api.config.get_config", return_value=fake_cfg),
        ):
            asyncio.run(backend.initialize(url, min_size=1, max_size=8))

        self.assertEqual(captured.get("cclass"), "HINDSIGHT")
        self.assertEqual(captured.get("purity"), 2)
        self.assertEqual(captured.get("max"), 8)
        self.assertEqual(captured.get("wait_timeout"), 30000)

    def test_oracle_backend_initialize_sets_wait_timeout_and_timedwait_getmode(self) -> None:
        captured: dict[str, object] = {}

        def fake_create_pool_async(**kwargs: object) -> object:
            captured.update(kwargs)
            return object()

        fake_oracledb = types.SimpleNamespace(
            PURITY_SELF=2,
            POOL_GETMODE_TIMEDWAIT=3,
            create_pool_async=fake_create_pool_async,
        )
        fake_cfg = types.SimpleNamespace(
            db_acquire_warn_threshold_ms=1000,
            oracle_statement_cache_size=0,
        )
        backend = OracleBackend()

        with (
            patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=fake_oracledb),
            patch("hindsight_api.config.get_config", return_value=fake_cfg),
        ):
            asyncio.run(backend.initialize("oracle://u:p@localhost:1521/FREEPDB1", acquire_timeout=12.5))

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

        # Wallet password preserves leading/trailing spaces while path params are trimmed.
        spaced_url = (
            f"{base}&config_dir=%20/opt/atp-wallet%20"
            f"&wallet_location=%20/opt/atp-wallet%20&wallet_password=%20s3cr3t%20"
        )
        self.assertEqual(
            _oracle_connect_params(spaced_url),
            {
                "user": "u",
                "password": "p",
                "dsn": "atp26ai_tp",
                "config_dir": "/opt/atp-wallet",
                "wallet_location": "/opt/atp-wallet",
                "wallet_password": " s3cr3t ",
            },
        )

        with patch.dict(
            os.environ,
            {
                "HINDSIGHT_API_ORACLE_CONFIG_DIR": " /env/wallet ",
                "HINDSIGHT_API_ORACLE_WALLET_LOCATION": " /env/wallet ",
                "HINDSIGHT_API_ORACLE_WALLET_PASSWORD": " envpw ",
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
                    "wallet_password": " envpw ",
                },
            )

    def test_oracle_indb_client_drcp_reassigns_explicit_schema_unconditionally(self) -> None:
        class _ReusedDrcpConn(_DrcpReattachedConnection):
            def __init__(self, client_schema: str | None, server_schema: str) -> None:
                super().__init__(server_schema)
                self._client_schema = client_schema
                self.assign_count = 0

            @_DrcpReattachedConnection.current_schema.setter
            def current_schema(self, value: str) -> None:
                self.assign_count += 1
                self._client_schema = value
                self.server_schema = value

        # Even when the client handle still says TENANT_B, DRCP must flush the statement
        # cache and reassign on acquire() so cached cursors from another tenant cannot leak.
        conn = _ReusedDrcpConn(client_schema="TENANT_B", server_schema="TENANT_A")
        pool = types.SimpleNamespace(acquire=AsyncMock(return_value=conn), release=AsyncMock())
        descriptor = "(DESCRIPTION=(CONNECT_DATA=(SERVER=POOLED)(SERVICE_NAME=hindsight_low)))"
        client = OracleInDbClient(database_url=f"oracle://u:p@/?dsn={descriptor}", schema="TENANT_B")

        async def _run() -> None:
            with (
                patch.object(client, "_get_pool", AsyncMock(return_value=pool)),
                patch("hindsight_api.engine.oracle_indb._flush_statement_cache") as flush_mock,
            ):
                async with client.acquire():
                    pass
                self.assertEqual(flush_mock.call_count, 1)

        asyncio.run(_run())
        self.assertEqual(conn.server_schema, "TENANT_B")
        self.assertEqual(conn.assign_count, 1)

    def test_oracle_backend_drcp_flushes_statement_cache_even_when_client_schema_matches(self) -> None:
        conn = _DrcpReattachedConnection(server_schema="TENANT_A")
        conn._client_schema = "APP_USER"
        pool = types.SimpleNamespace(acquire=AsyncMock(return_value=conn), release=AsyncMock())
        fake_oracledb = types.SimpleNamespace(PURITY_SELF=2, create_pool_async=lambda **_: pool)
        fake_cfg = types.SimpleNamespace(db_acquire_warn_threshold_ms=1000, oracle_statement_cache_size=50)
        backend = OracleBackend()
        backend._default_schema = "APP_USER"
        url = "oracle://hindsight:secret@adb.example.com:1522/hindsight_low:pooled"

        async def _run() -> None:
            await backend.initialize(url, min_size=1, max_size=2)
            with patch("hindsight_api.engine.db.oracle._flush_statement_cache") as flush_mock:
                async with backend.acquire():
                    pass
                self.assertEqual(flush_mock.call_count, 1)

        with (
            patch("hindsight_api.engine.db.oracle._import_oracledb", return_value=fake_oracledb),
            patch("hindsight_api.config.get_config", return_value=fake_cfg),
        ):
            asyncio.run(_run())
        self.assertEqual(conn.server_schema, "APP_USER")

    def test_oracle_indb_client_drcp_resets_default_schema_and_flushes_cache(self) -> None:
        conn = _DrcpReattachedConnection(server_schema="TENANT_A")
        conn._client_schema = "TENANT_A"
        cursor = MagicMock()
        cursor.execute = AsyncMock(return_value=None)
        cursor.fetchone = AsyncMock(return_value=("APP_USER",))
        cursor.close = MagicMock()
        conn.cursor = MagicMock(return_value=cursor)  # type: ignore[method-assign]
        pool = types.SimpleNamespace(acquire=AsyncMock(return_value=conn), release=AsyncMock())
        descriptor = "(DESCRIPTION=(CONNECT_DATA=(SERVER=POOLED)(SERVICE_NAME=hindsight_low)))"
        client = OracleInDbClient(database_url=f"oracle://u:p@/?dsn={descriptor}", schema=None)

        async def _run() -> None:
            with (
                patch.object(client, "_get_pool", AsyncMock(return_value=pool)),
                patch("hindsight_api.engine.oracle_indb._flush_statement_cache") as flush_mock,
            ):
                async with client.acquire():
                    pass
                # Second acquire reuses cached _default_schema without querying DUAL again,
                # and flushes + reassigns current_schema unconditionally under DRCP.
                conn.server_schema = "TENANT_B"
                async with client.acquire():
                    pass
                self.assertEqual(flush_mock.call_count, 2)

        asyncio.run(_run())
        self.assertEqual(conn.server_schema, "APP_USER")
        cursor.execute.assert_awaited_once()

    def test_oracle_indb_client_dedicated_skips_redundant_schema_assignment(self) -> None:
        conn = _DrcpReattachedConnection(server_schema="UNTOUCHED")
        conn._client_schema = "TENANT_B"
        pool = types.SimpleNamespace(acquire=AsyncMock(return_value=conn), release=AsyncMock())
        client = OracleInDbClient(database_url="oracle://u:p@localhost:1521/FREEPDB1", schema="TENANT_B")

        async def _run() -> None:
            with patch.object(client, "_get_pool", AsyncMock(return_value=pool)):
                async with client.acquire():
                    pass

        asyncio.run(_run())
        self.assertEqual(conn.server_schema, "UNTOUCHED")

    def test_oracle_indb_client_dedicated_default_schema_resets_shared_pool_tenant_schema(self) -> None:
        conn = _DrcpReattachedConnection(server_schema="TENANT_A")
        conn._client_schema = "TENANT_A"
        cursor = MagicMock()
        cursor.execute = AsyncMock(return_value=None)
        cursor.fetchone = AsyncMock(return_value=("APP_USER",))
        cursor.close = MagicMock()
        conn.cursor = MagicMock(return_value=cursor)  # type: ignore[method-assign]
        pool = types.SimpleNamespace(acquire=AsyncMock(return_value=conn), release=AsyncMock())
        client = OracleInDbClient(database_url="oracle://u:p@localhost:1521/FREEPDB1", schema=None)

        async def _run() -> None:
            with (
                patch.object(client, "_get_pool", AsyncMock(return_value=pool)),
                patch("hindsight_api.engine.oracle_indb._flush_statement_cache") as flush_mock,
            ):
                async with client.acquire():
                    pass
                self.assertEqual(flush_mock.call_count, 1)
                self.assertEqual(conn.server_schema, "APP_USER")

                # Subsequent acquire on the clean default schema does not flush again.
                async with client.acquire():
                    pass
                self.assertEqual(flush_mock.call_count, 1)

        asyncio.run(_run())
        cursor.execute.assert_awaited_once()

    def test_oracle_indb_client_fetch_json_table_batch_sets_arraysize_and_prefetchrows(self) -> None:
        fake_cursor = MagicMock()
        fake_cursor.execute = AsyncMock(return_value=None)
        fake_cursor.fetchall = AsyncMock(return_value=[(1, 0.9), (2, 0.8), (3, 0.7)])
        fake_cursor.close = MagicMock()
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor
        fake_conn.call_timeout = 0
        pool = types.SimpleNamespace(acquire=AsyncMock(return_value=fake_conn), release=AsyncMock())
        client = OracleInDbClient(database_url="oracle://u:p@localhost:1521/FREEPDB1", schema="TENANT_B")

        async def _run() -> list[object]:
            with (
                patch.object(client, "_get_pool", AsyncMock(return_value=pool)),
                patch(
                    "hindsight_api.engine.oracle_indb._import_oracledb",
                    return_value=types.SimpleNamespace(DB_TYPE_JSON="DB_TYPE_JSON"),
                ),
            ):
                return await client.fetch_json_table_batch("SELECT 1 FROM DUAL", ["a", "b", "c"])

        result = asyncio.run(_run())
        self.assertEqual(result, [0.9, 0.8, 0.7])
        self.assertEqual(fake_cursor.arraysize, 3)
        self.assertEqual(fake_cursor.prefetchrows, 4)

    def test_oracle_indb_client_stmtcachesize_uses_config_with_fallback_50(self) -> None:
        captured: dict[str, object] = {}

        def fake_create_pool_async(**kwargs: object) -> object:
            captured.update(kwargs)
            return object()

        fake_oracledb = types.SimpleNamespace(PURITY_SELF=2, create_pool_async=fake_create_pool_async)

        async def _create_with_cfg(stmt_cache_value: object) -> object:
            loop = asyncio.get_running_loop()
            _loop_pools.pop(loop, None)
            captured.clear()
            client = OracleInDbClient(database_url="oracle://u:p@localhost:1521/FREEPDB1", max_concurrent=4)
            fake_cfg = types.SimpleNamespace(oracle_statement_cache_size=stmt_cache_value)
            with (
                patch("hindsight_api.engine.oracle_indb._import_oracledb", return_value=fake_oracledb),
                patch("hindsight_api.config.get_config", return_value=fake_cfg),
            ):
                await client._get_pool()
            return captured.get("stmtcachesize")

        self.assertEqual(asyncio.run(_create_with_cfg(120)), 120)
        self.assertEqual(asyncio.run(_create_with_cfg(0)), 50)
        self.assertEqual(asyncio.run(_create_with_cfg(None)), 50)


if __name__ == "__main__":
    unittest.main()
