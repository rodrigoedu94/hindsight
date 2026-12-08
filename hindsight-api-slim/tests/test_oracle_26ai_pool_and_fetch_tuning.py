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


class Oracle26aiPoolAndFetchTuningTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
