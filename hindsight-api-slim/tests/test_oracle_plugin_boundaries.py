"""Unit and end-to-end boundary tests for the Oracle 26ai plugin decoupling (PR-1 / LIN-424)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


class TestOracleConfigPlugin(unittest.TestCase):
    def test_config_imports_first_in_a_fresh_interpreter(self) -> None:
        result = subprocess.run([sys.executable, "-c", "import hindsight_api.config"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_oracle_config_constants_and_reranker_from_env(self) -> None:
        from hindsight_api import _oracle_config as oracle_config

        self.assertEqual(oracle_config.ENV_ORACLE_VECTOR_SEARCH, "HINDSIGHT_API_ORACLE_VECTOR_SEARCH")
        self.assertEqual(oracle_config.DEFAULT_ORACLE_VECTOR_SEARCH, "exact")
        self.assertEqual(oracle_config.VALID_ORACLE_VECTOR_SEARCH, ("exact", "approx"))
        self.assertEqual(oracle_config.DEFAULT_ORACLE_PGQ_MAX_HOPS, 2)

        with patch.dict(
            os.environ,
            {
                "HINDSIGHT_API_RERANKER_ORACLE_MODEL": "HS_RERANK_CUSTOM",
                "HINDSIGHT_API_RERANKER_ORACLE_BATCH_SIZE": "64",
                "HINDSIGHT_API_RERANKER_ORACLE_MAX_CONCURRENT": "8",
                "HINDSIGHT_API_RERANKER_ORACLE_MAX_CHARS": "2048",
                "HINDSIGHT_API_RERANKER_ORACLE_TIMEOUT": "45.5",
                "HINDSIGHT_API_RERANKER_ORACLE_DATABASE_URL": "oracle://u:p@host:1522/svc",
            },
            clear=False,
        ):
            cfg = oracle_config.OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")

        self.assertEqual(cfg.model, "HS_RERANK_CUSTOM")
        self.assertEqual(cfg.batch_size, 64)
        self.assertEqual(cfg.max_concurrent, 8)
        self.assertEqual(cfg.max_chars, 2048)
        self.assertAlmostEqual(cfg.timeout, 45.5)
        self.assertEqual(cfg.database_url, "oracle://u:p@host:1522/svc")


class TestOracleMigrationsPlugin(unittest.TestCase):
    def test_pending_indexes_payload_roundtrip_and_legacy_list(self) -> None:
        from hindsight_api.engine.db.oracle_migrations import _OraclePendingIndexesPayload

        payload = _OraclePendingIndexesPayload(ddl=["CREATE VECTOR INDEX idx ON t(e)"], comment="orig")
        decoded = _OraclePendingIndexesPayload.from_json(payload.to_json())
        self.assertEqual(decoded.ddl, ["CREATE VECTOR INDEX idx ON t(e)"])
        self.assertEqual(decoded.comment, "orig")

        legacy = _OraclePendingIndexesPayload.from_json('["CREATE VECTOR INDEX idx ON t(e)"]')
        self.assertEqual(legacy.ddl, ["CREATE VECTOR INDEX idx ON t(e)"])
        self.assertEqual(legacy.comment, "")

    def test_run_oracle_migrations_for_schemas_maps_public_and_aggregates_errors(self) -> None:
        from hindsight_api.engine.db.oracle_migrations import run_oracle_migrations_for_schemas

        ran: list[tuple[str, str | None]] = []
        dims: list[tuple[str, int, str | None]] = []

        def fake_run(db_url: str, *, schema: str | None = None, migration_database_url: str | None = None) -> None:
            if schema == "tenant_bad":
                raise ValueError("simulated schema error")
            ran.append((db_url, schema))

        def fake_dim(
            db_url: str, required_dimension: int, *, schema: str | None = None, store_owned_memories: bool = False
        ) -> None:
            dims.append((db_url, required_dimension, schema))

        run_oracle_migrations_for_schemas(
            "oracle://user:pw@host/svc",
            ["public", "tenant_a"],
            run_migrations_fn=fake_run,
            ensure_embedding_dimension_fn=fake_dim,
            embedding_dimension=384,
            migration_database_url="oracle://admin:pw@host/svc",
        )
        self.assertEqual(ran, [("oracle://user:pw@host/svc", None), ("oracle://user:pw@host/svc", "tenant_a")])
        self.assertEqual(
            dims,
            [("oracle://admin:pw@host/svc", 384, None), ("oracle://admin:pw@host/svc", 384, "tenant_a")],
        )

        with self.assertRaises(RuntimeError) as ctx:
            run_oracle_migrations_for_schemas(
                "oracle://user:pw@host/svc",
                ["tenant_bad", "tenant_ok"],
                run_migrations_fn=fake_run,
                ensure_embedding_dimension_fn=fake_dim,
            )
        self.assertIn("tenant_bad", str(ctx.exception))
        self.assertIn(("oracle://user:pw@host/svc", "tenant_ok"), ran)


class TestKnowledgeStoreSpiPlugin(unittest.TestCase):
    def test_load_knowledge_store_supports_oracle_via_spi_and_fallback(self) -> None:
        from hindsight_api.knowledge.store import PostgresKnowledgeStore, load_knowledge_store
        from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore

        async def fake_provider():
            return MagicMock()

        with patch.dict(os.environ, {"HINDSIGHT_API_KB_STORE_VECTOR_MODE": "approx"}, clear=False):
            spi_store = load_knowledge_store(
                fake_provider,
                "hindsight_api.knowledge.store_oracle:OracleKnowledgeStore",
                backend_type="oracle",
            )
        self.assertIsInstance(spi_store, OracleKnowledgeStore)
        self.assertIs(spi_store._backend_provider, fake_provider)
        self.assertEqual(spi_store._config.get("vector_mode"), "approx")

        fallback_oracle = load_knowledge_store(fake_provider, None, backend_type="oracle")
        self.assertIsInstance(fallback_oracle, OracleKnowledgeStore)

        fallback_pg = load_knowledge_store(fake_provider, None, backend_type="postgresql")
        self.assertIsInstance(fallback_pg, PostgresKnowledgeStore)


class TestDecisionModeOracleReadiness(unittest.TestCase):
    def test_last_memory_seen_at_oracle_migration_is_idempotent(self) -> None:
        mig_file = (
            Path(__file__).resolve().parent.parent
            / "hindsight_api"
            / "alembic"
            / "versions"
            / "e7c3a91f4b62_add_mental_model_last_memory_seen_at.py"
        )
        spec = importlib.util.spec_from_file_location("_last_memory_seen_at_migration", mig_file)
        migration = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(migration)

        with patch.object(migration.op, "get_bind") as get_bind:
            run_sql = get_bind.return_value.exec_driver_sql
            migration._oracle_upgrade()
            first_run = list(run_sql.call_args_list)
            run_sql.reset_mock()
            migration._oracle_upgrade()
            second_run = list(run_sql.call_args_list)

        self.assertEqual(first_run, second_run)
        add_column, backfill = (c.args[0] for c in second_run)
        self.assertIn("IF n = 0 THEN", add_column)
        self.assertIn("WHERE last_memory_seen_at IS NULL", backfill)
