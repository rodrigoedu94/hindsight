"""Unit tests for isolated Oracle 26ai SQL/PGQ expansion, retriever, and migration."""

from __future__ import annotations

import asyncio
import importlib.util
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory

from hindsight_api.engine.db.ops import MEMORY_UNIT_COLUMNS, UpdatedWindow
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleConnection, OracleLiteralStr
from hindsight_api.engine.memories.ora import link_expansion as ora_le
from hindsight_api.engine.memories.ora.link_expansion import OracleLinkExpansionRetriever
from hindsight_api.engine.memories.ora.pgq import (
    EntityNeighborhoodQuery,
    ObservationExpansionSpec,
    SemanticCausalOptions,
    build_pgq_entity_expansion_cte,
    build_pgq_semantic_causal_cte,
    expand_observations_pgq,
    query_entity_neighborhood_pgq,
)
from hindsight_api.engine.memories.pg import link_expansion as pg_le
from hindsight_api.engine.memories.pg.link_expansion import LinkExpansionRetriever


def _arm_projections(sql: str) -> dict[str, list[str]]:
    arms: dict[str, list[str]] = {}
    for m in re.finditer(r"(\w+_expanded)\s+AS\s*\(\s*(?:/\*.*?\*/\s*)?SELECT\s+(.*?)\s+FROM\b", sql, re.S | re.I):
        cols = [c.strip().split()[-1].split(".")[-1] for c in m.group(2).split(",")]
        arms[m.group(1)] = [c for c in cols if c not in ("score", "source")]
    return arms


@pytest.mark.parametrize("max_hops", [1, 2])
def test_pgq_semantic_causal_cte_excludes_seeds_and_pushes_topk(max_hops):
    window = UpdatedWindow(after=datetime(2026, 1, 1, tzinfo=timezone.utc), before=None, first_param_index=4)
    opts = SemanticCausalOptions(max_causal_hops=max_hops)
    cte = (
        build_pgq_entity_expansion_cte("hindsight_memory_graph", "mu_t", 7, window)
        + ",\n"
        + build_pgq_semantic_causal_cte("hindsight_memory_graph", "mu_t", window, opts)
    )
    arms = _arm_projections(cte)
    for name in ("entity_expanded", "semantic_expanded", "causal_expanded"):
        assert arms[name] == list(MEMORY_UNIT_COLUMNS), f"Unexpected projection on {name}: {arms.get(name)}"
    assert "MATCH (src IS memory_unit) -[m1 IS mentions]-> (e IS entity)" in cte
    assert "WHERE eur.rn <= 7" in cte
    for hint in ("/*+ LEADING(et) USE_NL(mu) */", "/*+ LEADING(st) USE_NL(mu) */", "/*+ LEADING(ct) USE_NL(mu) */"):
        assert hint in cte
    assert cte.count("dst.id != ALL($1::uuid[])") == (5 if max_hops == 2 else 4)
    assert "-[l IS memory_link]- (" not in cte
    assert ("l1.weight * l2.weight * 0.7" in cte) == (max_hops == 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_hops", [1, 2])
async def test_expand_observations_pgq_uses_unit_entities_and_guards_empty(max_hops):
    conn = MagicMock()
    conn.fetch = AsyncMock(
        return_value=[
            {"source": "entity", "id": "obs-1"},
            {"source": "semantic", "id": "obs-2"},
            {"source": "causal", "id": "obs-3"},
        ]
    )
    window = UpdatedWindow(
        after=datetime(2026, 1, 1, tzinfo=timezone.utc),
        before=datetime(2026, 2, 1, tzinfo=timezone.utc),
        first_param_index=3,
    )
    empty = await expand_observations_pgq(
        conn, "hindsight_memory_graph", "mu_t", ObservationExpansionSpec([], 15, 5, window)
    )
    assert empty.entity == [] and empty.semantic == [] and empty.causal == []
    conn.fetch.assert_not_awaited()

    rows = await expand_observations_pgq(
        conn,
        "hindsight_memory_graph",
        "mu_t",
        ObservationExpansionSpec(["seed-obs-1"], 15, 5, window, max_causal_hops=max_hops, ue_table="ue_t"),
    )
    assert len(rows.entity) == 1 and len(rows.semantic) == 1 and len(rows.causal) == 1
    sql, seeds, budget, *bounds = conn.fetch.await_args.args
    assert (seeds, budget, bounds) == (["seed-obs-1"], 15, window.params)
    graph_arms = 4 if max_hops == 2 else 3
    assert sql.count("dst.updated_at > CAST($3 AS TIMESTAMP WITH TIME ZONE)") == graph_arms
    assert sql.count("dst.updated_at < CAST($4 AS TIMESTAMP WITH TIME ZONE)") == graph_arms
    assert "mu.updated_at > $3 AND mu.updated_at < $4" in sql
    assert "-[d IS derived_from]->" in sql and "JOIN ue_t ue ON ue.entity_id = se.entity_id" in sql
    assert "/*+ LEADING(ot) USE_NL(mu) */" in sql
    assert "JOIN observation_sources os ON os.source_id = cs.source_id" in sql
    assert "-[l IS memory_link]- (" not in sql
    arms = _arm_projections(sql)
    for name in ("observation_entity_expanded", "semantic_expanded", "causal_expanded"):
        assert arms[name] == list(MEMORY_UNIT_COLUMNS)


@pytest.mark.asyncio
async def test_query_entity_neighborhood_pgq_zero_hops_preserves_uuid_bank_literal():
    conn = MagicMock()
    conn.fetch = AsyncMock(return_value=[])
    uuid_bank = "11111111-2222-3333-4444-555555555555"
    await query_entity_neighborhood_pgq(
        conn,
        EntityNeighborhoodQuery(
            mu_table="mu_t", graph_name="g", bank_id=uuid_bank, entity_ids=[uuid.uuid4()], max_hops=0
        ),
    )
    sql = conn.fetch.await_args.args[0]
    assert "0 AS hop_distance" in sql
    assert "cooccurs_with" not in sql and "1 AS hop_distance" not in sql
    assert isinstance(conn.fetch.await_args.args[2], OracleLiteralStr)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_hops", [1, 2])
async def test_query_entity_neighborhood_pgq_pushes_temporal_and_limit_before_hydration(max_hops):
    conn = MagicMock()
    conn.fetch = AsyncMock(return_value=[])
    query = EntityNeighborhoodQuery(
        mu_table='"ADMIN".memory_units',
        graph_name='"ADMIN".hindsight_memory_graph',
        bank_id="ecossistema-ia",
        entity_ids=[uuid.uuid4()],
        max_hops=max_hops,
        occurred_after=datetime(2026, 1, 1, tzinfo=timezone.utc),
        occurred_before=datetime(2026, 11, 1, tzinfo=timezone.utc),
        limit=25,
    )
    await query_entity_neighborhood_pgq(conn, query)
    sql = conn.fetch.await_args.args[0]
    assert "/*+ LEADING(n) USE_NL(mu) */" in sql
    assert "0 AS hop_distance" in sql and "1 AS hop_distance" in sql
    assert ("2 AS hop_distance" in sql) == (max_hops == 2)
    assert "COALESCE(g.occurred_end, g.occurred_start, g.mentioned_at, g.event_date) >= $3" in sql
    assert "COALESCE(g.occurred_start, g.mentioned_at, g.event_date) <= $4" in sql
    assert "LIMIT $5" in sql


@pytest.mark.parametrize("cap", [0, -3])
def test_pgq_entity_caps_of_zero_or_less_keep_no_units(cap):
    window = UpdatedWindow(after=None, before=None, first_param_index=4)
    assert f"WHERE eur.rn <= {cap}" in build_pgq_entity_expansion_cte("g", "mu_t", cap, window)


@pytest.mark.asyncio
async def test_oracle_ops_has_property_graph_case_sensitive_owner_and_error_handling(monkeypatch):
    from hindsight_api.config import clear_config_cache
    from hindsight_api.engine.db import ops_oracle as ops_oracle_mod

    conn = MagicMock()
    conn.fetchval = AsyncMock(return_value=1)
    with monkeypatch.context() as m:
        m.setattr(
            ops_oracle_mod, "get_config", lambda: MagicMock(oracle_use_property_graph=True, link_expansion_timeout=3.25)
        )
        ops = OracleOps()
        assert await ops.has_property_graph(conn) is True
        sql = conn.fetchval.await_args.args[0]
        assert "owner = COALESCE(SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA'), USER)" in sql
        assert "UPPER(COALESCE" not in sql

        ops_err = OracleOps()
        for err in (RuntimeError("ORA-00942"), RuntimeError("ORA-42404"), RuntimeError("DPY-4024"), TimeoutError()):
            conn.fetchval = AsyncMock(side_effect=err)
            assert await ops_err.has_property_graph(conn) is False
            assert conn.fetchval.await_args.kwargs["timeout"] == 3.25

        conn.fetchval = AsyncMock(side_effect=RuntimeError("ORA-03113: eof"))
        with pytest.raises(RuntimeError):
            await ops_err.has_property_graph(conn)

    clear_config_cache()
    monkeypatch.setenv("HINDSIGHT_API_ORACLE_USE_PROPERTY_GRAPH", "false")
    clear_config_cache()
    try:
        assert await OracleOps().has_property_graph(conn) is False
    finally:
        monkeypatch.delenv("HINDSIGHT_API_ORACLE_USE_PROPERTY_GRAPH", raising=False)
        clear_config_cache()


@pytest.mark.asyncio
async def test_oracle_link_expansion_retriever_pgq_fallback_and_timeouts(monkeypatch):
    monkeypatch.setattr(ora_le, "fq_table", lambda t: t)
    monkeypatch.setattr(
        ora_le,
        "get_config",
        lambda: MagicMock(link_expansion_timeout=2.5, link_expansion_per_entity_limit=5, oracle_pgq_max_hops=2),
    )
    ops = OracleOps()
    monkeypatch.setattr(ops, "has_property_graph", AsyncMock(return_value=True))
    conn = MagicMock()
    conn.backend_type = "oracle"
    retriever = OracleLinkExpansionRetriever()

    conn.fetch = AsyncMock(return_value=[{"source": "entity", "id": "obs-10"}])
    res_obs = await retriever._expand_observations(conn, ["seed-obs"], 20, ops=ops)
    assert len(res_obs.entity) == 1
    assert "-[d IS derived_from]->" in conn.fetch.await_args.args[0]

    fallback_rows = MagicMock()
    monkeypatch.setattr(LinkExpansionRetriever, "_expand_combined", AsyncMock(return_value=fallback_rows))
    conn.fetch = AsyncMock(side_effect=RuntimeError("ORA-49022: graph unavailable"))
    assert await retriever._expand_combined(conn, ["seed-1"], "world", 10, ops=ops) is fallback_rows

    conn.fetch = AsyncMock(side_effect=[asyncio.TimeoutError(), [{"source": "causal", "id": "u2"}]])
    assert len((await retriever._expand_combined(conn, ["seed-1"], "world", 10, ops=ops)).causal) == 1

    conn.fetch = AsyncMock(side_effect=[RuntimeError("DPY-4024: timeout"), RuntimeError("ORA-03156: timeout")])
    res_empty = await retriever._expand_combined(conn, ["seed-1"], "world", 10, ops=ops)
    assert res_empty.entity == [] and res_empty.semantic == [] and res_empty.causal == []

    conn.fetch = AsyncMock(side_effect=RuntimeError("ORA-01002: fatal"))
    with pytest.raises(RuntimeError):
        await retriever._expand_combined(conn, ["seed-1"], "world", 10, ops=ops)


@pytest.mark.asyncio
async def test_oracle_timeout_probe_and_empty_budget_short_circuits(monkeypatch):
    monkeypatch.setattr(ora_le, "fq_table", lambda t: t)
    monkeypatch.setattr(pg_le, "fq_table", lambda t: t)
    cfg = MagicMock(link_expansion_timeout=0.05, link_expansion_per_entity_limit=5, oracle_pgq_max_hops=2)
    monkeypatch.setattr(ora_le, "get_config", lambda: cfg)
    monkeypatch.setattr(pg_le, "get_config", lambda: cfg)

    ops = OracleOps()
    ops.has_property_graph = AsyncMock(return_value=True)  # type: ignore[method-assign]
    conn = MagicMock()
    conn.backend_type = "oracle"
    conn.fetch = AsyncMock()
    retriever = OracleLinkExpansionRetriever()
    assert (await retriever._expand_combined(conn, [], "world", 10, ops=ops)).semantic == []
    assert (await retriever._expand_observations(conn, ["s"], 0, ops=ops)).entity == []
    ops.has_property_graph.assert_not_awaited()

    class _TimeoutProbeConn(OracleConnection):
        backend_type = "oracle"

        def __init__(self) -> None:
            raw = MagicMock()
            raw.version = "23.26.4.1.0"
            raw.call_timeout = 0
            super().__init__(raw)

        async def fetchval(self, _query: str, *_args, **_kwargs):
            raise TimeoutError("DPY-4024: timeout")

        async def fetch(self, _query: str, *_args, **_kwargs):
            return [{"source": "semantic", "id": "u-rel"}]

    res = await retriever._expand_combined(_TimeoutProbeConn(), ["seed-1"], "world", 10, ops=OracleOps())
    assert [row["id"] for row in res.semantic] == ["u-rel"]


def test_pgq_config_dispatch_and_postgres_asyncio_import(monkeypatch):
    from hindsight_api.config import HindsightConfig, clear_config_cache
    from hindsight_api.engine.memories import postgres as pg_mod

    assert hasattr(pg_mod, "asyncio")
    store = pg_mod.PostgresMemories({})
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    monkeypatch.setenv("HINDSIGHT_API_ORACLE_USE_PROPERTY_GRAPH", "false")
    monkeypatch.setenv("HINDSIGHT_API_ORACLE_PGQ_MAX_HOPS", "1")
    clear_config_cache()
    try:
        assert isinstance(store.graph_retriever(), OracleLinkExpansionRetriever)
        cfg = HindsightConfig.from_env()
        cfg.validate()
        assert cfg.oracle_use_property_graph is False and cfg.oracle_pgq_max_hops == 1
        monkeypatch.setenv("HINDSIGHT_API_ORACLE_PGQ_MAX_HOPS", "3")
        with pytest.raises(ValueError, match="oracle_pgq_max_hops"):
            HindsightConfig.from_env().validate()
    finally:
        for var in (
            "HINDSIGHT_API_DATABASE_BACKEND",
            "HINDSIGHT_API_ORACLE_USE_PROPERTY_GRAPH",
            "HINDSIGHT_API_ORACLE_PGQ_MAX_HOPS",
        ):
            monkeypatch.delenv(var, raising=False)
        clear_config_cache()

    probe = (
        "import importlib, pkgutil, sys\n"
        "class BlockOracle:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'oracledb' or name.startswith('oracledb.'):\n"
        "            raise ImportError('blocked')\n"
        "sys.meta_path.insert(0, BlockOracle())\n"
        "ora_pkg = importlib.import_module('hindsight_api.engine.memories.ora')\n"
        "for mod in pkgutil.iter_modules(ora_pkg.__path__, ora_pkg.__name__ + '.'):\n"
        "    assert importlib.import_module(mod.name) is not None\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def _load_pgq_migration_module():
    alembic_dir = Path(__file__).resolve().parents[1] / "hindsight_api" / "alembic"
    cfg = Config()
    cfg.set_main_option("script_location", str(alembic_dir))
    assert ScriptDirectory.from_config(cfg).get_heads() == ["o2b3c4d5e6f7"]

    mig_path = alembic_dir / "versions" / "o2b3c4d5e6f7_oracle_graph_indexes_and_pgq.py"
    spec = importlib.util.spec_from_file_location("o2b3c4d5e6f7_oracle_graph_indexes_and_pgq", mig_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_sql_matching(sqls: list[str], *tokens: str) -> bool:
    for sql in sqls:
        if all(token in sql for token in tokens):
            return True
    return False


def test_pgq_migration_covering_indexes_upgrade_downgrade_and_single_head(monkeypatch):
    mod = _load_pgq_migration_module()
    executed_ops: list[str] = []
    executed_drivers: list[tuple[str, dict | None]] = []

    class _FakeBind:
        dialect = MagicMock(name="oracle")

        def __init__(self) -> None:
            self.dialect.name = "oracle"

        def exec_driver_sql(self, sql: str, params: dict | None = None) -> None:
            executed_drivers.append((sql, params))

    monkeypatch.setattr(mod.op, "get_bind", lambda: _FakeBind())
    monkeypatch.setattr(mod.op, "execute", lambda sql: executed_ops.append(str(sql)))
    mod.upgrade()
    stmts = [params["stmt"] for _, params in executed_drivers if params and "stmt" in params]
    assert _has_sql_matching(executed_ops, "idx_ml_from_type_weight", "to_unit_id")
    assert _has_sql_matching(executed_ops, "idx_ml_to_type_weight", "from_unit_id")
    for expected in (
        "idx_ue_entity_unit",
        "idx_ec_entity2_entity1",
        "idx_mu_id_ft_upd",
        "CREATE PROPERTY GRAPH hindsight_memory_graph",
    ):
        assert _has_sql_matching(stmts, expected)
    assert _has_sql_matching(
        [sql for sql, _ in executed_drivers], "GRANT READ ON PROPERTY GRAPH hindsight_memory_graph"
    )

    executed_drivers.clear()
    mod.downgrade()
    down_stmts = [params["stmt"] for _, params in executed_drivers if params and "stmt" in params]
    for dropped in (
        "DROP PROPERTY GRAPH hindsight_memory_graph",
        "DROP INDEX idx_mu_id_ft_upd",
        "DROP INDEX idx_ml_from_type_weight",
    ):
        assert _has_sql_matching(down_stmts, dropped)
