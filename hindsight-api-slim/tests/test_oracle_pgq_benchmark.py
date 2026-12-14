"""Offline checks for the Oracle SQL/PGQ benchmark kit."""

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_oracle_pgq.py"


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    return importlib.import_module(SCRIPT.stem)


def _assert_dry_run_workload(workload: dict) -> None:
    assert "p50_ms" not in workload and "p95_ms" not in workload
    (statement,) = workload["statements"]
    sql = statement["sql"]
    assert ("GRAPH_TABLE (" in sql) is (workload["mode"] != "relational")
    assert statement["explain_plan_sql"] == f"EXPLAIN PLAN FOR {sql}"
    assert "$1" not in sql and "/*EXPAND:" not in sql
    assert set(re.findall(r":(\w+)\b", sql)) == set(statement["binds"])
    expected_bytes = [index.to_bytes(16, "big") for index in range(1, 4)]
    if workload["mode"] == "pgq":
        assert "JSON_TABLE(" in sql
        seed_json = json.loads(statement["binds"]["1"])
        assert [bytes.fromhex(s.replace("-", "")) for s in seed_json] == expected_bytes
    else:
        raw_values = {bytes.fromhex(statement["binds"][key]) for key in statement["raw_bind_names"]}
        assert raw_values == set(expected_bytes)


def test_dry_run_exports_explain_plans_and_matching_oracle_binds(tmp_path):
    output = tmp_path / "dry-run.json"
    env = {key: value for key, value in os.environ.items() if key != "HINDSIGHT_API_DATABASE_URL"}
    subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run", "--seed-count", "3", "--output", str(output)],
        env=env,
        capture_output=True,
        check=True,
        timeout=60,
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["dry_run"] is True
    assert report["seed_count"] == 3
    assert "DBMS_XPLAN.DISPLAY" in report["display_plan_sql"]
    assert [w["mode"] for w in report["workloads"]] == ["relational", "hybrid", "pgq", "pgq", "relational", "pgq"]

    for workload in report["workloads"]:
        _assert_dry_run_workload(workload)

    one_hop = report["workloads"][2]["statements"][0]["sql"]
    two_hops = report["workloads"][3]["statements"][0]["sql"]
    assert "l1.weight * l2.weight * 0.7" not in one_hop
    assert "l1.weight * l2.weight * 0.7" in two_hops


@pytest.mark.parametrize("samples,p50,p95", [([30.0, 10.0, 20.0], 20.0, 29.0), ([3.0], 3.0, 3.0)])
def test_summarize_timings_interpolates_p50_and_p95(benchmark, samples, p50, p95):
    result = benchmark.summarize_timings("Combined LinkExpansion (Relational CTE)", "relational", samples, 4)
    assert result.iterations == len(samples)
    assert result.row_count == 4
    assert (result.p50_ms, result.p95_ms) == (p50, p95)


@pytest.mark.parametrize(
    "has_pgq,expected_modes",
    [(True, ["relational", "hybrid", "pgq", "pgq", "relational", "pgq"]), (False, ["relational", "relational"])],
)
async def test_live_benchmark_keeps_relational_baselines_when_pgq_is_unavailable(
    benchmark, monkeypatch, has_pgq, expected_modes
):
    from hindsight_api.engine.db import ops_oracle, oracle

    async def fetch(sql, *_args):
        if sql.startswith("SELECT id FROM "):
            return [{"id": "00000000-0000-0000-0000-000000000001"}]
        return []

    backend = MagicMock()
    backend.initialize = AsyncMock()
    backend.shutdown = AsyncMock()
    conn = backend.acquire.return_value.__aenter__.return_value
    conn.fetch = AsyncMock(side_effect=fetch)
    monkeypatch.setattr(oracle, "OracleBackend", lambda: backend)
    monkeypatch.setattr(ops_oracle.OracleOps, "has_property_graph", AsyncMock(return_value=has_pgq))
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")

    args = benchmark.parse_args(["--bank-id", "test", "--database-url", "mock", "--iterations", "2", "--warmup", "1"])
    report = await benchmark.run_benchmark(args)

    assert report["has_property_graph"] is has_pgq
    assert report["seed_count"] == report["observation_seed_count"] == 1
    assert [w["mode"] for w in report["workloads"]] == expected_modes
    assert all(w["iterations"] == 2 and w["p50_ms"] <= w["p95_ms"] for w in report["workloads"])
    assert sum(call.args[0].startswith("/* BENCH_LIN273_") for call in conn.fetch.await_args_list) == 3 * len(
        expected_modes
    )
    backend.shutdown.assert_awaited_once()
