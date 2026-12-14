#!/usr/bin/env python3
"""Reproducible Oracle AI Database 26ai SQL/PGQ vs Relational CTE benchmark (LIN-272 / LIN-273).

Reads HINDSIGHT_API_DATABASE_URL from the environment, measures p50/p95 latency
and optional V$SQL buffer_gets across Relational CTE vs SQL/PGQ workloads, and
writes structured JSON for scripts/generate_pgq_charts.py.

Use --dry-run to export Oracle SQL, named binds, and EXPLAIN
PLAN commands with synthetic seed UUIDs. Convert the hex values listed in each
statement's raw_bind_names to bytes before binding them with python-oracledb.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from hindsight_api.engine.db.base import DatabaseConnection

REPO_ROOT = Path(__file__).resolve().parents[1]
SLIM_DIR = REPO_ROOT / "hindsight-api-slim"
if str(SLIM_DIR) not in sys.path:
    sys.path.insert(0, str(SLIM_DIR))

MEMORY_UNITS = "memory_units"
UNIT_ENTITIES = "unit_entities"
MEMORY_LINKS = "memory_links"
PROPERTY_GRAPH = "hindsight_memory_graph"


@dataclass(frozen=True)
class Workload:
    name: str
    mode: str
    marker: str
    fetch: Callable[[], Awaitable[Any]]


@dataclass(frozen=True)
class ExplainStatement:
    sql: str
    explain_plan_sql: str
    binds: dict[str, int | str]
    raw_bind_names: list[str]


@dataclass(frozen=True)
class DryRunWorkload:
    name: str
    mode: str
    statements: list[ExplainStatement]


@dataclass(frozen=True)
class DryRunReport:
    dry_run: bool
    seed_count: int
    display_plan_sql: str
    workloads: list[DryRunWorkload]


@dataclass
class WorkloadMetrics:
    name: str
    mode: str
    iterations: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    row_count: int
    buffer_gets_per_exec: float | None = None
    # Server-side time per execution and the plan it ran, from the same V$SQL cursors.
    # Pass a plan_hash_value's sql_id to DBMS_XPLAN.DISPLAY_CURSOR for the full plan.
    elapsed_ms_per_exec: float | None = None
    plan_hash_values: list[int] | None = None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def summarize_timings(
    name: str,
    mode: str,
    latencies_ms: list[float],
    row_count: int,
    *,
    buffer_gets_per_exec: float | None = None,
    elapsed_ms_per_exec: float | None = None,
    plan_hash_values: list[int] | None = None,
) -> WorkloadMetrics:
    return WorkloadMetrics(
        name=name,
        mode=mode,
        iterations=len(latencies_ms),
        p50_ms=round(_percentile(latencies_ms, 0.50), 3),
        p95_ms=round(_percentile(latencies_ms, 0.95), 3),
        mean_ms=round(statistics.fmean(latencies_ms), 3) if latencies_ms else 0.0,
        min_ms=round(min(latencies_ms), 3) if latencies_ms else 0.0,
        max_ms=round(max(latencies_ms), 3) if latencies_ms else 0.0,
        row_count=row_count,
        buffer_gets_per_exec=round(buffer_gets_per_exec, 2) if buffer_gets_per_exec is not None else None,
        elapsed_ms_per_exec=round(elapsed_ms_per_exec, 3) if elapsed_ms_per_exec is not None else None,
        plan_hash_values=plan_hash_values,
    )


class _MarkedConnection:
    """Prefix a marker comment to the SQL a builder sends, so V$SQL can find its cursor."""

    def __init__(self, conn: Any, marker: str) -> None:
        self._conn = conn
        self._marker = marker

    async def fetch(self, query: str, *args: Any) -> Any:
        return await self._conn.fetch(f"/* {self._marker} */ {query}", *args)


class _PlanConnection:
    """Capture the SQL and bind values the Oracle driver would receive."""

    def __init__(self) -> None:
        self.statements: list[ExplainStatement] = []

    async def fetch(self, query: str, *args: Any) -> list[Any]:
        from hindsight_api.engine.db.oracle import OracleConnection, _convert_args, _rewrite_pg_to_oracle

        sql, _, _ = _rewrite_pg_to_oracle(query)
        params = {str(index): value for index, value in enumerate(_convert_args(args), start=1)}
        sql, expanded_params = OracleConnection._expand_any_lists(sql, params)
        binds = expanded_params or {}
        self.statements.append(
            ExplainStatement(
                sql=sql,
                explain_plan_sql=f"EXPLAIN PLAN FOR {sql}",
                binds={key: value.hex() if isinstance(value, bytes) else value for key, value in binds.items()},
                raw_bind_names=[key for key, value in binds.items() if isinstance(value, bytes)],
            )
        )
        return []


async def _try_fetch_sql_stats(conn: Any, marker: str) -> dict[str, Any]:
    """buffer_gets and elapsed_time per execution, and the plan hash values, for one marker.

    Needs SELECT on V$SQL; without it every field stays None and only client latency is kept.
    """
    try:
        rows = await conn.fetch(
            """
            SELECT plan_hash_value, SUM(buffer_gets) AS gets, SUM(elapsed_time) AS elapsed_us,
                   SUM(executions) AS execs
            FROM v$sql
            WHERE sql_text LIKE $1
              AND sql_text NOT LIKE '%v$sql%'
            GROUP BY plan_hash_value
            """,
            f"%{marker}%",
        )
    except Exception:
        return {}
    execs = sum(int(r["execs"] or 0) for r in rows)
    if not execs:
        return {}
    return {
        "buffer_gets_per_exec": sum(float(r["gets"] or 0) for r in rows) / execs,
        "elapsed_ms_per_exec": sum(float(r["elapsed_us"] or 0) for r in rows) / execs / 1000.0,
        "plan_hash_values": sorted(int(r["plan_hash_value"]) for r in rows),
    }


async def _benchmark_coro(
    workload: Workload,
    *,
    warmup: int,
    iterations: int,
    conn: Any,
) -> WorkloadMetrics:
    from hindsight_api.engine.db.ops import LinkExpansionRows

    for _ in range(warmup):
        await workload.fetch()

    timings_ms: list[float] = []
    last_count = 0
    for _ in range(iterations):
        t0 = time.perf_counter()
        result = await workload.fetch()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        if isinstance(result, LinkExpansionRows):
            last_count = len(result.entity) + len(result.semantic) + len(result.causal)
        else:
            last_count = len(result)

    stats = await _try_fetch_sql_stats(conn, workload.marker)
    return summarize_timings(workload.name, workload.mode, timings_ms, last_count, **stats)


def _combined_workloads(
    args: argparse.Namespace, conn: Any, seed_ids: list, *, has_pgq: bool, run: str
) -> Iterator[Workload]:
    from hindsight_api.engine.db.ops import UpdatedWindow
    from hindsight_api.engine.db.ops_oracle import OracleOps
    from hindsight_api.engine.memories.ora import pgq

    ops = OracleOps()
    window = UpdatedWindow(after=None, before=None, first_param_index=4)
    for label, mode, suffix, hops in (
        ("Relational CTE", "relational", "REL", None),
        ("Hybrid", "hybrid", "V130", 2),
        ("SQL/PGQ 1-hop", "pgq", "PGQ_1HOP", 1),
        ("SQL/PGQ 2-hop", "pgq", "PGQ_2HOP", 2),
    ):
        if mode != "relational" and not has_pgq:
            continue
        entity = (
            pgq.build_pgq_entity_expansion_cte(PROPERTY_GRAPH, MEMORY_UNITS, args.per_entity_limit, window)
            if mode == "pgq"
            else ops.build_entity_expansion_cte(MEMORY_UNITS, UNIT_ENTITIES, args.per_entity_limit, window)
        )
        causal = (
            ops.build_semantic_causal_cte(MEMORY_LINKS, MEMORY_UNITS, window)
            if hops is None
            else pgq.build_pgq_semantic_causal_cte(PROPERTY_GRAPH, MEMORY_UNITS, window, max_causal_hops=hops)
        )
        seed_cte = f"{pgq.build_pgq_seed_ids_cte()},\n            " if mode != "relational" else ""
        sql = f"""
            WITH {seed_cte}{entity}, {causal}
            SELECT * FROM entity_expanded UNION ALL SELECT * FROM semantic_expanded UNION ALL SELECT * FROM causal_expanded
        """
        marker = f"BENCH_LIN273_COMBINED_{suffix} {run}"
        yield Workload(
            f"Combined LinkExpansion ({label})",
            mode,
            marker,
            partial(_MarkedConnection(conn, marker).fetch, sql, seed_ids, args.fact_type, args.budget),
        )


def _observation_workloads(
    args: argparse.Namespace, conn: Any, seed_ids: list, *, has_pgq: bool, run: str
) -> Iterator[Workload]:
    from hindsight_api.engine.db.ops import UpdatedWindow
    from hindsight_api.engine.db.ops_oracle import OracleOps
    from hindsight_api.engine.memories.ora import pgq

    if not seed_ids:
        return
    window = UpdatedWindow(after=None, before=None, first_param_index=3)
    marker = f"BENCH_LIN273_OBS_REL {run}"
    yield Workload(
        "Observation Expansion (Relational CTE)",
        "relational",
        marker,
        partial(
            OracleOps().expand_observations,
            cast("DatabaseConnection", _MarkedConnection(conn, marker)),  # The builder only calls fetch.
            MEMORY_UNITS,
            UNIT_ENTITIES,
            MEMORY_LINKS,
            seed_ids,
            args.budget,
            args.per_entity_limit,
            window,
        ),
    )
    if has_pgq:
        marker = f"BENCH_LIN273_OBS_PGQ {run}"
        yield Workload(
            "Observation Expansion (SQL/PGQ derived_from)",
            "pgq",
            marker,
            partial(
                pgq.expand_observations_pgq,
                _MarkedConnection(conn, marker),
                PROPERTY_GRAPH,
                MEMORY_UNITS,
                seed_ids,
                args.budget,
                args.per_entity_limit,
                window,
                max_causal_hops=2,
            ),
        )


async def build_dry_run(args: argparse.Namespace) -> DryRunReport:
    previous_backend = os.environ.get("HINDSIGHT_API_DATABASE_BACKEND")
    os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = "oracle"
    try:
        # MATCH predicates use UUID binds. Fix the IDs and run marker so the output
        # is reproducible and list expansion matches the requested seed count.
        seed_ids = [uuid.UUID(int=i) for i in range(1, args.seed_count + 1)]
        conn = _PlanConnection()
        workloads = [
            *_combined_workloads(args, conn, seed_ids, has_pgq=True, run="dry_run"),
            *_observation_workloads(args, conn, seed_ids, has_pgq=True, run="dry_run"),
        ]
        plans: list[DryRunWorkload] = []
        for workload in workloads:
            await workload.fetch()
            plans.append(DryRunWorkload(workload.name, workload.mode, conn.statements.copy()))
            conn.statements.clear()
        return DryRunReport(
            dry_run=True,
            seed_count=len(seed_ids),
            display_plan_sql="SELECT plan_table_output FROM TABLE(DBMS_XPLAN.DISPLAY(NULL, NULL, 'TYPICAL'))",
            workloads=plans,
        )
    finally:
        if previous_backend is None:
            os.environ.pop("HINDSIGHT_API_DATABASE_BACKEND", None)
        else:
            os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = previous_backend


async def _fetch_seeds(conn: Any, args: argparse.Namespace, fact_type: str) -> list:
    from hindsight_api.engine.db.oracle import OracleLiteralStr

    rows = await conn.fetch(
        f"SELECT id FROM {MEMORY_UNITS} WHERE bank_id = $1 AND fact_type = $2 "
        "ORDER BY updated_at DESC FETCH FIRST $3 ROWS ONLY",
        OracleLiteralStr(args.bank_id),  # A UUID-shaped bank ID still binds as VARCHAR2.
        fact_type,
        args.seed_count,
    )
    return [row["id"] for row in rows]


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    db_url = args.database_url or os.getenv("HINDSIGHT_API_DATABASE_URL", "")
    if not db_url:
        raise SystemExit("Missing database URL. Set HINDSIGHT_API_DATABASE_URL or pass --database-url.")
    os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = "oracle"

    from hindsight_api.engine.db.ops_oracle import OracleOps
    from hindsight_api.engine.db.oracle import OracleBackend

    backend = OracleBackend()
    await backend.initialize(db_url, min_size=1, max_size=2)
    # V$SQL keeps cursors across runs, so include a unique tag on each workload.
    run = uuid.uuid4().hex[:8]
    try:
        async with backend.acquire() as conn:
            has_pgq = await OracleOps().has_property_graph(conn)
            seed_ids = await _fetch_seeds(conn, args, args.fact_type)
            if not seed_ids:
                raise SystemExit(
                    f"No seed memory_units found for bank_id={args.bank_id!r}, fact_type={args.fact_type!r}."
                )
            obs_seed_ids = await _fetch_seeds(conn, args, "observation")
            workloads = [
                *_combined_workloads(args, conn, seed_ids, has_pgq=has_pgq, run=run),
                *_observation_workloads(args, conn, obs_seed_ids, has_pgq=has_pgq, run=run),
            ]
            metrics = [
                asdict(await _benchmark_coro(w, warmup=args.warmup, iterations=args.iterations, conn=conn))
                for w in workloads
            ]
            return {
                "generated_at": datetime.now(UTC).isoformat(),
                "bank_id": args.bank_id,
                "fact_type": args.fact_type,
                "seed_count": len(seed_ids),
                "observation_seed_count": len(obs_seed_ids),
                "budget": args.budget,
                "per_entity_limit": args.per_entity_limit,
                "has_property_graph": has_pgq,
                "workloads": metrics,
            }
    finally:
        await backend.shutdown()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Oracle 26ai SQL/PGQ vs Relational CTEs.")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--bank-id", help="Bank to sample (required for live benchmarks).")
    parser.add_argument("--fact-type", default="world")
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--per-entity-limit", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--dry-run", action="store_true", help="Export SQL and EXPLAIN PLAN commands without Oracle.")
    parser.add_argument(
        "--output", help="Output JSON path (defaults to pgq_benchmark_results.json or pgq_dry_run.json)."
    )
    args = parser.parse_args(argv)
    if not args.dry_run and not args.bank_id:
        parser.error("--bank-id is required for a live benchmark")
    for flag, val in (
        ("--seed-count", args.seed_count),
        ("--budget", args.budget),
        ("--per-entity-limit", args.per_entity_limit),
        ("--iterations", args.iterations),
    ):
        if val <= 0:
            parser.error(f"{flag} must be >= 1 (got {val})")
    if args.warmup < 0:
        parser.error(f"--warmup must be >= 0 (got {args.warmup})")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        report = asdict(asyncio.run(build_dry_run(args)))
        out_path = Path(args.output or "pgq_dry_run.json")
        output_kind = "dry-run plans"
    else:
        report = asyncio.run(run_benchmark(args))
        out_path = Path(args.output or "pgq_benchmark_results.json")
        output_kind = "benchmark results"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {output_kind} to {out_path} ({len(report['workloads'])} workloads).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
