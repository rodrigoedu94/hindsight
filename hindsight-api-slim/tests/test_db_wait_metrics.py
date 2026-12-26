import asyncio
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from prometheus_client.parser import text_string_to_metric_families

from hindsight_api import metrics
from hindsight_api.engine.db_budget import ConnectionBudgetManager


def test_cold_process_exports_both_wait_histograms():
    # Skip site startup so a plugin cannot preload dependencies on our behalf.
    probe = """
from hindsight_api import metrics
from prometheus_client import generate_latest

metrics.initialize_metrics()
collector = metrics.create_metrics_collector()
collector.record_db_acquire_wait(0.2)
collector.record_db_budget_wait(0.01)
print(generate_latest().decode())
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "HINDSIGHT_API_METRICS_BACKLOG_ENABLED": "false"}
    result = subprocess.run([sys.executable, "-S", "-c", probe], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    samples = {
        (sample.name, sample.labels.get("le")): sample.value
        for family in text_string_to_metric_families(result.stdout)
        for sample in family.samples
    }
    assert samples["hindsight_db_pool_acquire_wait_seconds_bucket", "0.05"] == 0
    assert samples["hindsight_db_budget_wait_seconds_bucket", "0.05"] == 1
    assert samples["hindsight_db_pool_acquire_wait_seconds_sum", None] == pytest.approx(0.2)
    assert samples["hindsight_db_budget_wait_seconds_sum", None] == pytest.approx(0.01)


@pytest.fixture
def meter(monkeypatch):
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    monkeypatch.setattr(metrics, "get_meter", lambda: provider.get_meter("test"))
    monkeypatch.setenv("HINDSIGHT_API_METRICS_BACKLOG_ENABLED", "false")
    try:
        collector = metrics.MetricsCollector()
        monkeypatch.setattr(metrics, "get_metrics_collector", lambda: collector)
        yield collector, reader
    finally:
        provider.shutdown()


def db_metrics(reader):
    return {
        m.name: m
        for resource in reader.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for m in scope.metrics
        if m.name.startswith("hindsight.db.")
    }


def test_pool_histogram_distinguishes_subsecond_waits(meter):
    collector, reader = meter
    for wait in (0.001, 0.05, 0.2, 1.2):
        collector.record_db_acquire_wait(wait)

    pool = db_metrics(reader)["hindsight.db.pool.acquire_wait"]
    (point,) = pool.data.data_points
    assert pool.unit == "s"
    assert point.count == 4
    assert point.sum == pytest.approx(1.451)
    assert 0.05 in point.explicit_bounds
    assert 1.0 in point.explicit_bounds
    assert {0.0, 5.0, 10.0, 25.0, 50.0, 100.0, 10000.0}.issubset(point.explicit_bounds)
    assert sum(point.bucket_counts[: point.explicit_bounds.index(0.05) + 1]) == 2
    assert sum(point.bucket_counts[: point.explicit_bounds.index(1.0) + 1]) == 3


@pytest.mark.parametrize("driver", ["asyncpg", "oracledb"])
def test_pool_gauges_are_live_for_both_drivers(meter, driver):
    collector, reader = meter
    pool = SimpleNamespace(opened=6, busy=2, min=1, max=8)
    if driver == "asyncpg":
        pool = SimpleNamespace(
            get_size=lambda: 6,
            get_idle_size=lambda: 4,
            get_min_size=lambda: 1,
            get_max_size=lambda: 8,
        )
    collector.set_db_pool(pool)
    observed = db_metrics(reader)
    for name, expected in {"size": 6, "idle": 4, "min": 1, "max": 8, "waiting": 0}.items():
        (point,) = observed[f"hindsight.db.pool.{name}"].data.data_points
        assert point.value == expected

    if driver == "oracledb":
        pool.busy = 5
    else:
        pool.get_idle_size = lambda: 1
    assert db_metrics(reader)["hindsight.db.pool.idle"].data.data_points[0].value == 1


@pytest.mark.parametrize("wrapped", [False, True])
async def test_only_admitted_waiters_record_budget_wait(meter, wrapped):
    _, reader = meter
    pool = AsyncMock()
    async with ConnectionBudgetManager().operation(max_connections=1) as op:
        acquire = op.wrap_pool(pool).acquire if wrapped else lambda: op.acquire(pool)

        async def contender():
            async with acquire():
                assert op.budget.active_count == 1

        async with acquire():
            cancelled = asyncio.create_task(contender())
            pending = asyncio.create_task(contender())
            await asyncio.sleep(0)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            assert not pending.done()
            assert pool.acquire.await_count == 1

        await asyncio.wait_for(pending, timeout=2)
        await contender()
        assert op.budget.active_count == 0
        assert pool.acquire.await_count == pool.release.await_count == 3

    recorded = db_metrics(reader)
    assert "hindsight.db.pool.acquire_wait" not in recorded
    budget = recorded["hindsight.db.budget.wait"]
    (point,) = budget.data.data_points
    assert budget.unit == "s"
    assert point.count == 1
    assert point.sum >= 0
    assert 0.05 in point.explicit_bounds
    assert not point.attributes


async def test_metrics_failure_does_not_leak_budget_or_mask_caller_error(monkeypatch):
    pool = AsyncMock()
    broken = AsyncMock(spec=metrics.MetricsCollectorBase)
    broken.record_db_budget_wait.side_effect = RuntimeError("collector unavailable")
    monkeypatch.setattr(metrics, "get_metrics_collector", lambda: broken)
    async with ConnectionBudgetManager().operation(max_connections=1) as op:
        wrapped = op.wrap_pool(pool)

        async def fail():
            async with wrapped.acquire():
                raise ValueError("caller failed")

        async with wrapped.acquire():
            task = asyncio.create_task(fail())
            await asyncio.sleep(0)

        with pytest.raises(ValueError, match="caller failed"):
            await asyncio.wait_for(task, timeout=2)
        broken.record_db_budget_wait.assert_called_once()
        assert op.budget.active_count == 0
        assert not op.budget.semaphore.locked()
        assert pool.acquire.await_count == pool.release.await_count == 2
