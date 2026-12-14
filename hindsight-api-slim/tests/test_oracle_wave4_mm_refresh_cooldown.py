"""Wave-4 failed mental-model refresh cooldown: config, scheduling and live Oracle 26ai recovery.

A model whose automatic refresh failed is paused for
``mental_model_failed_refresh_cooldown_seconds`` and then retried by the maintenance scan — for
``refresh_after_consolidation`` models only: cron-only models stay on their own schedule.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from hindsight_api.config import (
    DEFAULT_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS,
    ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS,
    HindsightConfig,
    clear_config_cache,
)
from hindsight_api.engine.maintenance import MaintenanceLoop
from hindsight_api.engine.memory_engine import MemoryEngine, _mm_refresh_paused_clause
from hindsight_api.engine.schema import fq_table
from tests.oracle_wave4_support import insert_unit, oracle_bank, oracle_engine, unit_vec  # noqa: F401  (fixtures)


def _mm_schedule_row(mm_id: str, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_name": "public",
        "bank_id": "b1",
        "mental_model_id": mm_id,
        "refresh_cron": None,
        "full_refresh_cron": None,
        "refresh_after_consolidation": False,
        "last_refreshed_at": None,
        "last_full_refreshed_at": None,
        "last_refresh_failed_at": None,
    }
    base.update(overrides)
    return base


def test_wave4d_failed_refresh_cooldown_config_and_predicate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cooldown defaults to 6h (21600s), supports 0 and -1, and computes exact UTC cutoffs."""
    monkeypatch.delenv(ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS, raising=False)
    assert HindsightConfig.from_env().mental_model_failed_refresh_cooldown_seconds == (
        DEFAULT_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS
    )
    assert DEFAULT_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS == 21600

    monkeypatch.setenv(ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS, "0")
    assert HindsightConfig.from_env().mental_model_failed_refresh_cooldown_seconds == 0

    monkeypatch.setenv(ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS, "-1")
    assert HindsightConfig.from_env().mental_model_failed_refresh_cooldown_seconds == -1

    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    sql, params = _mm_refresh_paused_clause(3, now=now, cooldown_seconds=21600)
    assert "last_refresh_failed_at > $3" in sql
    assert params == [now - timedelta(hours=6)]
    assert _mm_refresh_paused_clause(3, now=now, cooldown_seconds=0) == ("1 = 0", [])
    perpetual_sql, perpetual_params = _mm_refresh_paused_clause(3, now=now, cooldown_seconds=-1)
    assert "last_refresh_failed_at > $" not in perpetual_sql
    assert perpetual_params == []


def test_wave4d_post_cooldown_respects_full_refresh_cron_schedule() -> None:
    """Post-cooldown recovery must not promote cron-only models outside their cron window."""
    saturday = datetime(2026, 12, 12, 11, 0, tzinfo=timezone.utc)
    sunday = datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc)
    last_sunday = datetime(2026, 12, 6, 3, 5, tzinfo=timezone.utc)
    wednesday = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    failed_7h_ago = saturday - timedelta(hours=7)

    sunday_full_only = _mm_schedule_row(
        "mm-full-sunday",
        full_refresh_cron="0 3 * * 0",
        last_refreshed_at=wednesday,
        last_full_refreshed_at=last_sunday,
        last_refresh_failed_at=failed_7h_ago,
    )
    sunday_refresh_only = _mm_schedule_row(
        "mm-cron-sunday", refresh_cron="0 3 * * 0", last_refreshed_at=last_sunday, last_refresh_failed_at=failed_7h_ago
    )
    after_cons_ready = _mm_schedule_row(
        "mm-after-cons-ready",
        refresh_after_consolidation=True,
        last_refreshed_at=wednesday,
        last_refresh_failed_at=failed_7h_ago,
    )
    after_cons_paused = _mm_schedule_row(
        "mm-after-cons-paused",
        refresh_after_consolidation=True,
        last_refreshed_at=wednesday,
        last_refresh_failed_at=saturday - timedelta(hours=1),
    )

    rows = [sunday_full_only, sunday_refresh_only, after_cons_ready, after_cons_paused]
    due_sat = MaintenanceLoop._collect_due_mm_refreshes(rows, saturday, cooldown_seconds=21600)
    assert [(item.row["mental_model_id"], item.full) for item in due_sat] == [("mm-after-cons-ready", False)]
    assert MaintenanceLoop._collect_due_mm_refreshes(rows, saturday, cooldown_seconds=-1) == []

    due_sun = MaintenanceLoop._collect_due_mm_refreshes(
        [sunday_full_only, sunday_refresh_only], sunday, cooldown_seconds=21600
    )
    assert [(item.row["mental_model_id"], item.full) for item in due_sun] == [
        ("mm-full-sunday", True),
        ("mm-cron-sunday", False),
    ]


@dataclass(frozen=True)
class _MMRow:
    """One mental model row of the cooldown scenario."""

    mm_id: str
    trigger: dict[str, Any]
    last_refreshed: datetime
    last_full: datetime | None
    last_seen: datetime
    failed_at: datetime


def _cooldown_scenario(now: datetime, suffix: str) -> list[_MMRow]:
    """Paused (failed 1h ago), ready (7h ago), fresh (nothing new), two cron models not due, one full-cron due."""

    def ago(hours: float) -> datetime:
        return now - timedelta(hours=hours)

    not_due = f"0 3 * * {(now + timedelta(days=2)).isoweekday() % 7}"
    due = f"0 3 * * {(now - timedelta(days=2)).isoweekday() % 7}"
    after_consolidation = {"refresh_after_consolidation": True}
    return [
        _MMRow(f"mm-paused-{suffix}", after_consolidation, ago(24), None, ago(24), ago(1)),
        _MMRow(f"mm-ready-{suffix}", after_consolidation, ago(24), None, ago(24), ago(7)),
        _MMRow(f"mm-fresh-{suffix}", after_consolidation, ago(24), None, ago(1 / 6), ago(7)),
        _MMRow(f"mm-full-not-due-{suffix}", {"full_refresh_cron": not_due}, ago(10), ago(12), ago(24), ago(7)),
        _MMRow(f"mm-cron-not-due-{suffix}", {"refresh_cron": not_due}, ago(10), None, ago(24), ago(7)),
        _MMRow(f"mm-full-due-{suffix}", {"full_refresh_cron": due}, ago(8 * 24), ago(10 * 24), ago(24), ago(7)),
    ]


async def _insert_mm_rows(conn: Any, bank_id: str, rows: list[_MMRow]) -> None:
    for row in rows:
        await conn.execute(
            f"INSERT INTO {fq_table('mental_models')} "
            "(id, bank_id, subtype, name, description, source_query, content, trigger, "
            "last_refreshed_at, last_full_refreshed_at, last_memory_seen_at, last_refresh_failed_at) "
            "VALUES ($1, $2, 'pinned', $3, 'desc', 'status?', 'old content', $4, $5, $6, $7, $8)",
            row.mm_id,
            bank_id,
            f"Model {row.mm_id}",
            row.trigger,
            row.last_refreshed,
            row.last_full,
            row.last_seen,
            row.failed_at,
        )


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_maintenance_mm_refresh_cooldown_recovery_deduplicated(
    oracle_bank: tuple[MemoryEngine, Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 6 E2E: real MaintenanceLoop + Oracle staleness recover post-cooldown without violating cron."""
    engine, backend, bank_id = oracle_bank
    now = datetime.now(timezone.utc)
    suffix = uuid.uuid4().hex[:6]
    async with backend.acquire() as conn:
        await insert_unit(
            conn,
            bank_id,
            uid=uuid.uuid4(),
            text="Fresh world memory",
            fact_type="world",
            emb=unit_vec(17),
            tags=[],
            event_date=now - timedelta(hours=2),
        )
        await _insert_mm_rows(conn, bank_id, _cooldown_scenario(now, suffix))

    monkeypatch.setenv(ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS, "21600")
    clear_config_cache()
    assert await engine._automatic_refresh_paused(bank_id, f"mm-paused-{suffix}") is True
    assert await engine._automatic_refresh_paused(bank_id, f"mm-ready-{suffix}") is False

    loop = MaintenanceLoop(engine=engine)
    await loop._run_scheduled_mm_refresh()
    await loop._run_scheduled_mm_refresh()

    async with backend.acquire() as conn:
        ops = await conn.fetch(
            f"SELECT status, task_payload FROM {fq_table('async_operations')} "
            "WHERE bank_id = $1 AND operation_type = 'refresh_mental_model'",
            bank_id,
        )
    by_mm = {op["task_payload"]["mental_model_id"]: op for op in ops}
    assert len(ops) == 2 and set(by_mm) == {f"mm-ready-{suffix}", f"mm-full-due-{suffix}"}
    assert all(op["status"] == "pending" for op in ops)
    assert by_mm[f"mm-ready-{suffix}"]["task_payload"].get("_mode") is None
    assert by_mm[f"mm-full-due-{suffix}"]["task_payload"].get("_mode") == "full"
