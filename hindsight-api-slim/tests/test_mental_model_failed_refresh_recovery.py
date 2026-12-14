"""PostgreSQL: the scheduled scan re-submits a failed automatic refresh after its cooldown.

A ``refresh_after_consolidation`` model whose refresh failed is paused for
``mental_model_failed_refresh_cooldown_seconds``. Once that has elapsed, the maintenance
loop's scan must pick it up again — which needs ``mental_models_with_cron()`` to return the
model with ``last_refresh_failed_at`` and ``refresh_after_consolidation`` (migration
``46fd60b4fa66``). Before it, the routine returned cron models only, so this recovery could
never fire from the scan on PostgreSQL. Refresh submission is recorded, not executed.
"""

import json
import uuid

import pytest

from hindsight_api.config import get_config
from hindsight_api.engine.maintenance import MaintenanceLoop
from hindsight_api.engine.memory_engine import MemoryEngine
from tests.test_mental_model_scheduled_refresh import _make_bank, _new_fact, _patch_submit

# Same group as the scheduled-refresh tests: each pass scans every bank in the shared database.
pytestmark = pytest.mark.xdist_group("mental_model_scheduled_refresh")


async def _insert_auto_refresh_mm(conn, bank_id: str, *, failed_offset: str | None) -> str:
    """A ``refresh_after_consolidation`` model refreshed 3 days ago; ``failed_offset`` (an
    interval before now) sets ``last_refresh_failed_at``, None leaves it unset."""
    mm_id = f"mm-{uuid.uuid4().hex}"
    failed_at = f"now() - INTERVAL '{failed_offset}'" if failed_offset else "NULL"
    await conn.execute(
        f"""
        INSERT INTO mental_models
          (id, bank_id, subtype, name, source_query, content, tags, trigger, last_refreshed_at,
           last_refresh_failed_at)
        VALUES ($1, $2, 'pinned', 'auto model', 'what changed', 'body', $3, $4::jsonb,
                now() - INTERVAL '3 days', {failed_at})
        """,
        mm_id,
        bank_id,
        [],
        json.dumps({"refresh_after_consolidation": True}),
    )
    return mm_id


@pytest.mark.asyncio
async def test_routine_returns_failed_auto_refresh_models_with_recovery_columns(memory: MemoryEngine, request_context):
    bank = await _make_bank(memory, request_context)
    async with memory._pool.acquire() as conn:
        failed_mm = await _insert_auto_refresh_mm(conn, bank, failed_offset="2 days")
        healthy_mm = await _insert_auto_refresh_mm(conn, bank, failed_offset=None)
        rows = await conn.fetch("SELECT * FROM public.mental_models_with_cron() WHERE bank_id = $1", bank)

    by_id = {r["mental_model_id"]: r for r in rows}
    assert healthy_mm not in by_id  # never failed, no cron -> nothing for the scan to do
    failed_row = by_id[failed_mm]
    assert failed_row["refresh_after_consolidation"] is True
    assert failed_row["last_refresh_failed_at"] is not None
    assert failed_row["refresh_cron"] is None


@pytest.mark.asyncio
async def test_scan_resubmits_failed_auto_refresh_only_after_cooldown(
    memory: MemoryEngine, request_context, monkeypatch
):
    cooldown = get_config().mental_model_failed_refresh_cooldown_seconds
    assert cooldown > 0, "default cooldown pauses the model; this test needs a positive window"
    bank = await _make_bank(memory, request_context)
    async with memory._pool.acquire() as conn:
        recovered_mm = await _insert_auto_refresh_mm(conn, bank, failed_offset=f"{cooldown + 3600} seconds")
        cooling_mm = await _insert_auto_refresh_mm(conn, bank, failed_offset="1 minute")
    await _new_fact(memory, bank)  # newer than last_refreshed_at -> both stale

    submitted = _patch_submit(memory, monkeypatch)
    await MaintenanceLoop(memory)._run_scheduled_mm_refresh()

    assert recovered_mm in submitted
    assert cooling_mm not in submitted
