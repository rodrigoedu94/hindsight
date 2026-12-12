"""Oracle-native discovery for scheduled mental-model refreshes and post-cooldown recovery."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from ....schema_context import _current_schema
from ...db_utils import acquire_with_retry
from ...schema import fq_table

logger = logging.getLogger(__name__)


def utc_dt(value: datetime | None) -> datetime | None:
    """Attach UTC tzinfo to naive timestamps returned by Oracle."""
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _parse_trigger_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _is_failed_since_last_refresh(row: Any) -> datetime | None:
    failed_at = utc_dt(row.get("last_refresh_failed_at"))
    if failed_at is None:
        return None
    last_refreshed = utc_dt(row.get("last_refreshed_at"))
    if last_refreshed is not None and failed_at <= last_refreshed:
        return None
    return failed_at


def failed_refresh_recovery_due(row: Any, now: datetime, cooldown_seconds: int) -> bool:
    """Return True when a failed ``refresh_after_consolidation`` model has cleared its cooldown.

    Cron-only triggers (``refresh_cron`` / ``full_refresh_cron``) are deliberately excluded:
    a failed cron run does not advance ``last_refreshed_at`` or ``last_full_refreshed_at``,
    so its cron predicate already keeps it due once the pause expires, and a cron-only model
    must never be promoted to a normal refresh outside its configured schedule.
    """
    if cooldown_seconds < 0 or not row.get("refresh_after_consolidation"):
        return False
    failed_at = _is_failed_since_last_refresh(row)
    if failed_at is None:
        return False
    if cooldown_seconds == 0:
        return True
    return failed_at <= now - timedelta(seconds=cooldown_seconds)


def _build_refresh_row(schema: str, row: Any) -> dict[str, Any] | None:
    trigger = _parse_trigger_dict(row.get("trigger"))
    refresh_cron = trigger.get("refresh_cron") or None
    full_refresh_cron = trigger.get("full_refresh_cron") or None
    refresh_after_consolidation = bool(trigger.get("refresh_after_consolidation"))
    has_cron = bool(refresh_cron or full_refresh_cron)
    has_failed_recovery = refresh_after_consolidation and row.get("last_refresh_failed_at") is not None
    if not has_cron and not has_failed_recovery:
        return None
    return {
        "schema_name": schema,
        "bank_id": row["bank_id"],
        "mental_model_id": row["mental_model_id"],
        "refresh_cron": refresh_cron,
        "full_refresh_cron": full_refresh_cron,
        "refresh_after_consolidation": refresh_after_consolidation,
        "last_refreshed_at": row.get("last_refreshed_at"),
        "last_full_refreshed_at": row.get("last_full_refreshed_at"),
        "last_refresh_failed_at": row.get("last_refresh_failed_at"),
    }


async def _fetch_schema_mm_rows(backend: Any, schema: str) -> list[Any]:
    token = _current_schema.set(schema)
    try:
        async with acquire_with_retry(backend, max_retries=1) as conn:
            return list(
                await conn.fetch(
                    f"""
                    SELECT mm.bank_id, mm.id AS mental_model_id, mm.trigger,
                           mm.last_refreshed_at, mm.last_full_refreshed_at,
                           mm.last_refresh_failed_at
                    FROM {fq_table("mental_models")} mm
                    WHERE NOT EXISTS (
                        SELECT 1 FROM {fq_table("async_operations")} o
                        WHERE o.bank_id = mm.bank_id
                          AND o.operation_type = 'refresh_mental_model'
                          AND o.status IN ('pending', 'processing')
                          AND o.task_payload->>'mental_model_id' = mm.id
                    )
                    """
                )
            )
    finally:
        _current_schema.reset(token)


async def _discover_schema_rows(backend: Any, schema: str) -> list[dict[str, Any]]:
    try:
        raw_rows = await _fetch_schema_mm_rows(backend, schema)
    except Exception as exc:
        logger.warning(f"Scheduled mental model refresh discovery failed for schema {schema}: {exc}")
        return []
    entries = (_build_refresh_row(schema, raw_row) for raw_row in raw_rows)
    return [entry for entry in entries if entry is not None]


async def discover_oracle_mm_refresh_rows(
    backend: Any,
    schemas: list[str],
    stop_event: asyncio.Event,
) -> list[dict[str, Any]]:
    """Discover Oracle mental models eligible for cron or post-cooldown automatic refresh."""
    discovered: list[dict[str, Any]] = []
    for schema in schemas:
        if stop_event.is_set():
            break
        discovered.extend(await _discover_schema_rows(backend, schema))
    return discovered
