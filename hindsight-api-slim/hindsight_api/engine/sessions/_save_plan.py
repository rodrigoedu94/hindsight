"""Persist a session's save intent and acknowledge delivery in separate short transactions."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from ..db.base import DatabaseBackend
from ..db_utils import acquire_with_retry
from ..schema import fq_table
from ._messages import _settings_of
from ._store import SessionKey
from .models import SessionSettings
from .saving import SaveTarget, lit_pair, require_save_receipt


class SavePlan(BaseModel):
    """A save in flight: the last turn it covers, its retain operation, and covered turn ends."""

    to_seq: int
    operation_id: str
    turns_since_save: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class SaveBatch:
    plan: SavePlan
    document_id: str
    saved_seq: int
    settings: SessionSettings
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SaveProgress:
    turns_left: bool
    drop_turns: bool


async def prepare_save(
    backend: DatabaseBackend,
    key: SessionKey,
    limit: int,
    idle_deadline: Callable[[Any, int], datetime | None],
) -> SaveBatch | datetime | None:
    """Reuse an interrupted batch even when a newly arrived turn resets the idle window."""
    async with acquire_with_retry(backend) as conn:
        async with conn.transaction():
            ids = lit_pair(conn, key.bank_id, key.session_id)
            row = await conn.fetchrow(
                f"""
                SELECT document_id, settings, metadata, saved_seq, last_seq, save_plan,
                       turns_since_save, last_event_at, now() AS db_now
                FROM {fq_table("sessions")} WHERE bank_id = $1 AND session_id = $2 FOR UPDATE
                """,
                *ids,
            )
            if row is None:
                return None
            settings = _settings_of(None, conn.parse_json(row["settings"]))
            saved_seq = int(row["saved_seq"])
            stored = conn.parse_json(row["save_plan"])
            if stored:
                plan = SavePlan.model_validate(stored)
            else:
                last_seq = int(row["last_seq"])
                unsaved = last_seq - saved_seq
                if not settings.document or unsaved <= 0:
                    return None
                idle_at = idle_deadline(row, unsaved)
                if idle_at is not None:
                    return idle_at
                to_seq = saved_seq + min(unsaved, limit)
                # Keep the counter on partial batches so the remaining chunks stay due.
                covered = int(row["turns_since_save"]) if to_seq >= last_seq else 0
                plan = SavePlan(to_seq=to_seq, operation_id=str(uuid.uuid4()), turns_since_save=covered)
                await conn.execute(
                    f"UPDATE {fq_table('sessions')} SET save_plan = $3::jsonb WHERE bank_id = $1 AND session_id = $2",
                    *ids,
                    plan.model_dump_json(),
                )
        metadata = conn.parse_json(row["metadata"]) or {}
    return SaveBatch(plan, row["document_id"], saved_seq, settings, metadata)


async def confirm_save(
    backend: DatabaseBackend, key: SessionKey, plan: SavePlan, target: SaveTarget | None
) -> SaveProgress | None:
    """Advance only the still-current plan. A filtered batch without content needs no receipt."""
    async with acquire_with_retry(backend) as conn:
        async with conn.transaction():
            ids = lit_pair(conn, key.bank_id, key.session_id)
            current = await conn.fetchrow(
                f"""
                SELECT save_plan, last_seq, turns_since_save, settings FROM {fq_table("sessions")}
                WHERE bank_id = $1 AND session_id = $2 FOR UPDATE
                """,
                *ids,
            )
            stored = conn.parse_json(current["save_plan"]) if current else None
            if not stored:
                return None
            stored_plan = SavePlan.model_validate(stored)
            if stored_plan.operation_id != plan.operation_id:
                return None
            if target is not None:
                await require_save_receipt(conn, ids[0], plan.operation_id, target)
            covered = stored_plan.turns_since_save
            remaining = 0 if covered is None else max(0, int(current["turns_since_save"]) - covered)
            await conn.execute(
                f"""
                UPDATE {fq_table("sessions")}
                SET saved_seq = $3, turns_since_save = $4, save_plan = NULL
                WHERE bank_id = $1 AND session_id = $2
                """,
                *ids,
                plan.to_seq,
                remaining,
            )
            left = int(current["last_seq"]) > plan.to_seq
        # The client may change retention settings while the batch is in flight.
        drop = _settings_of(None, conn.parse_json(current["settings"])).drop_saved_turns
    return SaveProgress(turns_left=left, drop_turns=drop)
