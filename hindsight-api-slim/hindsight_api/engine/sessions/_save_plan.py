"""Persist a session's save intent and acknowledge delivery in separate short transactions."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from ..db.base import DatabaseBackend
from ..db_utils import acquire_with_retry
from ..schema import fq_table
from ._messages import _settings_of
from ._store import SessionKey
from .models import SessionSettings
from .saving import SaveTarget, lit_pair, require_save_receipt


class SavePlan(BaseModel):
    """A save in flight: the last turn it covers and the retain operation it submits."""

    to_seq: int
    operation_id: str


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
                unsaved = int(row["last_seq"]) - saved_seq
                if not settings.document or unsaved <= 0:
                    return None
                idle_at = idle_deadline(row, unsaved)
                if idle_at is not None:
                    return idle_at
                plan = SavePlan(to_seq=saved_seq + min(unsaved, limit), operation_id=str(uuid.uuid4()))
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
                SELECT save_plan, last_seq, settings FROM {fq_table("sessions")}
                WHERE bank_id = $1 AND session_id = $2 FOR UPDATE
                """,
                *ids,
            )
            stored = conn.parse_json(current["save_plan"]) if current else None
            if not stored or SavePlan.model_validate(stored).operation_id != plan.operation_id:
                return None
            if target is not None:
                await require_save_receipt(conn, ids[0], plan.operation_id, target)
            await conn.execute(
                f"""
                UPDATE {fq_table("sessions")}
                SET saved_seq = $3, turns_since_save = 0, save_plan = NULL
                WHERE bank_id = $1 AND session_id = $2
                """,
                *ids,
                plan.to_seq,
            )
            left = int(current["last_seq"]) > plan.to_seq
        # The client may change retention settings while the batch is in flight.
        drop = _settings_of(None, conn.parse_json(current["settings"])).drop_saved_turns
    return SaveProgress(turns_left=left, drop_turns=drop)
