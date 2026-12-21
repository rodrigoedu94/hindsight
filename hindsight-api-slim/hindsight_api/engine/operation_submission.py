"""Atomic async operation submission and deduplication coordinator."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import memory_engine as me

if TYPE_CHECKING:
    from .memory_engine import MemoryEngine


@dataclass(frozen=True, slots=True)
class AsyncOperationSubmission:
    """Parameters for inserting and queuing an async operation."""

    bank_id: str
    operation_type: str
    task_type: str
    task_payload: dict[str, Any]
    result_metadata: dict[str, Any] | None = None
    dedupe_by_bank: bool = False
    dedupe_by_bank_includes_processing: bool = False
    dedupe_excludes_operation_id: str | None = None
    dedupe_in_flight_payload_key: str | None = None
    dedupe_in_flight_includes_processing: bool = True
    serialization_key: str | None = None


@dataclass(frozen=True, slots=True)
class _QueuedTask:
    """The generated database key remains independent of keys in the task payload."""

    operation_id: uuid.UUID
    payload: dict[str, Any]


class AsyncOperationSubmitter:
    """Handles bank-serialized dedupe checks, row insertion, and task backend handoff."""

    __slots__ = ("_engine",)

    def __init__(self, engine: "MemoryEngine") -> None:
        self._engine = engine

    async def submit(self, req: AsyncOperationSubmission) -> dict[str, Any]:
        """Insert a pending async_operations row (with optional dedupe) and notify the backend."""
        backend = await self._engine._get_backend()
        operation_id = uuid.uuid4()
        full_payload = {
            "type": req.task_type,
            "operation_id": str(operation_id),
            "bank_id": req.bank_id,
            **req.task_payload,
        }

        async with me.acquire_with_retry(backend) as conn:
            async with conn.transaction():
                deduped = await self._insert_or_dedupe_in_tx(conn, req, _QueuedTask(operation_id, full_payload))
                if deduped is not None:
                    return deduped

        await self._engine._task_backend.submit_task(full_payload)
        me.logger.info(f"{req.operation_type} task queued for bank_id={req.bank_id}, operation_id={operation_id}")
        return {"operation_id": str(operation_id)}

    async def _insert_or_dedupe_in_tx(
        self, conn: Any, req: AsyncOperationSubmission, task: _QueuedTask
    ) -> dict[str, Any] | None:
        serialize = req.dedupe_by_bank or req.dedupe_in_flight_payload_key is not None
        bank_param = await self._verify_or_lock_bank(conn, req.bank_id, serialize)

        deduped = await self._find_duplicate(conn, bank_param, req, task.payload)
        if deduped is not None:
            return deduped

        await self._insert_operation_row(conn, bank_param, req, task)
        return None

    async def _find_duplicate(
        self, conn: Any, bank_param: Any, req: AsyncOperationSubmission, full_payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        if req.dedupe_by_bank:
            deduped = await self._dedupe_by_bank(conn, bank_param, req, full_payload)
            if deduped is not None:
                return deduped
        if req.dedupe_in_flight_payload_key is not None:
            return await self._dedupe_by_payload_key(conn, bank_param, req)
        return None

    async def _verify_or_lock_bank(self, conn: Any, bank_id: str, serialize: bool) -> Any:
        bank_param = me.text_param(conn, bank_id)
        lock_clause = " FOR NO KEY UPDATE" if serialize else ""
        bank_exists = await conn.fetchval(
            f"SELECT 1 FROM {me.fq_table('banks')} WHERE bank_id = $1{lock_clause}",
            bank_param,
        )
        if bank_exists is None:
            raise me.OperationValidationError(f"Bank '{bank_id}' not found", status_code=404)
        return bank_param

    async def _dedupe_by_bank(
        self, conn: Any, bank_param: Any, req: AsyncOperationSubmission, full_payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        status_filter = (
            "status IN ('pending', 'processing')" if req.dedupe_by_bank_includes_processing else "status = 'pending'"
        )
        pending = await conn.fetch(
            f"""
            SELECT operation_id, task_payload, status FROM {me.fq_table("async_operations")}
            WHERE bank_id = $1 AND operation_type = $2 AND {status_filter}
              AND task_payload IS NOT NULL
            """,
            bank_param,
            req.operation_type,
        )
        for row in pending:
            if req.dedupe_excludes_operation_id is not None and str(row["operation_id"]) == str(
                req.dedupe_excludes_operation_id
            ):
                continue
            row_payload = row["task_payload"]
            row_dict = json.loads(row_payload) if isinstance(row_payload, str) else (row_payload or {})
            if row_dict.get("observation_scopes") is None:
                await self._merge_pending_refresh_tags(
                    conn, row["operation_id"], row_dict, full_payload.get("pending_refresh_tags")
                )
                me.logger.debug(
                    f"{req.operation_type} task already {row['status']} for bank_id={req.bank_id}, "
                    f"skipping duplicate (existing operation_id={row['operation_id']})"
                )
                return {"operation_id": str(row["operation_id"]), "deduplicated": True}
        return None

    async def _merge_pending_refresh_tags(
        self, conn: Any, operation_id: Any, row_dict: dict[str, Any], incoming_tags: Any
    ) -> None:
        if not incoming_tags:
            return
        existing_tags = row_dict.get("pending_refresh_tags") or []
        merged_tags = sorted(set(existing_tags) | set(incoming_tags))
        if merged_tags == existing_tags:
            return
        row_dict["pending_refresh_tags"] = merged_tags
        await conn.execute(
            f"""
            UPDATE {me.fq_table("async_operations")}
            SET task_payload = $1::jsonb, updated_at = now()
            WHERE operation_id = $2
            """,
            json.dumps(row_dict, default=me._json_default),
            operation_id,
        )

    async def _dedupe_by_payload_key(
        self, conn: Any, bank_param: Any, req: AsyncOperationSubmission
    ) -> dict[str, Any] | None:
        payload_key = req.dedupe_in_flight_payload_key
        assert payload_key is not None
        if not payload_key.isidentifier():
            raise ValueError(f"dedupe_in_flight_payload_key must be an identifier: {payload_key!r}")
        status_filter = (
            "status IN ('pending', 'processing')" if req.dedupe_in_flight_includes_processing else "status = 'pending'"
        )
        subject = req.task_payload.get(payload_key)
        subject_param = me.text_param(conn, subject) if isinstance(subject, str) else subject
        existing_id = await conn.fetchval(
            f"""
            SELECT operation_id FROM {me.fq_table("async_operations")}
            WHERE bank_id = $1 AND operation_type = $2
              AND {status_filter}
              AND task_payload->>'{payload_key}' = $3
            ORDER BY created_at
            LIMIT 1
            """,
            bank_param,
            req.operation_type,
            subject_param,
        )
        if existing_id is None:
            return None
        me.logger.debug(
            f"{req.operation_type} task already in flight for bank_id={req.bank_id} "
            f"{payload_key}={subject}, skipping duplicate (existing operation_id={existing_id})"
        )
        return {"operation_id": str(existing_id), "deduplicated": True}

    async def _insert_operation_row(
        self, conn: Any, bank_param: Any, req: AsyncOperationSubmission, task: _QueuedTask
    ) -> None:
        await conn.execute(
            f"""
            INSERT INTO {me.fq_table("async_operations")}
                (operation_id, bank_id, operation_type, result_metadata, status,
                 task_payload, serialization_key)
            VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7)
            """,
            task.operation_id,
            bank_param,
            req.operation_type,
            json.dumps(req.result_metadata or {}, default=me._json_default),
            "pending",
            json.dumps(task.payload, default=me._json_default),
            me.text_param(conn, req.serialization_key),
        )
