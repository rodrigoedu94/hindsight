"""Async operations lifecycle mutations (cancel, retry, delete) and parent rollup."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import memory_engine as me
from .operation_metadata import RetainOutcomeAggregate, batch_is_terminal

if TYPE_CHECKING:
    from ..extensions.tenant import RequestContext
    from .memory_engine import MemoryEngine


_RETRYABLE_CHILD_STATUS_SQL = "(status IN ('failed', 'cancelled') OR (status = 'pending' AND next_retry_at > NOW()))"


@dataclass(frozen=True, slots=True)
class OperationMutation:
    """Parameters for cancelling, retrying, or deleting an async operation."""

    bank_id: str
    operation_id: str
    request_context: "RequestContext"
    knowledge_bank: bool = False


class AsyncOperationsLifecycle:
    """Cohesive coordinator for cancel, retry, delete, and parent rollup transitions."""

    __slots__ = ("_engine",)

    def __init__(self, engine: "MemoryEngine") -> None:
        self._engine = engine

    async def cancel_operation(self, mutation: OperationMutation) -> dict[str, Any]:
        """Cancel a pending or in-flight async operation and roll up its parent if applicable."""
        cancel_schema = await self._authorize_bank_write(
            mutation, me.BankWriteOperation.CANCEL_OPERATION, "cancel the bank's operations"
        )
        backend = await self._engine._get_backend()
        op_uuid = uuid.UUID(mutation.operation_id)

        async with me.acquire_with_retry(backend) as conn:
            claimed_worker_id, claimed_at = await self._execute_cancel_update(conn, op_uuid, mutation)
            await self._rollup_parent_best_effort(conn, mutation.operation_id)

        self._notify_active_canceller(mutation.operation_id, cancel_schema, claimed_worker_id, claimed_at)
        return {
            "success": True,
            "message": f"Operation {mutation.operation_id} cancelled",
            "operation_id": mutation.operation_id,
            "bank_id": mutation.bank_id,
        }

    async def retry_operation(self, mutation: OperationMutation) -> dict[str, Any]:
        """Re-queue a failed or cancelled async operation, or run a deferred one now."""
        await self._authorize_bank_write(mutation, me.BankWriteOperation.RETRY_OPERATION, "retry the bank's operations")
        if self._engine._is_operation_active is not None and self._engine._is_operation_active(
            mutation.operation_id, me._current_schema.get()
        ):
            raise me.OperationValidationError(
                f"Operation {mutation.operation_id} is still unwinding from cancellation; retry once it settles",
                409,
            )

        backend = await self._engine._get_backend()
        op_uuid = uuid.UUID(mutation.operation_id)
        lit_bank_id = me.OracleLiteralStr(mutation.bank_id)

        async with me.acquire_with_retry(backend) as conn:
            updated = await self._retry_single_operation(conn, op_uuid, lit_bank_id)
            if updated is None:
                return await self._handle_retry_miss(conn, op_uuid, mutation)
            return self._retry_queued_response(mutation.operation_id)

    async def delete_operation(self, mutation: OperationMutation) -> dict[str, Any]:
        """Delete a terminal (failed/cancelled/completed) async operation row."""
        await self._authorize_bank_write(
            mutation, me.BankWriteOperation.DELETE_OPERATION, "delete the bank's operations"
        )
        backend = await self._engine._get_backend()
        op_uuid = uuid.UUID(mutation.operation_id)
        lit_bank_id = me.OracleLiteralStr(mutation.bank_id)

        async with me.acquire_with_retry(backend) as conn:
            deleted = await self._execute_delete_operation(conn, op_uuid, lit_bank_id, mutation)

        await self._cleanup_deleted_operation_artifacts(deleted, mutation.request_context)
        return {
            "success": True,
            "message": f"Operation {mutation.operation_id} deleted",
            "operation_id": mutation.operation_id,
        }

    async def maybe_update_parent_operation(self, child_operation_id: str, conn: Any) -> None:
        """Check if this is a child operation and update parent status if all siblings are done."""
        try:
            await self._rollup_parent_for_child(child_operation_id, conn)
        except Exception as e:
            me.logger.error(f"Failed to update parent operation for child {child_operation_id}: {e}")
            raise

    async def _rollup_parent_for_child(self, child_operation_id: str, conn: Any) -> None:
        parent_ref = await self._load_parent_reference(conn, child_operation_id)
        if parent_ref is None:
            return
        parent_operation_id, lit_bank_id = parent_ref
        parent = await self._lock_non_cancelled_parent(conn, parent_operation_id, lit_bank_id)
        if not parent:
            return
        siblings = await self._fetch_parent_siblings(conn, parent_operation_id, lit_bank_id)
        if not batch_is_terminal(siblings, parent.get("result_metadata")):
            return
        new_status = await self._apply_parent_terminal_status(conn, parent_operation_id, siblings)
        if new_status is not None:
            me.logger.info(
                f"Updated parent operation {parent_operation_id} to status '{new_status}' (all children done)"
            )

    async def _load_parent_reference(self, conn: Any, child_operation_id: str) -> tuple[str, Any] | None:
        row = await conn.fetchrow(
            f"SELECT result_metadata, bank_id FROM {me.fq_table('async_operations')} WHERE operation_id = $1",
            uuid.UUID(child_operation_id),
        )
        if not row:
            return None
        result_metadata = conn.parse_json(row["result_metadata"]) or {}
        parent_operation_id = result_metadata.get("parent_operation_id")
        if not parent_operation_id:
            return None
        return parent_operation_id, me.OracleLiteralStr(row["bank_id"])

    async def _fetch_parent_siblings(self, conn: Any, parent_operation_id: str, lit_bank_id: Any) -> list[Any]:
        return await conn.fetch(
            f"""
            SELECT status, error_message, result_metadata
            FROM {me.fq_table("async_operations")}
            WHERE bank_id = $1
            AND result_metadata::jsonb @> $2::jsonb
            """,
            lit_bank_id,
            json.dumps({"parent_operation_id": parent_operation_id}),
        )

    async def _authorize_bank_write(self, mutation: OperationMutation, operation: Any, scope_action: str) -> str | None:
        await self._engine._authenticate_tenant(mutation.request_context)
        schema = me._current_schema.get()
        if self._engine._operation_validator and not mutation.knowledge_bank:
            ctx = me.BankWriteContext(
                bank_id=mutation.bank_id, operation=operation, request_context=mutation.request_context
            )
            await self._engine._validate_operation(self._engine._operation_validator.validate_bank_write(ctx))
        if not mutation.knowledge_bank:
            await self._engine._refuse_bank_wide_if_scoped(mutation.bank_id, mutation.request_context, scope_action)
        return schema

    async def _execute_cancel_update(
        self, conn: Any, op_uuid: uuid.UUID, mutation: OperationMutation
    ) -> tuple[str | None, Any]:
        result = await conn.fetchrow(
            f"SELECT bank_id, status FROM {me.fq_table('async_operations')} WHERE operation_id = $1 AND bank_id = $2",
            op_uuid,
            me.OracleLiteralStr(mutation.bank_id),
        )
        if not result:
            raise ValueError(f"Operation {mutation.operation_id} not found for bank {mutation.bank_id}")
        if result["status"] not in ("pending", "processing"):
            raise me.OperationValidationError(
                f"Operation {mutation.operation_id} cannot be cancelled: status is '{result['status']}', "
                "only 'pending' and 'processing' operations can be cancelled",
                409,
            )

        updated = await conn.fetchrow(
            f"UPDATE {me.fq_table('async_operations')} SET status = 'cancelled', updated_at = now() "
            f"WHERE operation_id = $1 AND status IN ('pending', 'processing') "
            f"RETURNING status, worker_id, claimed_at",
            op_uuid,
        )
        if updated is None:
            raise me.OperationValidationError(
                f"Operation {mutation.operation_id} cannot be cancelled: it reached a terminal state concurrently",
                409,
            )
        return updated.get("worker_id"), updated.get("claimed_at")

    async def _rollup_parent_best_effort(self, conn: Any, operation_id: str) -> None:
        try:
            async with conn.transaction():
                await self._engine._maybe_update_parent_operation(operation_id, conn)
        except Exception as e:
            me.logger.warning(f"Failed to roll cancellation of {operation_id} up to its parent: {e}")

    def _notify_active_canceller(
        self, operation_id: str, cancel_schema: str | None, claimed_worker_id: str | None, claimed_at: Any
    ) -> None:
        if claimed_worker_id is None or self._engine._active_operation_canceller is None:
            return
        try:
            self._engine._active_operation_canceller(
                operation_id,
                cancel_schema,
                expected_worker_id=claimed_worker_id,
                expected_claimed_at=claimed_at,
            )
        except Exception as e:
            me.logger.debug(f"In-flight operation cancellation hook failed for {operation_id}: {e}")

    async def _retry_single_operation(self, conn: Any, op_uuid: uuid.UUID, lit_bank_id: Any) -> Any:
        return await conn.fetchrow(
            f"""
            UPDATE {me.fq_table("async_operations")}
            SET status = 'pending',
                error_message = NULL,
                completed_at = NULL,
                next_retry_at = NULL,
                worker_id = NULL,
                claimed_at = NULL,
                retry_count = 0,
                updated_at = NOW()
            WHERE operation_id = $1
              AND bank_id = $2
              AND (
                  status IN ('failed', 'cancelled')
                  OR (status = 'pending' AND next_retry_at > NOW())
              )
              AND task_payload IS NOT NULL
            RETURNING operation_id
            """,
            op_uuid,
            lit_bank_id,
        )

    async def _handle_retry_miss(self, conn: Any, op_uuid: uuid.UUID, mutation: OperationMutation) -> dict[str, Any]:
        lit_bank_id = me.OracleLiteralStr(mutation.bank_id)
        row = await conn.fetchrow(
            f"SELECT status, operation_type, task_payload FROM {me.fq_table('async_operations')} "
            f"WHERE operation_id = $1 AND bank_id = $2",
            op_uuid,
            lit_bank_id,
        )
        if not row:
            raise ValueError(f"Operation {mutation.operation_id} not found for bank {mutation.bank_id}")
        if row["operation_type"] == "batch_retain" and row["task_payload"] is None:
            return await self._retry_parent_batch_operation(conn, op_uuid, mutation.operation_id, lit_bank_id)
        if row["task_payload"] is None:
            raise me.OperationValidationError(
                f"Operation {mutation.operation_id} has no task to re-run (restored operations keep their "
                f"record only). Resubmit the work to run it again.",
                409,
            )
        raise me.OperationValidationError(
            f"Operation {mutation.operation_id} cannot be retried: status is '{row['status']}', "
            f"expected 'failed', 'cancelled' or deferred",
            409,
        )

    async def _retry_parent_batch_operation(
        self, conn: Any, op_uuid: uuid.UUID, operation_id: str, lit_bank_id: Any
    ) -> dict[str, Any]:
        child_filter = json.dumps({"parent_operation_id": operation_id})
        async with conn.transaction():
            locked_children = await self._lock_incomplete_batch_children(conn, lit_bank_id, child_filter)
            self._ensure_no_active_retryable_children(locked_children)
            await self._requeue_retryable_batch_children(conn, lit_bank_id, child_filter)
            revived = await self._revive_parent_batch_row(conn, op_uuid, lit_bank_id, child_filter)
            if revived is None:
                raise me.OperationValidationError(
                    f"Operation {operation_id} is a batch_retain parent with no incomplete sub-batches "
                    f"to retry (its children have all completed, or it has none). Resubmit the source "
                    f"documents to re-ingest them, then delete this record via "
                    f"DELETE /operations/{operation_id}/delete.",
                    409,
                )
        return self._retry_queued_response(operation_id)

    async def _lock_incomplete_batch_children(self, conn: Any, lit_bank_id: Any, child_filter: str) -> list[Any]:
        # Lock children before touching the parent to match worker completion's child -> parent lock order.
        return await conn.fetch(
            f"""
            SELECT operation_id,
                   CASE
                       WHEN {_RETRYABLE_CHILD_STATUS_SQL} THEN 1
                       ELSE 0
                   END AS retryable
            FROM {me.fq_table("async_operations")}
            WHERE bank_id = $1
              AND result_metadata::jsonb @> $2::jsonb
              AND task_payload IS NOT NULL
              AND status <> 'completed'
            ORDER BY operation_id
            FOR UPDATE
            """,
            lit_bank_id,
            child_filter,
        )

    def _ensure_no_active_retryable_children(self, children: list[Any]) -> None:
        if self._engine._is_operation_active is None:
            return
        schema = me._current_schema.get()
        for child in children:
            if not child["retryable"]:
                continue
            child_id = str(child["operation_id"])
            if self._engine._is_operation_active(child_id, schema):
                raise me.OperationValidationError(
                    f"Operation {child_id} is still unwinding from cancellation; retry once it settles",
                    409,
                )

    async def _requeue_retryable_batch_children(self, conn: Any, lit_bank_id: Any, child_filter: str) -> None:
        await conn.execute(
            f"""
            UPDATE {me.fq_table("async_operations")}
            SET status = 'pending',
                error_message = NULL,
                completed_at = NULL,
                next_retry_at = NULL,
                worker_id = NULL,
                claimed_at = NULL,
                retry_count = 0,
                updated_at = NOW()
            WHERE bank_id = $1
              AND result_metadata::jsonb @> $2::jsonb
              AND task_payload IS NOT NULL
              AND {_RETRYABLE_CHILD_STATUS_SQL}
            """,
            lit_bank_id,
            child_filter,
        )

    async def _revive_parent_batch_row(self, conn: Any, op_uuid: uuid.UUID, lit_bank_id: Any, child_filter: str) -> Any:
        table = me.fq_table("async_operations")
        return await conn.fetchrow(
            f"""
            UPDATE {table}
            SET status = 'pending',
                error_message = NULL,
                completed_at = NULL,
                next_retry_at = NULL,
                worker_id = NULL,
                claimed_at = NULL,
                retry_count = 0,
                updated_at = NOW()
            WHERE operation_id = $1
              AND bank_id = $2
              AND status <> 'completed'
              AND EXISTS (
                  SELECT 1 FROM {table} child
                  WHERE child.bank_id = $2
                    AND child.result_metadata::jsonb @> $3::jsonb
                    AND child.status <> 'completed'
                    AND child.task_payload IS NOT NULL
              )
            RETURNING operation_id
            """,
            op_uuid,
            lit_bank_id,
            child_filter,
        )

    def _retry_queued_response(self, operation_id: str) -> dict[str, Any]:
        return {
            "success": True,
            "message": f"Operation {operation_id} queued for retry",
            "operation_id": operation_id,
        }

    def _open_save_plan_exists_sql(self) -> str:
        return f"""EXISTS (
            SELECT 1
            FROM {me.fq_table("sessions")} s
            WHERE s.bank_id = op.bank_id
              AND s.save_plan IS NOT NULL
              AND (
                  LOWER(s.save_plan->>'operation_id') = $3
                  OR LOWER(s.save_plan->>'operation_id') = LOWER(op.result_metadata->>'parent_operation_id')
              )
        )"""

    async def _execute_delete_operation(
        self, conn: Any, op_uuid: uuid.UUID, lit_bank_id: Any, mutation: OperationMutation
    ) -> Any:
        lit_op_id = me.OracleLiteralStr(str(op_uuid))
        open_plan_exists = self._open_save_plan_exists_sql()
        deleted = await conn.fetchrow(
            f"""DELETE FROM {me.fq_table("async_operations")} op
                WHERE op.operation_id = $1 AND op.bank_id = $2
                  AND op.status IN ('failed', 'cancelled', 'completed')
                  AND NOT {open_plan_exists}
                RETURNING operation_id, operation_type, status, result_metadata, task_payload""",
            op_uuid,
            lit_bank_id,
            lit_op_id,
        )
        if deleted:
            return deleted
        row = await conn.fetchrow(
            f"""SELECT op.status,
                       CASE WHEN {open_plan_exists} THEN 1 ELSE 0 END AS in_save_plan
                FROM {me.fq_table("async_operations")} op
                WHERE op.operation_id = $1 AND op.bank_id = $2""",
            op_uuid,
            lit_bank_id,
            lit_op_id,
        )
        self._raise_delete_conflict(mutation, row)

    @staticmethod
    def _raise_delete_conflict(mutation: OperationMutation, row: Any) -> None:
        if not row:
            raise ValueError(f"Operation {mutation.operation_id} not found for bank {mutation.bank_id}")
        if row["status"] not in ("failed", "cancelled", "completed"):
            raise me.OperationValidationError(
                f"Operation {mutation.operation_id} cannot be deleted: status is '{row['status']}', "
                f"expected 'failed', 'cancelled' or 'completed'",
                409,
            )
        if row.get("in_save_plan"):
            raise me.OperationValidationError(
                f"Operation {mutation.operation_id} cannot be deleted while referenced by an open session save plan",
                409,
            )
        raise me.OperationValidationError(
            f"Operation {mutation.operation_id} could not be deleted because its state changed concurrently",
            409,
        )

    async def _cleanup_deleted_operation_artifacts(self, deleted: Any, request_context: "RequestContext") -> None:
        await self._engine._delete_operation_export_archive(deleted.get("result_metadata"))
        op_type = deleted.get("operation_type")
        op_status = deleted.get("status")
        if op_type in ("import_documents", "import_bank") and op_status in ("cancelled", "failed"):
            await self._engine._delete_operation_import_archive(deleted.get("task_payload"))
        if op_type in ("import_bank", "clone_bank") and op_status in ("cancelled", "failed"):
            meta = me._parse_json_dict(deleted.get("result_metadata"))
            restored_bank_id = meta.get("restored_bank_id")
            restored_internal_id = meta.get("restored_bank_internal_id")
            if restored_bank_id and restored_internal_id:
                await self._engine._cleanup_partial_restored_bank(
                    restored_bank_id, str(restored_internal_id), request_context, None
                )

    async def _lock_non_cancelled_parent(self, conn: Any, parent_operation_id: str, lit_bank_id: Any) -> Any:
        return await conn.fetchrow(
            f"""
            SELECT operation_id, result_metadata
            FROM {me.fq_table("async_operations")}
            WHERE operation_id = $1 AND bank_id = $2 AND status <> 'cancelled'
            FOR UPDATE
            """,
            uuid.UUID(parent_operation_id),
            lit_bank_id,
        )

    async def _apply_parent_terminal_status(
        self, conn: Any, parent_operation_id: str, siblings: list[Any]
    ) -> str | None:
        parent_uuid = uuid.UUID(parent_operation_id)
        statuses = {sib["status"] for sib in siblings}
        if "failed" in statuses:
            return await self._mark_parent_failed(conn, parent_uuid, siblings)
        if "cancelled" in statuses:
            return await self._mark_parent_cancelled(conn, parent_uuid)
        if statuses == {"completed"}:
            return await self._mark_parent_completed(conn, parent_uuid, siblings)
        return None

    async def _mark_parent_failed(self, conn: Any, parent_uuid: uuid.UUID, siblings: list[Any]) -> str:
        from hindsight_api.worker.poller import _summarise_child_error_messages

        await conn.execute(
            f"""
            UPDATE {me.fq_table("async_operations")}
            SET status = $2, error_message = $3, updated_at = NOW()
            WHERE operation_id = $1
            """,
            parent_uuid,
            "failed",
            _summarise_child_error_messages(siblings),
        )
        return "failed"

    async def _mark_parent_cancelled(self, conn: Any, parent_uuid: uuid.UUID) -> str:
        await conn.execute(
            f"""
            UPDATE {me.fq_table("async_operations")}
            SET status = $2, updated_at = NOW()
            WHERE operation_id = $1
            """,
            parent_uuid,
            "cancelled",
        )
        return "cancelled"

    async def _mark_parent_completed(self, conn: Any, parent_uuid: uuid.UUID, siblings: list[Any]) -> str:
        outcome_aggregate = RetainOutcomeAggregate()
        for sibling in siblings:
            sibling_metadata = conn.parse_json(sibling["result_metadata"]) or {}
            outcome_aggregate.add_metadata(sibling_metadata)
        await conn.execute(
            f"""
            UPDATE {me.fq_table("async_operations")}
            SET status = $2,
                result_metadata = COALESCE(result_metadata, '{{}}'::jsonb) || $3::jsonb,
                updated_at = NOW(),
                completed_at = NOW()
            WHERE operation_id = $1
            """,
            parent_uuid,
            "completed",
            json.dumps(outcome_aggregate.to_outcome_metadata().to_dict()),
        )
        return "completed"
