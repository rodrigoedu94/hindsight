"""Async operations read queries, parent-child status inspection, and self-healing."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import memory_engine as me

if TYPE_CHECKING:
    from ..extensions.tenant import RequestContext
    from .memory_engine import MemoryEngine


@dataclass(frozen=True, slots=True)
class ListOperationsQuery:
    """Parameters for listing async operations of a bank."""

    bank_id: str
    status: str | None
    task_type: str | None
    limit: int
    offset: int
    exclude_parents: bool
    request_context: "RequestContext"
    knowledge_bank: bool = False


@dataclass(frozen=True, slots=True)
class OperationLookup:
    """Parameters for fetching a single async operation's status."""

    bank_id: str
    operation_id: str
    request_context: "RequestContext"
    include_payload: bool = False
    knowledge_bank: bool = False


@dataclass(frozen=True, slots=True)
class _StatusResponseInput:
    operation_id: str
    api_status: str
    result_metadata: dict[str, Any]
    task_payload: Any
    started_at: Any
    child_operations: list[dict[str, Any]] | None = None


class AsyncOperationsReader:
    """Cohesive coordinator for async_operations read and self-healing queries."""

    __slots__ = ("_engine",)

    def __init__(self, engine: "MemoryEngine") -> None:
        self._engine = engine

    async def list_operations(self, query: ListOperationsQuery) -> dict[str, Any]:
        """List async operations for a bank with optional filtering and pagination."""
        await self._authorize_list(query)
        await self._engine._require_bank_exists(query.bank_id)
        backend = await self._engine._get_backend()

        async with me.acquire_with_retry(backend) as conn:
            where_conditions, params = self._build_list_filters(query)
            where_clause = " AND ".join(where_conditions)
            total_row = await conn.fetchrow(
                f"SELECT COUNT(*) as total FROM {me.fq_table('async_operations')} WHERE {where_clause}",
                *params,
            )
            total = total_row["total"] if total_row else 0
            operations = await self._fetch_operations_page(conn, where_conditions, params, query)
            operation_list = [self._format_list_row(row, conn) for row in operations]
            return {"total": total, "operations": operation_list}

    async def self_heal_parent_status(
        self, conn: Any, op_uuid: uuid.UUID, operation_id: str, correct_status: str
    ) -> str:
        """Atomically reconcile a pending parent operation while preserving concurrent cancellations."""
        me.logger.warning(
            f"Parent operation {operation_id} status out of sync (DB: pending, should be: {correct_status}). Fixing."
        )
        completed_clause = "" if correct_status == "cancelled" else ", completed_at = NOW()"
        healed = await conn.fetchrow(
            f"""
            UPDATE {me.fq_table("async_operations")}
            SET status = $2, updated_at = NOW(){completed_clause}
            WHERE operation_id = $1 AND status = 'pending'
            RETURNING status
            """,
            op_uuid,
            correct_status,
        )
        if healed is not None:
            return healed["status"]
        current_status = await conn.fetchval(
            f"SELECT status FROM {me.fq_table('async_operations')} WHERE operation_id = $1",
            op_uuid,
        )
        return current_status if current_status is not None else "pending"

    async def get_operation_status(self, lookup: OperationLookup) -> dict[str, Any]:
        """Get the status of a specific async operation, including child rollup for parents."""
        await self._engine._authenticate_tenant(lookup.request_context)
        tag_scope = (
            None
            if lookup.knowledge_bank
            else await self._engine._authorize_bank_read(
                lookup.bank_id, me.BankReadOperation.GET_OPERATION_STATUS, lookup.request_context
            )
        )
        include_payload = False if tag_scope else lookup.include_payload
        backend = await self._engine._get_backend()
        op_uuid = uuid.UUID(lookup.operation_id)

        async with me.acquire_with_retry(backend) as conn:
            row = await self._fetch_operation_status_row(conn, op_uuid, lookup.bank_id, include_payload)
            if not row:
                return self._format_not_found_status(lookup.operation_id)
            return await self._build_operation_status_response(conn, row, lookup, include_payload)

    async def _authorize_list(self, query: ListOperationsQuery) -> None:
        await self._engine._authenticate_tenant(query.request_context)
        if self._engine._operation_validator and not query.knowledge_bank:
            ctx = me.BankReadContext(
                bank_id=query.bank_id,
                operation=me.BankReadOperation.LIST_OPERATIONS,
                request_context=query.request_context,
            )
            await self._engine._validate_operation(self._engine._operation_validator.validate_bank_read(ctx))
        if not query.knowledge_bank:
            await self._engine._refuse_bank_wide_if_scoped(
                query.bank_id, query.request_context, "list the bank's operations"
            )

    def _build_list_filters(self, query: ListOperationsQuery) -> tuple[list[str], list[Any]]:
        where_conditions = ["bank_id = $1"]
        params: list[Any] = [query.bank_id]
        if query.status:
            where_conditions.append(f"status = ${len(params) + 1}")
            params.append(query.status)
        if query.task_type:
            where_conditions.append(f"operation_type = ${len(params) + 1}")
            params.append(query.task_type)
        if query.exclude_parents:
            where_conditions.append("NOT (result_metadata::jsonb @> '{\"is_parent\": true}'::jsonb)")
        return where_conditions, params

    async def _fetch_operations_page(
        self, conn: Any, where_conditions: list[str], params: list[Any], query: ListOperationsQuery
    ) -> list[Any]:
        where_clause = " AND ".join(where_conditions)
        if me.is_oracle_conn(conn):
            from .memories.ora import engine_queries as oracle_engine_queries

            op_clauses = oracle_engine_queries.async_operations_list_clauses(
                single_condition=len(where_conditions) == 1
            )
            op_hint, op_order = op_clauses.hint, op_clauses.order_by
        else:
            op_hint, op_order = "", "ao.created_at DESC"
        return await conn.fetch(
            f"""
            SELECT {op_hint}ao.operation_id, ao.operation_type, ao.created_at, ao.updated_at, ao.claimed_at,
                   ao.completed_at, ao.status, ao.error_message, ao.result_metadata, ao.retry_count,
                   ao.next_retry_at
            FROM {me.fq_table("async_operations")} ao
            WHERE {where_clause}
            ORDER BY {op_order}
            LIMIT ${len(params) + 1} OFFSET ${len(params) + 2}
            """,
            *params,
            query.limit,
            query.offset,
        )

    def _format_list_row(self, row: Any, conn: Any) -> dict[str, Any]:
        result_metadata = conn.parse_json(row["result_metadata"]) or {}
        next_retry_at = row["next_retry_at"]
        return {
            "id": str(row["operation_id"]),
            "task_type": row["operation_type"],
            "operation_id": str(row["operation_id"]),
            "operation_type": row["operation_type"],
            "items_count": result_metadata.get("items_count", 0),
            "document_id": result_metadata.get("document_id"),
            "filename": result_metadata.get("original_filename"),
            "mental_model_id": result_metadata.get("mental_model_id"),
            "details": me._operation_details(row["operation_type"], result_metadata),
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
            "started_at": row["claimed_at"].isoformat() if row["claimed_at"] else None,
            "completed_at": row["completed_at"].isoformat() if row["completed_at"] else None,
            "status": row["status"],
            "error_message": row["error_message"],
            "retry_count": row["retry_count"] or 0,
            "next_retry_at": next_retry_at.isoformat() if next_retry_at else None,
            "progress": result_metadata.get("progress"),
        }

    async def _fetch_operation_status_row(
        self, conn: Any, op_uuid: uuid.UUID, bank_id: str, include_payload: bool
    ) -> Any:
        payload_column = ", task_payload" if include_payload else ""
        return await conn.fetchrow(
            f"""
            SELECT operation_id, operation_type, created_at, updated_at, claimed_at, completed_at, status,
                   error_message, result_metadata, retry_count, next_retry_at{payload_column}
            FROM {me.fq_table("async_operations")}
            WHERE operation_id = $1 AND bank_id = $2
            """,
            op_uuid,
            me.OracleLiteralStr(bank_id),
        )

    async def _build_operation_status_response(
        self, conn: Any, row: Any, lookup: OperationLookup, include_payload: bool
    ) -> dict[str, Any]:
        from .operation_metadata import is_parent_operation_row, summarize_child_statuses

        result_metadata = conn.parse_json(row["result_metadata"]) or {}
        raw_tp = row["task_payload"] if include_payload else None
        task_payload = conn.parse_json(raw_tp) if include_payload else None
        api_status = row["status"]

        if not is_parent_operation_row(row["operation_type"], result_metadata):
            return self._format_operation_status(
                row,
                _StatusResponseInput(
                    operation_id=lookup.operation_id,
                    api_status=api_status,
                    result_metadata=result_metadata,
                    task_payload=task_payload,
                    started_at=row["claimed_at"],
                ),
            )

        child_rows = await conn.fetch(
            f"""
            SELECT operation_id, status, error_message, result_metadata, claimed_at
            FROM {me.fq_table("async_operations")}
            WHERE bank_id = $1
            AND result_metadata::jsonb @> $2::jsonb
            ORDER BY CAST(result_metadata->>'sub_batch_index' AS INTEGER)
            """,
            me.OracleLiteralStr(lookup.bank_id),
            json.dumps({"parent_operation_id": lookup.operation_id}),
        )
        child_statuses, correct_status = summarize_child_statuses(child_rows, conn.parse_json, result_metadata)
        started_at = min((c["claimed_at"] for c in child_rows if c["claimed_at"]), default=None)
        if correct_status is not None and api_status == "pending":
            api_status = await self._engine._self_heal_parent_operation_status(
                conn, uuid.UUID(lookup.operation_id), lookup.operation_id, correct_status
            )
        return self._format_operation_status(
            row,
            _StatusResponseInput(
                operation_id=lookup.operation_id,
                api_status=api_status,
                result_metadata=result_metadata,
                task_payload=task_payload,
                started_at=started_at,
                child_operations=child_statuses,
            ),
        )

    def _format_operation_status(self, row: Any, info: _StatusResponseInput) -> dict[str, Any]:
        response: dict[str, Any] = {
            "operation_id": info.operation_id,
            "status": info.api_status,
            "operation_type": row["operation_type"],
            "id": info.operation_id,
            "task_type": row["operation_type"],
            "mental_model_id": info.result_metadata.get("mental_model_id"),
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
            "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
            "started_at": info.started_at.isoformat() if info.started_at else None,
            "completed_at": row["completed_at"].isoformat() if row["completed_at"] else None,
            "error_message": row["error_message"],
            "retry_count": row["retry_count"] or 0,
            "next_retry_at": row["next_retry_at"].isoformat() if row["next_retry_at"] else None,
            "progress": info.result_metadata.get("progress"),
            "details": me._operation_details(row["operation_type"], info.result_metadata),
            "result_metadata": info.result_metadata,
        }
        if info.child_operations is not None:
            response["child_operations"] = info.child_operations
        response["task_payload"] = info.task_payload
        return response

    def _format_not_found_status(self, operation_id: str) -> dict[str, Any]:
        return {
            "operation_id": operation_id,
            "status": "not_found",
            "operation_type": None,
            "id": operation_id,
            "task_type": None,
            "created_at": None,
            "updated_at": None,
            "completed_at": None,
            "error_message": None,
        }
