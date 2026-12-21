"""Exercise task identity on the actual queue and both submission paths."""

import uuid
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.task_backend import BrokerTaskBackend, SyncTaskBackend
from tests.session_regression_helpers import temp_bank

pytestmark = [pytest.mark.asyncio, pytest.mark.memory_backend_incompatible]


async def _read_task(backend, operation_id):
    async with backend.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT status, task_payload FROM async_operations WHERE operation_id=$1", operation_id
        )
        return row["status"], conn.parse_json(row["task_payload"])


@pytest.mark.parametrize("mode", ["sync", "broker"])
async def test_submission_keeps_persisted_and_dispatched_identity_in_sync(memory, request_context, monkeypatch, mode):
    backend = await memory._get_backend()
    sync = SyncTaskBackend()
    sync.set_executor(memory.execute_task)
    queue = sync if mode == "sync" else BrokerTaskBackend(pool_getter=lambda: backend)
    monkeypatch.setattr(memory, "_task_backend", queue)
    monkeypatch.setattr(memory, "_handle_graph_maintenance", AsyncMock())
    monkeypatch.setattr(memory, "_handle_consolidation", AsyncMock())
    async with temp_bank(memory, request_context) as bank:
        await bank.set_document_text(True)
        parent = uuid.uuid4()
        async with backend.acquire() as conn:
            await conn.execute(
                "INSERT INTO async_operations (operation_id,bank_id,operation_type,status) "
                "VALUES ($1,$2,'batch_retain','pending')",
                parent,
                bank.bank_id,
            )
        incoming = {"operation_id": str(parent), "type": "consolidation", "bank_id": "other", "reason": "synthetic"}
        result = await memory._submit_async_operation(
            bank.bank_id, "graph_maintenance", "graph_maintenance", dict(incoming)
        )
        created = uuid.UUID(result["operation_id"])
        assert created != parent
        assert await _read_task(backend, parent) == ("pending", None)
        status, stored = await _read_task(backend, created)
        assert stored == {
            "operation_id": str(created),
            "type": "graph_maintenance",
            "bank_id": bank.bank_id,
            "reason": "synthetic",
        }
        assert status == ("completed" if mode == "sync" else "pending")
        memory._handle_consolidation.assert_not_awaited()
        if mode == "sync":
            memory._handle_graph_maintenance.assert_awaited_once_with(stored)
        else:
            memory._handle_graph_maintenance.assert_not_awaited()
