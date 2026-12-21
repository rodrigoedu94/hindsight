"""Discriminating unit tests pinning behavioral equivalence of extracted async operations modules."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hindsight_api.engine import memory_engine
from hindsight_api.engine.bank_life import BankDeletedError
from hindsight_api.engine.db.oracle import OracleLiteralStr
from hindsight_api.engine.llm_interface import ProviderRateLimitResetError
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.extensions.operation_validator import (
    BankReadOperation,
    OperationValidationError,
)
from hindsight_api.extensions.tenant import RequestContext
from hindsight_api.worker.exceptions import DeferOperation, RetryTaskAt


class _FakeConn:
    def __init__(self, *, backend_type: str = "postgresql") -> None:
        self.backend_type = backend_type
        self.fetchrow_results: list = []
        self.fetch_results: list = []
        self.fetchval_results: list = []
        self.calls: list[tuple[str, str, tuple]] = []
        self.in_tx = False
        self.tx_count = 0

    def parse_json(self, value):
        if isinstance(value, str):
            return json.loads(value)
        return value

    @asynccontextmanager
    async def transaction(self):
        self.in_tx = True
        self.tx_count += 1
        try:
            yield self
        finally:
            self.in_tx = False

    async def fetchrow(self, query: str, *args):
        self.calls.append(("fetchrow", query, args))
        return self.fetchrow_results.pop(0) if self.fetchrow_results else None

    async def fetch(self, query: str, *args):
        self.calls.append(("fetch", query, args))
        return self.fetch_results.pop(0) if self.fetch_results else []

    async def fetchval(self, query: str, *args):
        self.calls.append(("fetchval", query, args))
        return self.fetchval_results.pop(0) if self.fetchval_results else None

    async def execute(self, query: str, *args):
        self.calls.append(("execute", query, args))
        return "OK"


class _FakeBackend:
    _wraps_backend = True

    def __init__(self, conn: _FakeConn) -> None:
        self.conn = conn
        self.acquired = False

    @asynccontextmanager
    async def acquire(self):
        self.acquired = True
        try:
            yield self.conn
        finally:
            self.acquired = False


def _bare_engine(conn: _FakeConn | None = None) -> tuple[MemoryEngine, _FakeBackend | None]:
    engine = MemoryEngine.__new__(MemoryEngine)
    engine._audit_logger = None
    engine._operation_validator = None
    engine._active_operation_canceller = None
    engine._active_bank_operations_canceller = None
    engine._finish_bank_delete = None
    engine._is_operation_active = None
    engine._authenticate_tenant = AsyncMock(return_value=None)
    engine._validate_operation = AsyncMock(return_value=None)
    engine._refuse_bank_wide_if_scoped = AsyncMock(return_value=None)
    engine._require_bank_exists = AsyncMock(return_value=None)
    engine._authorize_bank_read = AsyncMock(return_value=None)
    backend = _FakeBackend(conn) if conn is not None else None
    if backend is not None:
        engine._get_backend = AsyncMock(return_value=backend)
    return engine, backend


@pytest.mark.asyncio
async def test_list_operations_auth_order_filters_and_oracle_clauses() -> None:
    events: list[str] = []
    conn = _FakeConn(backend_type="oracle")
    now = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
    op_id = uuid.uuid4()
    conn.fetchrow_results = [{"total": 1}]
    conn.fetch_results = [
        [
            {
                "operation_id": op_id,
                "operation_type": "refresh_mental_model",
                "created_at": now,
                "updated_at": now,
                "claimed_at": now,
                "completed_at": None,
                "status": "processing",
                "error_message": None,
                "result_metadata": json.dumps({"mental_model_id": "mm-1", "items_count": 3, "progress": 50}),
                "retry_count": 2,
                "next_retry_at": now + timedelta(minutes=1),
            }
        ]
    ]
    engine, _ = _bare_engine(conn)
    engine._authenticate_tenant = AsyncMock(side_effect=lambda _rc: events.append("auth"))
    validator = MagicMock()
    validator.validate_bank_read = MagicMock(
        side_effect=lambda ctx: (events.append(f"validate:{ctx.operation.value}"), ctx)[1]
    )
    engine._operation_validator = validator
    engine._validate_operation = AsyncMock(side_effect=lambda _res: events.append("validated"))
    engine._refuse_bank_wide_if_scoped = AsyncMock(side_effect=lambda *_a: events.append("scope"))
    engine._require_bank_exists = AsyncMock(side_effect=lambda *_a: events.append("exists"))

    result = await engine.list_operations(
        "bank-a",
        status="processing",
        task_type="refresh_mental_model",
        limit=10,
        offset=5,
        exclude_parents=True,
        request_context=RequestContext(internal=True),
    )

    assert events == ["auth", f"validate:{BankReadOperation.LIST_OPERATIONS.value}", "validated", "scope", "exists"]
    assert result["total"] == 1
    assert len(result["operations"]) == 1
    item = result["operations"][0]
    assert item["id"] == str(op_id)
    assert item["operation_id"] == str(op_id)
    assert item["task_type"] == "refresh_mental_model"
    assert item["mental_model_id"] == "mm-1"
    assert item["items_count"] == 3
    assert item["progress"] == 50
    assert item["retry_count"] == 2
    assert item["started_at"] == now.isoformat()

    # Multi-filter Oracle path uses tie-breaker order without single-condition hint.
    fetch_sql = conn.calls[1][1]
    assert "status = $2" in fetch_sql
    assert "operation_type = $3" in fetch_sql
    assert "NOT (result_metadata::jsonb @> '{\"is_parent\": true}'::jsonb)" in fetch_sql
    assert "LIMIT $4 OFFSET $5" in fetch_sql
    assert "INDEX(" not in fetch_sql
    assert "SYS_EXTRACT_UTC(ao.created_at) DESC" in fetch_sql


@pytest.mark.asyncio
async def test_list_operations_knowledge_bank_skips_memory_hooks_and_oracle_single_filter_pins_index() -> None:
    conn = _FakeConn(backend_type="oracle")
    conn.fetchrow_results = [{"total": 0}]
    conn.fetch_results = [[]]
    engine, _ = _bare_engine(conn)
    engine._operation_validator = MagicMock()

    res = await engine.list_operations("kb-1", request_context=RequestContext(internal=True), _knowledge_bank=True)

    assert res == {"total": 0, "operations": []}
    engine._operation_validator.validate_bank_read.assert_not_called()
    engine._refuse_bank_wide_if_scoped.assert_not_awaited()
    assert "/*+ INDEX(ao idx_async_operations_bank_created_desc) */" in conn.calls[1][1]


@pytest.mark.asyncio
async def test_get_operation_status_scoped_caller_hides_payload_and_parent_self_heals() -> None:
    conn = _FakeConn()
    now = datetime(2026, 12, 21, 13, 0, tzinfo=UTC)
    parent_id = str(uuid.uuid4())
    child_id = uuid.uuid4()
    conn.fetchrow_results = [
        {
            "operation_id": uuid.UUID(parent_id),
            "operation_type": "batch_retain",
            "created_at": now,
            "updated_at": now,
            "claimed_at": None,
            "completed_at": None,
            "status": "pending",
            "error_message": None,
            "result_metadata": json.dumps({"is_parent": True, "num_sub_batches": 1}),
            "retry_count": 0,
            "next_retry_at": None,
        },
        None,  # guarded UPDATE lost race to concurrent cancellation
    ]
    conn.fetch_results = [
        [
            {
                "operation_id": child_id,
                "status": "cancelled",
                "error_message": None,
                "result_metadata": json.dumps({"parent_operation_id": parent_id, "sub_batch_index": 0}),
                "claimed_at": now + timedelta(seconds=5),
            }
        ]
    ]
    conn.fetchval_results = ["cancelled"]

    engine, _ = _bare_engine(conn)
    engine._authorize_bank_read = AsyncMock(return_value={"tags": ["scoped"]})

    res = await engine.get_operation_status(
        "bank-1", parent_id, request_context=RequestContext(internal=True), include_payload=True
    )

    assert "task_payload" not in conn.calls[0][1]
    assert isinstance(conn.calls[0][2][1], OracleLiteralStr)
    assert res["status"] == "cancelled"
    assert res["started_at"] == (now + timedelta(seconds=5)).isoformat()
    assert res["task_payload"] is None
    assert len(res["child_operations"]) == 1
    assert "completed_at = NOW()" not in conn.calls[2][1]


@pytest.mark.asyncio
async def test_get_operation_status_regular_vs_not_found_shapes() -> None:
    conn = _FakeConn()
    now = datetime(2026, 12, 21, 13, 0, tzinfo=UTC)
    op_id = str(uuid.uuid4())
    conn.fetchrow_results = [
        {
            "operation_id": uuid.UUID(op_id),
            "operation_type": "retain",
            "created_at": now,
            "updated_at": now,
            "claimed_at": now,
            "completed_at": now,
            "status": "completed",
            "error_message": None,
            "result_metadata": json.dumps({"items_count": 1}),
            "retry_count": 0,
            "next_retry_at": None,
            "task_payload": json.dumps({"type": "batch_retain"}),
        },
        None,
    ]
    engine, _ = _bare_engine(conn)

    found = await engine.get_operation_status(
        "bank-1", op_id, request_context=RequestContext(internal=True), include_payload=True
    )
    assert "child_operations" not in found
    assert found["task_payload"] == {"type": "batch_retain"}
    assert found["started_at"] == now.isoformat()

    missing = await engine.get_operation_status("bank-1", op_id, request_context=RequestContext(internal=True))
    assert missing == {
        "operation_id": op_id,
        "status": "not_found",
        "operation_type": None,
        "id": op_id,
        "task_type": None,
        "created_at": None,
        "updated_at": None,
        "completed_at": None,
        "error_message": None,
    }


@pytest.mark.asyncio
async def test_cancel_operation_captures_schema_swallows_rollup_error_and_cancels_inflight() -> None:
    conn = _FakeConn()
    op_id = str(uuid.uuid4())
    claimed_at = datetime(2026, 12, 21, 13, 0, tzinfo=UTC)
    conn.fetchrow_results = [
        {"bank_id": "bank-c", "status": "processing"},
        {"status": "cancelled", "worker_id": "worker-9", "claimed_at": claimed_at},
    ]
    engine, backend = _bare_engine(conn)
    assert backend is not None

    async def _set_schema(_rc):
        memory_engine._current_schema.set("tenant_cancel")

    engine._authenticate_tenant = AsyncMock(side_effect=_set_schema)
    engine._maybe_update_parent_operation = AsyncMock(side_effect=RuntimeError("rollup failed"))
    observed_acquired: list[bool] = []
    canceller = MagicMock(side_effect=lambda *_a, **_kw: observed_acquired.append(backend.acquired))
    engine.register_worker_cancellers(cancel_operation=canceller)

    token = memory_engine._current_schema.set(None)
    try:
        resp = await engine.cancel_operation("bank-c", op_id, request_context=RequestContext(internal=True))
    finally:
        memory_engine._current_schema.reset(token)

    assert resp == {
        "success": True,
        "message": f"Operation {op_id} cancelled",
        "operation_id": op_id,
        "bank_id": "bank-c",
    }
    engine._maybe_update_parent_operation.assert_awaited_once_with(op_id, conn)
    canceller.assert_called_once_with(
        op_id, "tenant_cancel", expected_worker_id="worker-9", expected_claimed_at=claimed_at
    )
    assert observed_acquired == [False]


@pytest.mark.asyncio
async def test_retry_operation_parent_batch_revival_and_error_paths() -> None:
    op_id = str(uuid.uuid4())

    # 1) Parent batch_retain with retryable children revives cleanly.
    conn = _FakeConn()
    conn.fetchrow_results = [
        None,
        {"status": "failed", "operation_type": "batch_retain", "task_payload": None},
        {"operation_id": uuid.UUID(op_id)},
    ]
    engine, _ = _bare_engine(conn)
    res = await engine.retry_operation("bank-r", op_id, request_context=RequestContext(internal=True))
    assert res == {"success": True, "message": f"Operation {op_id} queued for retry", "operation_id": op_id}
    assert any(kind == "execute" and "result_metadata::jsonb @> $2::jsonb" in sql for kind, sql, _ in conn.calls)

    # 2) Parent batch_retain with no incomplete children raises 409 with delete hint.
    conn2 = _FakeConn()
    conn2.fetchrow_results = [
        None,
        {"status": "failed", "operation_type": "batch_retain", "task_payload": None},
        None,
    ]
    engine2, _ = _bare_engine(conn2)
    with pytest.raises(OperationValidationError) as exc_info:
        await engine2.retry_operation("bank-r", op_id, request_context=RequestContext(internal=True))
    assert exc_info.value.status_code == 409
    assert f"DELETE /operations/{op_id}/delete" in exc_info.value.reason

    # 3) Restored payloadless row raises 409.
    conn3 = _FakeConn()
    conn3.fetchrow_results = [None, {"status": "failed", "operation_type": "retain", "task_payload": None}]
    engine3, _ = _bare_engine(conn3)
    with pytest.raises(OperationValidationError) as exc_info3:
        await engine3.retry_operation("bank-r", op_id, request_context=RequestContext(internal=True))
    assert exc_info3.value.status_code == 409
    assert "no task to re-run" in exc_info3.value.reason


@pytest.mark.asyncio
async def test_delete_operation_cleans_up_after_connection_release() -> None:
    conn = _FakeConn()
    op_id = str(uuid.uuid4())
    restored_internal = str(uuid.uuid4())
    conn.fetchrow_results = [
        {
            "operation_id": uuid.UUID(op_id),
            "operation_type": "import_bank",
            "status": "failed",
            "result_metadata": json.dumps(
                {"restored_bank_id": "bank-new", "restored_bank_internal_id": restored_internal}
            ),
            "task_payload": json.dumps({"archive_path": "/tmp/fake.zip"}),
        }
    ]
    engine, backend = _bare_engine(conn)
    assert backend is not None
    acquired_during_cleanup: list[bool] = []
    engine._delete_operation_export_archive = AsyncMock(
        side_effect=lambda *_a: acquired_during_cleanup.append(backend.acquired)
    )
    engine._delete_operation_import_archive = AsyncMock(
        side_effect=lambda *_a: acquired_during_cleanup.append(backend.acquired)
    )
    engine._cleanup_partial_restored_bank = AsyncMock(
        side_effect=lambda *_a: acquired_during_cleanup.append(backend.acquired)
    )

    rc = RequestContext(internal=True)
    res = await engine.delete_operation("bank-src", op_id, request_context=rc)

    assert res == {"success": True, "message": f"Operation {op_id} deleted", "operation_id": op_id}
    assert acquired_during_cleanup == [False, False, False]
    engine._cleanup_partial_restored_bank.assert_awaited_once_with("bank-new", restored_internal, rc, None)


@pytest.mark.asyncio
async def test_maybe_update_parent_operation_precedence_and_outcome_rollup() -> None:
    parent_id = str(uuid.uuid4())
    child_id = str(uuid.uuid4())

    # 1) Failed outranks cancelled.
    conn_fail = _FakeConn()
    conn_fail.fetchrow_results = [
        {"result_metadata": json.dumps({"parent_operation_id": parent_id}), "bank_id": "b1"},
        {"operation_id": uuid.UUID(parent_id)},
    ]
    conn_fail.fetch_results = [
        [
            {"status": "cancelled", "error_message": None, "result_metadata": {}},
            {"status": "failed", "error_message": "boom-child", "result_metadata": {}},
        ]
    ]
    engine, _ = _bare_engine()
    await engine._maybe_update_parent_operation(child_id, conn_fail)
    upd = [c for c in conn_fail.calls if c[0] == "execute"][0]
    assert upd[2][1] == "failed"
    assert "boom-child" in upd[2][2]

    # 2) All completed merges RetainOutcomeAggregate.
    conn_ok = _FakeConn()
    conn_ok.fetchrow_results = [
        {"result_metadata": json.dumps({"parent_operation_id": parent_id}), "bank_id": "b1"},
        {"operation_id": uuid.UUID(parent_id)},
    ]
    conn_ok.fetch_results = [
        [
            {"status": "completed", "error_message": None, "result_metadata": json.dumps({"unit_ids_count": 4})},
            {"status": "completed", "error_message": None, "result_metadata": json.dumps({"unit_ids_count": 6})},
        ]
    ]
    await engine._maybe_update_parent_operation(child_id, conn_ok)
    upd_ok = [c for c in conn_ok.calls if c[0] == "execute"][0]
    assert upd_ok[2][1] == "completed"
    assert json.loads(upd_ok[2][2])["unit_ids_count"] == 10


@pytest.mark.asyncio
async def test_submit_async_operation_dedupe_merge_tags_payload_key_and_insert() -> None:
    # 1) Bank-wide dedupe skips excluded op and scoped rows, folds pending_refresh_tags into unscoped row.
    conn = _FakeConn()
    excluded_id = uuid.uuid4()
    scoped_id = uuid.uuid4()
    target_id = uuid.uuid4()
    conn.fetchval_results = [1]
    conn.fetch_results = [
        [
            {"operation_id": excluded_id, "task_payload": json.dumps({}), "status": "processing"},
            {
                "operation_id": scoped_id,
                "task_payload": json.dumps({"observation_scopes": [{"tag": "x"}]}),
                "status": "pending",
            },
            {
                "operation_id": target_id,
                "task_payload": json.dumps({"pending_refresh_tags": ["a"]}),
                "status": "pending",
            },
        ]
    ]
    engine, _ = _bare_engine(conn)
    engine._task_backend = MagicMock(submit_task=AsyncMock())

    res = await engine._submit_async_operation(
        "bank-s",
        "consolidation",
        "consolidation",
        {"pending_refresh_tags": ["b", "a"]},
        dedupe_by_bank=True,
        dedupe_by_bank_includes_processing=True,
        dedupe_excludes_operation_id=str(excluded_id),
    )

    assert res == {"operation_id": str(target_id), "deduplicated": True}
    assert "FOR NO KEY UPDATE" in conn.calls[0][1]
    upd_call = [c for c in conn.calls if c[0] == "execute"][0]
    assert json.loads(upd_call[2][0])["pending_refresh_tags"] == ["a", "b"]
    engine._task_backend.submit_task.assert_not_awaited()

    # 2) Invalid dedupe_in_flight_payload_key raises ValueError.
    conn2 = _FakeConn()
    conn2.fetchval_results = [1]
    engine2, _ = _bare_engine(conn2)
    engine2._task_backend = MagicMock(submit_task=AsyncMock())
    with pytest.raises(ValueError, match="must be an identifier"):
        await engine2._submit_async_operation(
            "bank-s",
            "refresh_mental_model",
            "refresh_mental_model",
            {"mental_model_id": "mm-1"},
            dedupe_in_flight_payload_key="bad-key!",
        )

    # 3) Normal insert runs submit_task AFTER transaction commits.
    conn3 = _FakeConn()
    conn3.fetchval_results = [1]
    engine3, backend3 = _bare_engine(conn3)
    assert backend3 is not None
    in_tx_on_submit: list[bool] = []
    engine3._task_backend = MagicMock(
        submit_task=AsyncMock(side_effect=lambda _p: in_tx_on_submit.append(conn3.in_tx or backend3.acquired))
    )
    res3 = await engine3._submit_async_operation(
        "bank-s",
        "graph_maintenance",
        "graph_maintenance",
        {"reason": "test"},
        serialization_key="ser-1",
    )
    assert "operation_id" in res3 and "deduplicated" not in res3
    assert "FOR NO KEY UPDATE" not in conn3.calls[0][1]
    assert in_tx_on_submit == [False]
    assert str(conn3.calls[-1][2][0]) == res3["operation_id"]


@pytest.mark.asyncio
async def test_task_metadata_cannot_replace_the_generated_operation_row_key() -> None:
    conn = _FakeConn()
    conn.fetchval_results = [1]
    engine, _ = _bare_engine(conn)
    engine._task_backend = MagicMock(submit_task=AsyncMock())
    payload_id = str(uuid.uuid4())
    result = await engine._submit_async_operation(
        "bank-s", "session_sync", "session_sync", {"operation_id": payload_id}
    )
    row_id = str(conn.calls[-1][2][0])
    assert row_id == result["operation_id"]
    assert row_id != payload_id


@pytest.mark.asyncio
async def test_dispatch_task_routing_defers_and_consolidation_supersede() -> None:
    op_id = str(uuid.uuid4())
    engine, _ = _bare_engine()
    engine._handle_file_convert_retain = AsyncMock()
    engine._mark_operation_completed = AsyncMock()
    engine._delete_operation_record = AsyncMock()

    # 1) file_convert_retain skips double-marking completion.
    await engine._dispatch_task({"bank_id": "b1"}, "file_convert_retain", op_id, None)
    engine._handle_file_convert_retain.assert_awaited_once()
    engine._mark_operation_completed.assert_not_awaited()

    # 2) Unknown task type deletes operation record.
    await engine._dispatch_task({"bank_id": "b1"}, "unknown_xyz", op_id, None)
    engine._delete_operation_record.assert_awaited_once_with(op_id)

    # 3) ProviderRateLimitResetError converts to DeferOperation.
    retry_at = datetime(2026, 12, 21, 15, 0, tzinfo=UTC)
    engine._handle_graph_maintenance = AsyncMock(side_effect=ProviderRateLimitResetError(retry_at, "quota"))
    with pytest.raises(DeferOperation) as defer_exc:
        await engine._dispatch_task({"bank_id": "b1"}, "graph_maintenance", op_id, None)
    assert defer_exc.value.exec_date == retry_at

    # 4) Cross-bank BankDeletedError fails operation on source bank.
    engine._handle_clone_bank = AsyncMock(side_effect=BankDeletedError("target deleted"))
    engine._mark_operation_failed = AsyncMock()
    await engine._dispatch_task({"bank_id": "src-bank", "target_bank_id": "dst-bank"}, "clone_bank", op_id, None)
    engine._mark_operation_failed.assert_awaited_once_with(op_id, "target deleted", "")

    # 5) Transient consolidation error with pending peer marks superseded instead of retrying.
    engine._handle_consolidation = AsyncMock(side_effect=RuntimeError("transient llm outage"))
    engine._find_other_pending_consolidation = AsyncMock(return_value="peer-op-9")
    engine._mark_operation_superseded = AsyncMock()
    engine._fire_consolidation_webhook = AsyncMock()
    await engine._dispatch_task({"bank_id": "b1"}, "consolidation", op_id, None)
    engine._mark_operation_superseded.assert_awaited_once()
    engine._fire_consolidation_webhook.assert_not_awaited()

    # 6) Transient consolidation error without peer fires webhook and raises RetryTaskAt.
    engine._find_other_pending_consolidation = AsyncMock(return_value=None)
    with pytest.raises(RetryTaskAt):
        await engine._dispatch_task({"bank_id": "b1", "_retry_count": 1}, "consolidation", op_id, "s1")
    engine._fire_consolidation_webhook.assert_awaited_once()

    # 7) Final refresh_mental_model attempt pauses auto-refresh and fires failure webhook before re-raising.
    boom = RuntimeError("persistent refresh error")
    engine._handle_refresh_mental_model = AsyncMock(side_effect=boom)
    engine._pause_automatic_refresh_after_final_failure = AsyncMock()
    engine._fire_mental_model_refresh_failed_webhook = AsyncMock()
    with patch(
        "hindsight_api.engine.memory_engine.get_config",
        return_value=SimpleNamespace(worker_max_retries=2, worker_task_retry_backoff_seconds=60),
    ):
        with pytest.raises(RuntimeError) as raised:
            await engine._dispatch_task({"bank_id": "b1", "_retry_count": 2}, "refresh_mental_model", op_id, "s1")
    assert raised.value is boom
    engine._pause_automatic_refresh_after_final_failure.assert_awaited_once()
    engine._fire_mental_model_refresh_failed_webhook.assert_awaited_once()
