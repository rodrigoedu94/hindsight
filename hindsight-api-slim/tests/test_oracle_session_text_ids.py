"""Regression tests for Oracle text UUID binds in curation, bank config, and async retain (LIN-665)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from hindsight_api.config_resolver import ConfigResolver, ValidatedBankConfigUpdate
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.ops_postgresql import PostgreSQLOps
from hindsight_api.engine.db.oracle import OracleLiteralStr, _convert_arg, _rewrite_pg_to_oracle
from hindsight_api.engine.memories.pg import curation, documents
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.models import RequestContext
from tests.test_session_oracle_guards import (
    _assert_plain_str,
    _bind_checker,
    _RecordingConn,
)


def _memory_row(unit_id: str, doc_id: str, *, archived: bool) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "id": uuid.UUID(unit_id),
        "text": "Alice owns Orion.",
        "context": "",
        "event_date": now,
        "occurred_start": now,
        "occurred_end": now,
        "mentioned_at": now,
        "fact_type": "world",
        "document_id": doc_id,
        "chunk_id": None,
        "tags": [],
        "metadata": "{}",
        "source_memory_ids": None,
        "observation_scopes": None,
        "edited_at": None,
        "consolidated_at": None,
        "consolidation_failed_at": None,
        "invalidation_reason": "superseded" if archived else None,
        "invalidated_at": now if archived else None,
    }


def _ops_for(backend_type: str) -> OracleOps | PostgreSQLOps:
    return OracleOps() if backend_type == "oracle" else PostgreSQLOps()


def _resolver(conn: _RecordingConn) -> ConfigResolver:
    backend = MagicMock()
    backend.acquire.side_effect = conn.transaction
    backend.transaction.side_effect = conn.transaction
    return ConfigResolver(backend)


def _make_retain_engine(conn: _RecordingConn) -> MemoryEngine:
    engine = object.__new__(MemoryEngine)
    engine._authenticate_tenant = AsyncMock()
    engine._operation_validator = None
    engine._check_retain_writes = AsyncMock()
    engine._validate_retain_update_modes = AsyncMock()
    engine._resolve_retain_replay = AsyncMock(return_value=None)
    engine._task_backend = SimpleNamespace(can_defer=True, submit_task=AsyncMock())

    async def _write_in_bank(_bank_id: str, _rc: RequestContext, fn: Any) -> Any:
        async with conn.transaction():
            return await fn(conn)

    engine._write_in_bank = _write_in_bank
    return engine


def _make_async_op_engine(conn: _RecordingConn) -> MemoryEngine:
    backend = MagicMock()
    backend.acquire.side_effect = conn.transaction
    backend.transaction.side_effect = conn.transaction
    engine = object.__new__(MemoryEngine)
    engine._get_backend = AsyncMock(return_value=backend)
    engine._task_backend = SimpleNamespace(submit_task=AsyncMock())
    return engine


def _assert_unit_id_bind(backend_type: str, value: Any, expected: str) -> None:
    if backend_type == "oracle":
        assert not isinstance(value, OracleLiteralStr)
        converted = _convert_arg(value)
        assert isinstance(converted, bytes)
        assert converted == uuid.UUID(expected).bytes
        return
    _assert_plain_str(value, expected)


def _assert_op_id_bind(backend_type: str, value: Any, expected: str | None = None) -> None:
    assert isinstance(value, uuid.UUID)
    if expected is not None:
        assert str(value) == expected
    if backend_type == "oracle":
        converted = _convert_arg(value)
        assert isinstance(converted, bytes)
        assert converted == value.bytes


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
@pytest.mark.parametrize(("archived", "expected_state"), [(False, "valid"), (True, "invalidated")])
async def test_get_memory_unit_binds_text_bank_id_and_raw_unit_id(
    backend_type: str,
    archived: bool,
    expected_state: str,
) -> None:
    bank_id = str(uuid.uuid4())
    unit_id = str(uuid.uuid4())
    doc_id = f"session:{uuid.uuid4()}"
    row = _memory_row(unit_id, doc_id, archived=archived)

    def _fetchrow(query: str, _args: tuple[Any, ...]) -> dict[str, Any] | None:
        if "invalidated_memory_units" in query:
            return row if archived else None
        return None if archived else row

    conn = _RecordingConn(backend_type, fetchrow=_fetchrow)
    unit = await curation.get_memory_unit(
        conn=conn,
        ops=_ops_for(backend_type),
        fq_table=str,
        bank_id=bank_id,
        unit_id=unit_id,
    )

    assert unit is not None
    assert unit["id"] == unit_id
    assert unit["document_id"] == doc_id
    assert unit["state"] == expected_state

    unit_queries = [c for c in conn.calls if c[0] == "fetchrow"]
    assert len(unit_queries) == (2 if archived else 1)
    assert "memory_units" in unit_queries[0][1]
    assert "invalidated_memory_units" not in unit_queries[0][1]
    if archived:
        assert "invalidated_memory_units" in unit_queries[1][1]

    check_bank = _bind_checker(backend_type)
    for _, _, args in unit_queries:
        _assert_unit_id_bind(backend_type, args[0], unit_id)
        check_bank(args[1], bank_id)


@pytest.mark.asyncio
async def test_get_memory_unit_miss_preserves_uppercase_uuid_bank_id_on_oracle() -> None:
    bank_id = str(uuid.uuid4()).upper()
    unit_id = str(uuid.uuid4())
    conn = _RecordingConn("oracle", fetchrow=lambda _q, _a: None)

    unit = await curation.get_memory_unit(
        conn=conn,
        ops=OracleOps(),
        fq_table=str,
        bank_id=bank_id,
        unit_id=unit_id,
    )

    assert unit is None
    unit_queries = [c for c in conn.calls if c[0] == "fetchrow"]
    assert len(unit_queries) == 2
    check_bank = _bind_checker("oracle")
    for _, _, args in unit_queries:
        _assert_unit_id_bind("oracle", args[0], unit_id)
        check_bank(args[1], bank_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_load_bank_config_binds_text_bank_id_for_store_document_text_false(backend_type: str) -> None:
    bank_id = str(uuid.uuid4())
    conn = _RecordingConn(
        backend_type,
        fetchrow=lambda _q, _a: {"config": json.dumps({"store_document_text": False})},
    )
    resolver = _resolver(conn)

    overrides = await resolver._load_bank_config(bank_id, cached=False)

    assert overrides == {"store_document_text": False}
    cfg_calls = [c for c in conn.calls if c[0] == "fetchrow" and "banks" in c[1]]
    assert len(cfg_calls) == 1
    _bind_checker(backend_type)(cfg_calls[0][2][0], bank_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
@pytest.mark.parametrize("bank_kind", ["uuid", "named"])
@pytest.mark.parametrize("doc_kind", ["uuid", "none", "multi_uuid", "prefixed"])
async def test_submit_async_retain_binds_text_bank_and_serialization_key(
    backend_type: str,
    bank_kind: str,
    doc_kind: str,
) -> None:
    bank_id = str(uuid.uuid4()) if bank_kind == "uuid" else "team-alpha"
    op_id = str(uuid.uuid4())
    docs = {
        "uuid": [str(uuid.uuid4()).upper()],
        "none": [],
        "multi_uuid": [str(uuid.uuid4()), str(uuid.uuid4())],
        "prefixed": [f"session:{uuid.uuid4()}"],
    }[doc_kind]
    contents = [{"content": "hello", "document_id": doc_id} for doc_id in docs] or [{"content": "hello"}]
    expected_key = docs[0] if len(docs) == 1 else None

    conn = _RecordingConn(backend_type)
    engine = _make_retain_engine(conn)

    result = await engine.submit_async_retain(
        bank_id,
        contents,
        request_context=RequestContext(internal=True),
        operation_id=op_id,
    )

    assert result["operation_id"] == op_id
    inserts = [c for c in conn.calls if c[0] == "execute" and "async_operations" in c[1]]
    assert len(inserts) == 2

    parent_args = inserts[0][2]
    child_args = inserts[1][2]
    _assert_op_id_bind(backend_type, parent_args[0], op_id)
    _assert_op_id_bind(backend_type, child_args[0])
    assert parent_args[2] == "batch_retain"
    assert child_args[2] == "retain"

    check = _bind_checker(backend_type)
    check(parent_args[1], bank_id)
    check(child_args[1], bank_id)
    if expected_key is None:
        assert child_args[6] is None
    else:
        check(child_args[6], expected_key)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_bank_config_uses_the_same_text_key_for_read_write_and_reset(backend_type: str) -> None:
    bank_id = str(uuid.uuid4()).upper()
    overrides = {"store_document_text": False}
    row = {"bank_id": bank_id, "config": json.dumps(overrides)}
    conn = _RecordingConn(backend_type, fetch=lambda *_: [row], fetchrow=lambda *_: row)
    resolver = _resolver(conn)

    assert await resolver._load_bank_configs([bank_id]) == {bank_id: overrides}
    await resolver._persist_bank_config(bank_id, ValidatedBankConfigUpdate(overrides))
    await resolver.reset_bank_config(bank_id)

    bulk, locked, updated, reset = (args for _, _, args in conn.calls)
    check = _bind_checker(backend_type)
    check(bulk[0][0], bank_id)
    for args in (locked, updated, reset):
        check(args[-1], bank_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_document_lookups_keep_both_ids_textual(backend_type: str) -> None:
    bank_id, doc_id = str(uuid.uuid4()), str(uuid.uuid4())
    conn = _RecordingConn(backend_type, fetchval=lambda *_: 0, fetchrow=lambda *_: {"total": 0})
    check = _bind_checker(backend_type)

    await documents.documents_tags(conn=conn, fq_table=str, bank_id=bank_id, document_ids=[doc_id])
    docs, bank = conn.calls.pop()[2]
    check(docs[0], doc_id)
    check(bank, bank_id)

    await curation.list_memory_units(
        conn=conn, ops=_ops_for(backend_type), fq_table=str, bank_id=bank_id, document_id=doc_id
    )
    assert conn.calls
    for _, _, args in conn.calls:
        check(args[0], bank_id)
        check(args[1], doc_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
@pytest.mark.parametrize("bank_kind", ["uuid", "named"])
async def test_submit_async_operation_binds_text_ids_and_raw_operation_id(
    backend_type: str,
    bank_kind: str,
) -> None:
    bank_id = str(uuid.uuid4()).upper() if bank_kind == "uuid" else "team-alpha"
    session_id = str(uuid.uuid4()).upper()
    serialization_key = str(uuid.uuid4()).upper()

    conn = _RecordingConn(
        backend_type,
        fetchval=lambda q, _a: 1 if "banks" in q else None,
    )
    engine = _make_async_op_engine(conn)

    result = await engine._submit_async_operation(
        bank_id=bank_id,
        operation_type="session_sync",
        task_type="session_sync",
        task_payload={"session_id": session_id},
        dedupe_in_flight_payload_key="session_id",
        dedupe_in_flight_includes_processing=False,
        serialization_key=serialization_key,
    )

    bank_call, dedupe_call, insert_call = conn.calls
    assert bank_call[0] == "fetchval" and "banks" in bank_call[1]
    assert dedupe_call[0] == "fetchval" and "task_payload->>'session_id'" in dedupe_call[1]
    assert insert_call[0] == "execute" and "INSERT INTO" in insert_call[1]

    if backend_type == "oracle":
        assert "JSON_VALUE(" in _rewrite_pg_to_oracle(dedupe_call[1]).query

    check = _bind_checker(backend_type)
    check(bank_call[2][0], bank_id)
    check(dedupe_call[2][0], bank_id)
    check(dedupe_call[2][2], session_id)
    _assert_op_id_bind(backend_type, insert_call[2][0], result["operation_id"])
    check(insert_call[2][1], bank_id)
    check(insert_call[2][6], serialization_key)

    submitted_payload = engine._task_backend.submit_task.await_args.args[0]
    _assert_plain_str(submitted_payload["bank_id"], bank_id)
    _assert_plain_str(submitted_payload["session_id"], session_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_submit_async_operation_dedupe_by_bank_binds_text_bank_and_raw_op_id(backend_type: str) -> None:
    bank_id = str(uuid.uuid4()).upper()
    existing_op_id = uuid.uuid4()
    conn = _RecordingConn(
        backend_type,
        fetchval=lambda q, _a: 1 if "banks" in q else None,
        fetch=lambda _q, _a: [{"operation_id": existing_op_id, "task_payload": "{}", "status": "pending"}],
    )
    engine = _make_async_op_engine(conn)

    result = await engine._submit_async_operation(
        bank_id=bank_id,
        operation_type="consolidation",
        task_type="consolidation",
        task_payload={"pending_refresh_tags": ["session"]},
        dedupe_by_bank=True,
    )

    assert result == {"operation_id": str(existing_op_id), "deduplicated": True}
    bank_call, dedupe_call, update_call = conn.calls
    assert bank_call[0] == "fetchval" and "banks" in bank_call[1]
    assert dedupe_call[0] == "fetch" and "async_operations" in dedupe_call[1]
    assert update_call[0] == "execute" and "UPDATE " in update_call[1] and "async_operations" in update_call[1]

    check = _bind_checker(backend_type)
    check(bank_call[2][0], bank_id)
    check(dedupe_call[2][0], bank_id)
    _assert_op_id_bind(backend_type, update_call[2][1], str(existing_op_id))
    engine._task_backend.submit_task.assert_not_awaited()
