"""Regression tests for Oracle text UUID binds in document retain, scan, and attachment paths (LIN-665)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import pytest

from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.ops_postgresql import PostgreSQLOps
from hindsight_api.engine.db.oracle import OracleLiteralStr, _convert_arg, _convert_args, _rewrite_pg_to_oracle
from hindsight_api.engine.memories.pg import counts, documents
from hindsight_api.engine.memories.pg import reads as pg_reads
from hindsight_api.engine.memories.pg import retain as pg_retain
from hindsight_api.engine.retain import attachment_content, fact_storage
from tests.test_session_oracle_guards import _RecordingConn


class _Acquire:
    def __init__(self, conn: _RecordingConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _RecordingConn:
        return self._conn

    async def __aexit__(self, *args: Any) -> None:
        return None

    def __await__(self):
        async def _get() -> _RecordingConn:
            return self._conn

        return _get().__await__()


class _FakePool:
    def __init__(self, conn: _RecordingConn) -> None:
        self._conn = conn

    def acquire(self) -> _Acquire:
        return _Acquire(self._conn)

    async def release(self, _conn: _RecordingConn) -> None:
        return None


def _ops_for(backend_type: str) -> OracleOps | PostgreSQLOps:
    return OracleOps() if backend_type == "oracle" else PostgreSQLOps()


def _assert_raw_uuid_bind(backend_type: str, value: Any, expected: uuid.UUID) -> None:
    if backend_type == "oracle":
        assert not isinstance(value, OracleLiteralStr)
        converted = _convert_arg(value)
        assert isinstance(converted, bytes)
        assert converted == expected.bytes
        return
    assert value == expected or (type(value) is str and value == str(expected))


def _assert_text_converted(backend_type: str, arg: Any, expected: str) -> None:
    bound = _convert_args((arg,))[0] if backend_type == "oracle" else arg
    assert type(bound) is str
    assert bound == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
@pytest.mark.parametrize("doc_kind", ["uuid", "session_batch"])
@pytest.mark.parametrize("store_text", [True, False])
async def test_upsert_document_row_binds_text_ids_and_original_text(
    backend_type: str,
    doc_kind: str,
    store_text: bool,
) -> None:
    bank_id = str(uuid.uuid4()).upper()
    doc_id = str(uuid.uuid4()).upper() if doc_kind == "uuid" else f"session-batch:{uuid.uuid4()}"
    original_text = str(uuid.uuid4()).upper() if store_text else None
    conn = _RecordingConn(backend_type)

    await pg_retain.upsert_document_row(
        conn=conn,
        fq_table=str,
        bank_id=bank_id,
        document_id=doc_id,
        original_text=original_text,
        content_hash="abc123",
        retain_params=None,
        document_tags=["team:aero"],
        preserved_created_at=None,
    )

    assert len(conn.calls) == 1
    op, query, args = conn.calls[0]
    assert op == "execute"
    if backend_type == "oracle":
        assert _rewrite_pg_to_oracle(query).query.lstrip().upper().startswith("MERGE INTO DOCUMENTS")

    _assert_text_converted(backend_type, args[0], doc_id)
    _assert_text_converted(backend_type, args[1], bank_id)
    if original_text is None:
        assert args[2] is None
    else:
        _assert_text_converted(backend_type, args[2], original_text)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_document_reads_bind_text_bank_and_document_ids(backend_type: str) -> None:
    bank_id = str(uuid.uuid4()).upper()
    doc_id = str(uuid.uuid4()).upper()
    now = datetime.now(timezone.utc)
    conn = _RecordingConn(
        backend_type,
        fetchrow=lambda q, _a: (
            {"original_text": str(uuid.uuid4()).upper(), "content_hash": "h", "updated_at": now, "tags": []}
            if "FROM documents" in q
            else None
        ),
        fetchval=lambda q, _a: "h" if "content_hash" in q else 1,
        fetch=lambda _q, _a: [],
    )
    pool = _FakePool(conn)

    await pg_retain.read_document_base(conn=conn, fq_table=str, bank_id=bank_id, document_id=doc_id)
    await pg_retain.document_updated_at(pool=pool, fq_table=str, bank_id=bank_id, document_id=doc_id)
    await pg_retain.load_existing_chunks(
        conn=conn, fq_table=str, bank_id=bank_id, document_id=doc_id, chunk_indices=[0, 1]
    )
    await pg_retain.recovery_chunk_hashes(
        pool=pool, fq_table=str, bank_id=bank_id, document_id=doc_id, content_hash="h", chunk_indices=[0]
    )
    await pg_retain.load_document_chunks(
        pool=pool, fq_table=str, bank_id=bank_id, document_id=doc_id, include_text=True
    )
    await pg_retain.current_document_hash(pool=pool, fq_table=str, bank_id=bank_id, document_id=doc_id)
    await pg_retain.document_original_text(conn=conn, fq_table=str, bank_id=bank_id, document_id=doc_id)
    await pg_retain.count_document_memories(conn=conn, fq_table=str, bank_id=bank_id, document_id=doc_id)
    await pg_retain.document_unit_ids(conn=conn, fq_table=str, bank_id=bank_id, document_id=doc_id)

    assert len(conn.calls) == 11
    for _op, query, args in conn.calls:
        if "bank_id = $1" in query:
            _assert_text_converted(backend_type, args[0], bank_id)
            _assert_text_converted(backend_type, args[1], doc_id)
        else:
            _assert_text_converted(backend_type, args[0], doc_id)
            _assert_text_converted(backend_type, args[1], bank_id)
        if "chunk_index = ANY" in query:
            assert all(type(i) is int for i in args[2])


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_document_locks_and_replace_bind_text_ids_and_raw_unit_id(backend_type: str) -> None:
    bank_id = str(uuid.uuid4()).upper()
    doc_id = str(uuid.uuid4()).upper()
    unit_id = uuid.uuid4()
    ops = _ops_for(backend_type)
    conn = _RecordingConn(
        backend_type,
        fetch=lambda q, _a: [{"id": unit_id}] if "SELECT id FROM memory_units" in q else [],
    )

    await pg_retain.lock_pending_document(conn=conn, fq_table=str, bank_id=bank_id, document_id=doc_id)
    await pg_retain.lock_document_hash(conn=conn, fq_table=str, bank_id=bank_id, document_id=doc_id)
    await pg_retain.delete_document_for_replace(
        conn=conn,
        ops=ops,
        fq_table=str,
        bank_id=bank_id,
        document_id=doc_id,
        outgoing_unit_ids=[str(unit_id)],
    )

    for call in conn.calls:
        _check_lock_or_delete(backend_type, call, (bank_id, doc_id), unit_id)


def _check_lock_or_delete(
    backend_type: str, call: tuple[str, str, tuple[Any, ...]], document_key: tuple[str, str], unit_id: uuid.UUID
) -> None:
    bank_id, doc_id = document_key
    op, query, args = call
    if op == "executemany":
        (args,) = args
    if "memory_links" in query:
        _check_link_delete(backend_type, args, bank_id, unit_id)
    elif "memory_units" in query and "bank_id" not in query:
        _assert_raw_uuid_bind(backend_type, args[0], unit_id)
    else:
        expected = (bank_id, doc_id) if "WHERE bank_id = $1" in query else (doc_id, bank_id)
        _assert_text_converted(backend_type, args[0], expected[0])
        _assert_text_converted(backend_type, args[1], expected[1])


def _check_link_delete(backend_type: str, args: tuple[Any, ...], bank_id: str, unit_id: uuid.UUID) -> None:
    is_array = isinstance(args[0], list)
    _assert_raw_uuid_bind(backend_type, args[0][0] if is_array else args[0], unit_id)
    _assert_text_converted(backend_type, args[1 if is_array else 2], bank_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_document_page_and_counts_preserve_uuid_keys(backend_type: str) -> None:
    bank_id = str(uuid.uuid4()).upper()
    doc_id = str(uuid.uuid4()).upper()
    conn = _RecordingConn(backend_type, fetchrow=lambda _q, _a: {"total": 0})
    await documents.list_documents(
        backend=_FakePool(conn),
        fq_table=str,
        bank_id=bank_id,
        search_query=None,
        tags=None,
        tags_match="any",
        tag_groups=None,
        time_field=None,
        start_date=None,
        end_date=None,
        limit=5,
        offset=0,
    )
    await counts.document_memory_counts(conn=conn, fq_table=str, bank_id=bank_id, document_ids=[doc_id])
    assert len(conn.calls) == 3
    for _, _, args in conn.calls:
        _assert_text_converted(backend_type, args[0], bank_id)
    _assert_text_converted(backend_type, conn.calls[-1][2][1][0], doc_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_document_detail_and_chunks_preserve_uuid_keys(backend_type: str) -> None:
    bank_id = str(uuid.uuid4()).upper()
    doc_id = str(uuid.uuid4()).upper()
    conn = _RecordingConn(backend_type, fetchrow=lambda _q, _a: {"id": doc_id, "total": 0})
    await documents.get_document_with_counts(
        conn=conn, ops=_ops_for(backend_type), fq_table=str, bank_id=bank_id, document_id=doc_id
    )
    await documents.list_document_chunks(
        backend=_FakePool(conn), fq_table=str, bank_id=bank_id, document_id=doc_id, limit=10, offset=0
    )
    assert len(conn.calls) == 4
    for _, _, args in conn.calls:
        _assert_text_converted(backend_type, args[0], doc_id)
        _assert_text_converted(backend_type, args[1], bank_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
async def test_scan_memories_binds_text_ids_and_raw_cursor_unit_id(backend_type: str) -> None:
    bank_id = str(uuid.uuid4()).upper()
    doc_id = str(uuid.uuid4()).upper()
    cursor_uid = uuid.uuid4()
    row_uid = uuid.uuid4()
    now = datetime.now(timezone.utc)
    row = {
        "id": row_uid,
        "text": "Alice works on Orion.",
        "fact_type": "world",
        "context": None,
        "document_id": doc_id,
        "chunk_id": None,
        "tags": [],
        "metadata": "{}",
        "proof_count": 1,
        "event_date": now,
        "occurred_start": now,
        "occurred_end": now,
        "mentioned_at": now,
        "created_at": now,
        "updated_at": now,
        "source_memory_ids": [],
        "consolidated_at": None,
        "observation_scopes": None,
    }
    conn = _RecordingConn(
        backend_type,
        fetch=lambda q, _a: [row] if "FROM memory_units" in q else [],
    )

    page = await pg_reads.scan_memories(
        conn=conn,
        fq_table=str,
        bank_id=bank_id,
        document_id=doc_id,
        page_token=f"{now.isoformat()}|{cursor_uid}",
        limit=10,
        include_edges=True,
    )

    assert [m.unit_id for m in page.memories] == [str(row_uid)]
    assert len(conn.calls) == 2

    scan_args = conn.calls[0][2]
    _assert_text_converted(backend_type, scan_args[0], bank_id)
    _assert_text_converted(backend_type, scan_args[1], doc_id)
    _assert_raw_uuid_bind(backend_type, scan_args[3], cursor_uid)

    edge_args = conn.calls[1][2]
    _assert_text_converted(backend_type, edge_args[0], bank_id)
    _assert_raw_uuid_bind(backend_type, edge_args[1][0], row_uid)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["oracle", "postgresql"])
@pytest.mark.parametrize("with_attachment", [False, True])
async def test_sync_document_attachments_binds_text_ids(backend_type: str, with_attachment: bool) -> None:
    bank_id = str(uuid.uuid4()).upper()
    doc_id = str(uuid.uuid4()).upper()
    short_id = "a1b2c3d4e5f6"
    text = (
        f"see {attachment_content.PLACEHOLDER_OPEN}hs-att:{short_id}{attachment_content.PLACEHOLDER_CLOSE}"
        if with_attachment
        else "plain"
    )
    filename = str(uuid.uuid4()).upper()
    filenames = {short_id: filename} if with_attachment else None
    conn = _RecordingConn(backend_type)

    await fact_storage.sync_document_attachments(conn, bank_id, doc_id, text, filenames)

    delete_call = conn.calls[0]
    assert delete_call[0] == "execute" and "DELETE FROM" in delete_call[1] and "attachments" in delete_call[1]
    _assert_text_converted(backend_type, delete_call[2][0], bank_id)
    _assert_text_converted(backend_type, delete_call[2][1], doc_id)

    if with_attachment:
        update_call = conn.calls[1]
        assert update_call[0] == "executemany" and "UPDATE " in update_call[1] and "attachments" in update_call[1]
        row = update_call[2][0]
        _assert_text_converted(backend_type, row[0], bank_id)
        _assert_text_converted(backend_type, row[1], doc_id)
        _assert_text_converted(backend_type, row[2], short_id)
        _assert_text_converted(backend_type, row[3], filename)
    else:
        assert len(conn.calls) == 1
