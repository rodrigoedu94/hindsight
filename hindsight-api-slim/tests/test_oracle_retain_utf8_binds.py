"""Behavioral tests proving Oracle retain ops keep UUID-shaped text binds as VARCHAR2/CLOB (LIN-525).

Without ``OracleLiteralStr``, ``_convert_arg`` converts any UUID-shaped string (such as a session
UUID extracted as an entity name, document id, or chunk text) into 16 raw ``bytes`` for ``RAW(16)``.
In a mixed ``executemany`` batch whose first row binds as ``DB_TYPE_VARCHAR``, ``python-oracledb``
attempts to UTF-8 decode those raw UUID bytes and raises ``UnicodeDecodeError`` (e.g. byte ``0xfd``
at position 2). When row 0 is a UUID string, Oracle stores 32 uppercase hex chars without hyphens,
breaking ``_fetch_entities_by_names``.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleConnection, _convert_args

# Byte 2 is 0xfd — invalid UTF-8 start byte reproducing the exact production UnicodeDecodeError.
_UUID_NON_UTF8 = "0123fd45-717b-4141-9372-ab3cbe949ca6"
_UUID_BANK = "1111ee22-3333-4444-8555-666677778888"
_UUID_UNIT_A = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
_UUID_UNIT_B = "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"
_UUID_ENTITY = "cccccccc-dddd-4eee-8fff-111111111111"


class _RecordingOracleConn:
    """Test double that runs OracleConnection's real bind conversion on every SQL call."""

    def __init__(self, *, fetch_rows: list[dict[str, Any]] | None = None) -> None:
        self.batch_calls: list[tuple[str, list[dict[str, Any]]]] = []
        self.single_calls: list[tuple[str, tuple[Any, ...]]] = []
        self._fetch_rows = fetch_rows or []
        self._converter = object.__new__(OracleConnection)

    async def execute(self, query: str, *args: Any) -> str:
        self.single_calls.append((query, _convert_args(args)))
        return "OK"

    async def fetchval(self, query: str, *args: Any) -> Any:
        self.single_calls.append((query, _convert_args(args)))
        return "__pending__"

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.single_calls.append((query, _convert_args(args)))
        return list(self._fetch_rows)

    async def executemany(self, query: str, args: list[tuple[Any, ...]]) -> None:
        self.batch_calls.append((query, self._converter._prepare_batch_dicts(query, args)))

    async def bulk_insert_from_arrays(
        self,
        table: str,
        columns: list[str],
        arrays: list[list[Any]],
        **_kwargs: Any,
    ) -> str:
        n_rows = len(arrays[0]) if arrays else 0
        placeholders = ", ".join(f"${i + 1}" for i in range(len(columns)))
        query = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
        rows_data = [tuple(arrays[c][r] for c in range(len(columns))) for r in range(n_rows)]
        await self.executemany(query, rows_data)
        return f"INSERT 0 {n_rows}"


@pytest.mark.asyncio
async def test_bulk_insert_entities_keeps_uuid_shaped_names_as_str() -> None:
    """Mixed entity batches with a UUID-shaped name bind every VARCHAR2 column as str, never RAW bytes."""
    conn = _RecordingOracleConn(
        fetch_rows=[
            {"id": _UUID_ENTITY, "canonical_name": _UUID_NON_UTF8, "input_name": _UUID_NON_UTF8},
            {"id": _UUID_UNIT_A, "canonical_name": "Alice", "input_name": "Alice"},
        ]
    )
    ops = OracleOps()
    result = await ops.bulk_insert_entities(
        conn,
        "entities",
        _UUID_BANK,
        ["Alice", _UUID_NON_UTF8],
        [datetime.now(UTC), datetime.now(UTC)],
        ["person", _UUID_NON_UTF8],
    )

    assert len(conn.batch_calls) == 1
    _, batch = conn.batch_calls[0]
    assert [row["2"] for row in batch] == [_UUID_NON_UTF8, "Alice"]
    assert all(isinstance(row["1"], str) for row in batch)
    assert all(isinstance(row["2"], str) for row in batch)
    assert all(isinstance(row["4"], str) for row in batch)
    assert result[_UUID_NON_UTF8.lower()] == _UUID_ENTITY


@pytest.mark.asyncio
async def test_bulk_reassert_entities_preserves_raw_id_and_literal_text() -> None:
    """Entity reassertion binds id as RAW(16) bytes while keeping bank_id/name/kind as literal str."""
    conn = _RecordingOracleConn()
    ops = OracleOps()
    await ops.bulk_reassert_entities(
        conn,
        "entities",
        _UUID_BANK,
        [_UUID_ENTITY],
        [_UUID_NON_UTF8],
        ["concept"],
    )

    assert len(conn.batch_calls) == 1
    _, batch = conn.batch_calls[0]
    row = batch[0]
    assert row["1"] == uuid.UUID(_UUID_ENTITY).bytes
    assert row["2"] == _UUID_BANK
    assert row["3"] == _UUID_NON_UTF8
    assert row["4"] == "concept"


@pytest.mark.asyncio
async def test_document_chunk_and_fact_writes_preserve_uuid_text_and_raw_unit_id() -> None:
    """Document, chunk, and fact writes keep VARCHAR2/CLOB UUIDs as str and unit_id as RAW(16)."""
    conn = _RecordingOracleConn()
    ops = OracleOps()
    now = datetime.now(UTC)

    await ops.lock_document_for_write(conn, "documents", _UUID_NON_UTF8, _UUID_BANK)
    assert conn.single_calls[0][1] == (_UUID_NON_UTF8, _UUID_BANK)
    assert conn.single_calls[1][1] == (_UUID_NON_UTF8, _UUID_BANK)

    await ops.bulk_upsert_chunks(
        conn,
        "chunks",
        chunk_ids=[_UUID_NON_UTF8],
        document_ids=[_UUID_NON_UTF8],
        bank_ids=[_UUID_BANK],
        chunk_texts=[_UUID_NON_UTF8],
        chunk_indices=[0],
        content_hashes=[_UUID_NON_UTF8],
    )
    _, chunk_batch = conn.batch_calls[-1]
    assert chunk_batch[0] == {
        "1": _UUID_NON_UTF8,
        "2": _UUID_NON_UTF8,
        "3": _UUID_BANK,
        "4": _UUID_NON_UTF8,
        "5": 0,
        "6": _UUID_NON_UTF8,
    }

    unit_ids = await ops.insert_facts_batch(
        conn,
        bank_id=_UUID_BANK,
        fact_texts=[_UUID_NON_UTF8],
        embeddings=["[0.1]"],
        event_dates=[now],
        occurred_starts=[now],
        occurred_ends=[now],
        mentioned_ats=[now],
        contexts=[_UUID_NON_UTF8],
        fact_types=["world"],
        metadata_jsons=["{}"],
        chunk_ids=[_UUID_NON_UTF8],
        document_ids=[_UUID_NON_UTF8],
        tags_list=["[]"],
        observation_scopes_list=[None],
        text_signals_list=[_UUID_NON_UTF8],
        attachment_ids_list=["[]"],
    )
    _, fact_batch = conn.batch_calls[-1]
    row = fact_batch[0]
    assert row["1"] == uuid.UUID(unit_ids[0]).bytes
    assert row["2"] == _UUID_BANK
    assert row["3"] == _UUID_NON_UTF8
    assert row["9"] == _UUID_NON_UTF8
    assert row["12"] == _UUID_NON_UTF8
    assert row["13"] == _UUID_NON_UTF8
    assert row["16"] == _UUID_NON_UTF8


@pytest.mark.asyncio
async def test_links_queue_and_worker_ops_keep_bank_and_keys_literal() -> None:
    """Link inserts, graph-maintenance queue, and worker claim ops keep VARCHAR2 keys literal."""
    conn = _RecordingOracleConn(fetch_rows=[{"unit_id": _UUID_UNIT_A}])
    ops = OracleOps()
    now = datetime.now(UTC)

    await ops.bulk_insert_links(
        conn,
        "memory_links",
        [(_UUID_UNIT_A, _UUID_UNIT_B, "entity", 0.9, _UUID_ENTITY)],
        _UUID_BANK,
        "00000000-0000-0000-0000-000000000000",
    )
    link_args = conn.single_calls[-1][1]
    assert link_args[0] == uuid.UUID(_UUID_UNIT_A).bytes
    assert link_args[1] == uuid.UUID(_UUID_UNIT_B).bytes
    assert link_args[4] == uuid.UUID(_UUID_ENTITY).bytes
    assert link_args[5] == _UUID_BANK

    await ops.enqueue_graph_maintenance(conn, "graph_maintenance_queue", _UUID_BANK, [_UUID_UNIT_A])
    assert conn.batch_calls[-1][1][0]["1"] == _UUID_BANK
    assert conn.batch_calls[-1][1][0]["2"] == uuid.UUID(_UUID_UNIT_A).bytes

    await ops.claim_graph_maintenance_batch(conn, "graph_maintenance_queue", _UUID_BANK, 10, now, now)
    assert conn.batch_calls[-1][1][0]["2"] == _UUID_BANK
    assert conn.batch_calls[-1][1][0]["3"] == uuid.UUID(_UUID_UNIT_A).bytes

    await ops.finish_graph_maintenance_batch(conn, "graph_maintenance_queue", _UUID_BANK, [_UUID_UNIT_A], now)
    assert conn.batch_calls[-1][1][0]["1"] == _UUID_BANK
    assert conn.batch_calls[-1][1][0]["2"] == uuid.UUID(_UUID_UNIT_A).bytes

    await ops.mark_operations_processing(conn, "async_operations", _UUID_NON_UTF8, [_UUID_UNIT_A])
    assert conn.single_calls[-1][1][0] == _UUID_NON_UTF8

    await ops.fetch_foldable_retain_peers(conn, "async_operations", _UUID_BANK, _UUID_NON_UTF8, 5)
    assert conn.single_calls[-1][1][:2] == (_UUID_BANK, _UUID_NON_UTF8)


@pytest.mark.asyncio
async def test_entity_maintenance_ops_keep_uuid_bank_id_literal() -> None:
    """Posting restoration, recount claiming, and orphan pruning bind UUID-shaped bank_id as str."""
    conn = _RecordingOracleConn(fetch_rows=[{"id": _UUID_ENTITY, "entity_id": _UUID_ENTITY}])
    ops = OracleOps()

    restored = await ops.restore_entity_postings(
        conn, "unit_entities", "entities", _UUID_BANK, _UUID_UNIT_A, [_UUID_ENTITY]
    )
    assert restored == 1
    assert conn.single_calls[-1][1][0] == _UUID_BANK
    assert conn.batch_calls[-1][1][0]["1"] == uuid.UUID(_UUID_ENTITY).bytes
    assert conn.batch_calls[-1][1][0]["2"] == _UUID_BANK

    claimed = await ops.claim_entity_maintenance_batch(conn, "entity_recount_queue", _UUID_BANK, 10)
    assert claimed == [_UUID_ENTITY]
    assert conn.single_calls[-1][1][0] == _UUID_BANK
    assert conn.batch_calls[-1][1][0]["1"] == _UUID_BANK
    assert conn.batch_calls[-1][1][0]["2"] == uuid.UUID(_UUID_ENTITY).bytes

    await ops.prune_orphan_entities(conn, "entities", "unit_entities", _UUID_BANK, [_UUID_ENTITY])
    assert conn.single_calls[-1][1][0] == _UUID_BANK
