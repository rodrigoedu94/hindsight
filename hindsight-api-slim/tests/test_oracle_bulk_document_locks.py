"""Offline tests for Oracle bulk document helpers and memory delete locks (LIN-665).

Covers:
- ``OracleLiteralStr`` preservation for UUID-shaped ``bank_id`` and ``document_ids`` (scalar and list binds).
- Chunking at Oracle's 1,000-item ``IN`` list limit across bulk helpers.
- Deterministic Oracle row locking via PL/SQL ``executemany`` / ``lock_rows_in_id_order`` instead of
  unconsumed ``conn.execute("SELECT ... FOR UPDATE")`` calls.
- Global ascending ``memory_units.id`` lock order across >1,000 documents before link deletion on both
  Oracle and PostgreSQL.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

import pytest

from hindsight_api.engine.db.oracle import (
    OracleConnection,
    OracleLiteralStr,
    _convert_args,
    _convert_args_list,
    _rewrite_pg_to_oracle,
)
from hindsight_api.engine.memories.base import DocumentSelector
from hindsight_api.engine.memories.pg import documents, writes

UUID_BANK = "11111111-1111-1111-1111-111111111111"
_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
_NAMED_BIND = re.compile(r":([A-Za-z_]\w*)")
_PG_RESIDUE = re.compile(r"::\w+|\$\d+|\bpg_\w+|\bnow\(\)|\bregclass\b|\bregconfig\b|\bto_tsvector\b", re.IGNORECASE)


def _uuid_doc_ids(count: int) -> list[str]:
    return [str(uuid.UUID(int=0x20000000000000000000000000000000 + i)) for i in range(count)]


def _assert_clean_oracle_sql(sql: str) -> str:
    rewritten = _rewrite_pg_to_oracle(sql).query
    masked = _STRING_LITERAL.sub("''", rewritten)
    unbound = [n for n in _NAMED_BIND.findall(masked) if not re.fullmatch(r"ret_\d+", n)]
    assert unbound == [], f"unbound named binds {unbound} in {rewritten}"
    assert _PG_RESIDUE.findall(masked) == [], f"PG residue in {rewritten}"
    return rewritten


def _expand_oracle_binds(sql: str, args: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    rewritten = _assert_clean_oracle_sql(sql)
    converted = _convert_args(args)
    params = {str(i + 1): val for i, val in enumerate(converted)}
    literal_list_keys = frozenset(
        str(i + 1)
        for i, arg in enumerate(args)
        if isinstance(arg, (list, tuple)) and any(isinstance(item, OracleLiteralStr) for item in arg)
    )
    return OracleConnection._expand_any_lists(rewritten, params, literal_list_keys=literal_list_keys)


class _RecordingOracleConn:
    backend_type = "oracle"

    def __init__(self, fetch_handler: Any | None = None) -> None:
        self.events: list[tuple[str, str, tuple[Any, ...], dict[str, Any]]] = []
        self.executemany_calls: list[tuple[str, list[tuple[Any, ...]], list[tuple[Any, ...]]]] = []
        self._fetch_handler = fetch_handler

    def parse_json(self, raw: Any) -> Any:
        return json.loads(raw) if isinstance(raw, str) else raw

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        rewritten, expanded = _expand_oracle_binds(sql, args)
        self.events.append(("fetch", rewritten, args, expanded))
        if self._fetch_handler is not None:
            return self._fetch_handler(sql, args, expanded)
        return []

    async def execute(self, sql: str, *args: Any) -> str:
        rewritten, expanded = _expand_oracle_binds(sql, args)
        self.events.append(("execute", rewritten, args, expanded))
        return "OK 0"

    async def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        rewritten = _assert_clean_oracle_sql(sql)
        converted = _convert_args_list(rows)
        self.executemany_calls.append((rewritten, list(rows), converted))
        self.events.append(("executemany", rewritten, tuple(rows), {}))


class _RecordingPgConn:
    backend_type = "postgresql"

    def __init__(self, fetch_handler: Any | None = None) -> None:
        self.events: list[tuple[str, str, tuple[Any, ...]]] = []
        self._fetch_handler = fetch_handler

    def parse_json(self, raw: Any) -> Any:
        return json.loads(raw) if isinstance(raw, str) else raw

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.events.append(("fetch", sql, args))
        if self._fetch_handler is not None:
            return self._fetch_handler(sql, args)
        return []

    async def execute(self, sql: str, *args: Any) -> str:
        self.events.append(("execute", sql, args))
        return "OK 0"

    async def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        self.events.append(("executemany", sql, tuple(rows)))


class _RecordingOps:
    def __init__(self, sink: list[tuple[str, Any, list[str]]]) -> None:
        self._sink = sink

    async def delete_unit_links(self, _conn: Any, _table: str, bank_id: Any, unit_ids: list[str]) -> None:
        self._sink.append(("delete_unit_links", bank_id, list(unit_ids)))


def _assert_expanded_list_is_literal_str(expanded: dict[str, Any], expected_count: int) -> None:
    list_vals = [v for k, v in expanded.items() if k.startswith("any")]
    assert len(list_vals) >= expected_count
    assert all(isinstance(v, str) for v in list_vals), f"UUID-shaped doc id became {type(list_vals[0])}"


@pytest.mark.asyncio
async def test_select_document_ids_oracle_preserves_literal_binds_and_chunks() -> None:
    doc_ids = _uuid_doc_ids(1005)
    noisy = list(reversed(doc_ids)) + [doc_ids[0]]

    def _on_fetch(_sql: str, _args: tuple[Any, ...], expanded: dict[str, Any]) -> list[dict[str, Any]]:
        first = expanded["any0_0"]
        return [{"id": first}]

    conn = _RecordingOracleConn(_on_fetch)
    found = await documents.select_document_ids(
        conn=conn,
        fq_table=str,
        bank_id=UUID_BANK,
        selector=DocumentSelector(document_ids=noisy),
    )

    assert len(conn.events) == 2
    for kind, _sql, raw_args, expanded in conn.events:
        assert kind == "fetch"
        assert isinstance(raw_args[0], OracleLiteralStr)
        assert isinstance(expanded["1"], str)
        assert isinstance(raw_args[1], list)
        assert all(isinstance(d, OracleLiteralStr) for d in raw_args[1])
        assert len(raw_args[1]) <= 1000
    assert len(conn.events[0][2][1]) == 1000
    assert len(conn.events[1][2][1]) == 5
    _assert_expanded_list_is_literal_str(conn.events[0][3], 1000)
    _assert_expanded_list_is_literal_str(conn.events[1][3], 5)
    assert found == sorted([doc_ids[0], doc_ids[1000]])


@pytest.mark.asyncio
async def test_select_document_ids_postgres_keeps_plain_str() -> None:
    doc_ids = _uuid_doc_ids(2)
    conn = _RecordingPgConn(lambda _sql, args: [{"id": args[1][0]}])

    found = await documents.select_document_ids(
        conn=conn,
        fq_table=str,
        bank_id=UUID_BANK,
        selector=DocumentSelector(document_ids=doc_ids),
    )

    assert found == [doc_ids[0]]
    _, _sql, args = conn.events[0]
    assert type(args[0]) is str
    assert all(type(d) is str for d in args[1])


@pytest.mark.asyncio
async def test_lock_document_rows_oracle_uses_sorted_bank_scoped_plsql_executemany() -> None:
    doc_ids = _uuid_doc_ids(1002)
    noisy = list(reversed(doc_ids)) + [doc_ids[3]]
    conn = _RecordingOracleConn()

    await documents.lock_document_rows(conn=conn, fq_table=str, bank_id=UUID_BANK, document_ids=noisy)

    assert not any(kind == "execute" and "FOR UPDATE" in sql.upper() for kind, sql, _, _ in conn.events)
    assert len(conn.executemany_calls) == 2
    locked_raw: list[tuple[Any, ...]] = []
    for sql, raw_rows, converted_rows in conn.executemany_calls:
        assert "FROM documents WHERE id = :1 AND bank_id = :2 FOR UPDATE" in sql
        assert "NO_DATA_FOUND" in sql
        locked_raw.extend(raw_rows)
        assert all(isinstance(d, OracleLiteralStr) and isinstance(b, OracleLiteralStr) for d, b in raw_rows)
        assert all(isinstance(d, str) and isinstance(b, str) for d, b in converted_rows)
    assert [row[0] for row in locked_raw] == doc_ids
    assert len(conn.executemany_calls[0][1]) == 1000
    assert len(conn.executemany_calls[1][1]) == 2


@pytest.mark.asyncio
async def test_lock_document_rows_postgres_keeps_execute_order_by_for_update() -> None:
    doc_ids = _uuid_doc_ids(1002)
    conn = _RecordingPgConn()

    await documents.lock_document_rows(conn=conn, fq_table=str, bank_id=UUID_BANK, document_ids=list(reversed(doc_ids)))

    assert len(conn.events) == 2
    assert conn.events[0][0] == "execute" and "ORDER BY id FOR UPDATE" in conn.events[0][1]
    assert conn.events[0][2][1] == doc_ids[:1000]
    assert conn.events[1][2][1] == doc_ids[1000:]
    assert type(conn.events[0][2][0]) is str


@pytest.mark.asyncio
async def test_documents_source_units_oracle_preserves_literal_binds_and_chunks() -> None:
    doc_ids = _uuid_doc_ids(1003)

    def _on_fetch(_sql: str, args: tuple[Any, ...], _expanded: dict[str, Any]) -> list[dict[str, Any]]:
        if len(args[1]) == 1000:
            return [
                {"id": "00000000-0000-0000-0000-000000000010", "fact_type": "world"},
                {"id": "00000000-0000-0000-0000-000000000011", "fact_type": "observation"},
            ]
        return [{"id": "00000000-0000-0000-0000-000000000012", "fact_type": "experience"}]

    conn = _RecordingOracleConn(_on_fetch)
    result = await documents.documents_source_units(conn=conn, fq_table=str, bank_id=UUID_BANK, document_ids=doc_ids)

    assert len(conn.events) == 2
    for _kind, _sql, raw_args, expanded in conn.events:
        assert isinstance(raw_args[0], OracleLiteralStr)
        assert isinstance(expanded["1"], str)
        assert all(isinstance(d, OracleLiteralStr) for d in raw_args[1])
    _assert_expanded_list_is_literal_str(conn.events[0][3], 1000)
    _assert_expanded_list_is_literal_str(conn.events[1][3], 3)
    assert result.units_count == 3
    assert result.unit_ids == [
        "00000000-0000-0000-0000-000000000010",
        "00000000-0000-0000-0000-000000000012",
    ]


@pytest.mark.asyncio
async def test_delete_documents_rows_oracle_locks_globally_before_links_and_delete() -> None:
    doc_ids = _uuid_doc_ids(1002)
    high_mem = "00000000-0000-0000-0000-00000000ffff"
    low_mem = "00000000-0000-0000-0000-000000000001"
    order: list[Any] = []

    def _on_fetch(sql: str, args: tuple[Any, ...], _expanded: dict[str, Any]) -> list[dict[str, Any]]:
        if "FROM memory_units" in sql:
            order.append(("fetch_mem", len(args[1])))
            return [{"id": high_mem}] if len(args[1]) == 1000 else [{"id": low_mem}]
        if "file_storage_key" in sql:
            order.append(("fetch_docs", len(args[1])))
            return [{"id": args[1][0], "file_storage_key": f"k-{len(args[1])}"}]
        return []

    conn = _RecordingOracleConn(_on_fetch)
    ops = _RecordingOps(order)
    deleted = await documents.delete_documents_rows(
        conn=conn,
        ops=ops,
        fq_table=str,
        bank_id=UUID_BANK,
        document_ids=doc_ids,
        unit_ids=[high_mem, low_mem],
    )

    assert not any(kind == "execute" and "FOR UPDATE" in sql.upper() for kind, sql, _, _ in conn.events)
    assert len(conn.executemany_calls) == 1
    lock_sql, lock_rows, lock_converted = conn.executemany_calls[0]
    assert "FROM memory_units WHERE id = :1 FOR UPDATE" in lock_sql
    # Global ascending id order across >1000 document chunk boundary.
    assert [row[0] for row in lock_rows] == [low_mem, high_mem]
    assert all(isinstance(row[0], bytes) and len(row[0]) == 16 for row in lock_converted)

    # Lock happens before delete_unit_links, which happens before document deletes.
    lock_event_idx = next(i for i, ev in enumerate(conn.events) if ev[0] == "executemany")
    first_doc_delete_idx = next(
        i for i, ev in enumerate(conn.events) if ev[0] == "execute" and ev[1].startswith("DELETE FROM documents")
    )
    assert lock_event_idx < first_doc_delete_idx
    assert order == [
        ("fetch_mem", 1000),
        ("fetch_mem", 2),
        ("delete_unit_links", UUID_BANK, [high_mem, low_mem]),
        ("fetch_docs", 1000),
        ("fetch_docs", 2),
    ]
    assert isinstance(order[2][1], OracleLiteralStr)

    for kind, sql, raw_args, expanded in conn.events:
        if kind == "executemany":
            continue
        assert isinstance(raw_args[0], OracleLiteralStr), sql
        assert isinstance(expanded["1"], str), sql
        assert all(isinstance(d, OracleLiteralStr) for d in raw_args[1]), sql
        _assert_expanded_list_is_literal_str(expanded, len(raw_args[1]))

    assert deleted.deleted_ids == [doc_ids[0], doc_ids[1000]]
    assert deleted.file_storage_keys == ["k-1000", "k-2"]


@pytest.mark.asyncio
async def test_delete_documents_rows_postgres_locks_all_docs_once_before_links() -> None:
    doc_ids = _uuid_doc_ids(1002)
    events: list[tuple[str, Any, list[str]]] = []

    def _on_fetch(sql: str, args: tuple[Any, ...]) -> list[dict[str, Any]]:
        if "file_storage_key" in sql:
            return [{"id": args[1][0], "file_storage_key": None}]
        return []

    conn = _RecordingPgConn(_on_fetch)
    ops = _RecordingOps(events)
    await documents.delete_documents_rows(
        conn=conn,
        ops=ops,
        fq_table=str,
        bank_id=UUID_BANK,
        document_ids=doc_ids,
        unit_ids=["u1"],
    )

    assert conn.events[0][0] == "execute"
    assert "FROM memory_units WHERE bank_id = $1 AND document_id = ANY($2) ORDER BY id FOR UPDATE" in conn.events[0][1]
    assert conn.events[0][2][1] == doc_ids
    assert type(conn.events[0][2][0]) is str
    assert events == [("delete_unit_links", UUID_BANK, ["u1"])]
    delete_events = [ev for ev in conn.events if ev[0] == "execute" and ev[1].startswith("DELETE FROM documents")]
    assert [len(ev[2][1]) for ev in delete_events] == [1000, 2]


@pytest.mark.asyncio
async def test_lock_memories_for_delete_oracle_literal_binds_and_ordered_lock() -> None:
    high_mem = "00000000-0000-0000-0000-00000000ffff"
    low_mem = "00000000-0000-0000-0000-000000000001"
    doc_ids = _uuid_doc_ids(2)
    conn = _RecordingOracleConn(lambda _sql, _args, _exp: [{"id": high_mem}, {"id": low_mem}])

    await writes.lock_memories_for_delete(
        conn=conn, fq_table=str, bank_id=UUID_BANK, where="document_id = $2", arg=doc_ids[0]
    )
    await writes.lock_memories_for_delete(
        conn=conn, fq_table=str, bank_id=UUID_BANK, where="document_id = ANY($2)", arg=doc_ids
    )
    await writes.lock_memories_for_delete(
        conn=conn,
        fq_table=str,
        bank_id=UUID_BANK,
        where="id = ANY($2::uuid[])",
        arg=[uuid.UUID(low_mem), uuid.UUID(high_mem)],
    )

    assert not any(kind == "execute" for kind, _, _, _ in conn.events)
    fetch_events = [ev for ev in conn.events if ev[0] == "fetch"]
    assert len(fetch_events) == 3

    # Scalar document_id stays literal VARCHAR2.
    assert isinstance(fetch_events[0][2][0], OracleLiteralStr)
    assert isinstance(fetch_events[0][2][1], OracleLiteralStr)
    assert isinstance(fetch_events[0][3]["1"], str)
    assert isinstance(fetch_events[0][3]["2"], str)

    # List document_ids stay literal VARCHAR2 after ANY() expansion.
    assert isinstance(fetch_events[1][2][0], OracleLiteralStr)
    assert all(isinstance(d, OracleLiteralStr) for d in fetch_events[1][2][1])
    _assert_expanded_list_is_literal_str(fetch_events[1][3], 2)

    # UUID[] primary-key predicate keeps RAW(16) bytes while bank_id stays literal VARCHAR2.
    assert isinstance(fetch_events[2][2][0], OracleLiteralStr)
    assert isinstance(fetch_events[2][3]["1"], str)
    assert isinstance(fetch_events[2][3]["any0_0"], bytes) and len(fetch_events[2][3]["any0_0"]) == 16

    assert len(conn.executemany_calls) == 3
    for sql, raw_rows, _converted in conn.executemany_calls:
        assert "FROM memory_units WHERE id = :1 FOR UPDATE" in sql
        assert [row[0] for row in raw_rows] == [low_mem, high_mem]
