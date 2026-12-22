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
_LOW_MEM = "00000000-0000-0000-0000-000000000001"
_HIGH_MEM = "00000000-0000-0000-0000-00000000ffff"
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
    params = {str(i + 1): val for i, val in enumerate(_convert_args(args))}
    literal_list_keys = frozenset(
        str(i + 1)
        for i, arg in enumerate(args)
        if isinstance(arg, (list, tuple)) and any(isinstance(item, OracleLiteralStr) for item in arg)
    )
    return OracleConnection._expand_any_lists(rewritten, params, literal_list_keys=literal_list_keys)


class _RecordingConn:
    def __init__(self, backend_type: str, fetch_handler: Any | None = None) -> None:
        self.backend_type = backend_type
        self.events: list[tuple[str, str, tuple[Any, ...], dict[str, Any]]] = []
        self.executemany_calls: list[tuple[str, list[tuple[Any, ...]], list[tuple[Any, ...]]]] = []
        self._fetch_handler = fetch_handler

    def parse_json(self, raw: Any) -> Any:
        return json.loads(raw) if isinstance(raw, str) else raw

    def _record(self, kind: str, sql: str, args: tuple[Any, ...]) -> dict[str, Any]:
        rewritten, expanded = _expand_oracle_binds(sql, args) if self.backend_type == "oracle" else (sql, {})
        self.events.append((kind, rewritten, args, expanded))
        return expanded

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        expanded = self._record("fetch", sql, args)
        return self._fetch_handler(sql, args, expanded) if self._fetch_handler is not None else []

    async def execute(self, sql: str, *args: Any) -> str:
        self._record("execute", sql, args)
        return "OK 0"

    async def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        rewritten = _assert_clean_oracle_sql(sql) if self.backend_type == "oracle" else sql
        converted = _convert_args_list(rows) if self.backend_type == "oracle" else []
        self.executemany_calls.append((rewritten, list(rows), converted))
        self.events.append(("executemany", rewritten, tuple(rows), {}))


class _RecordingOps:
    def __init__(self, sink: list[Any]) -> None:
        self._sink = sink

    async def delete_unit_links(self, _conn: Any, _table: str, bank_id: Any, unit_ids: list[str]) -> None:
        self._sink.append(("delete_unit_links", bank_id, list(unit_ids)))


def _event_index(conn: _RecordingConn, predicate: Any) -> int:
    return next(i for i, ev in enumerate(conn.events) if predicate(ev))


def _assert_expanded_list_is_literal_str(expanded: dict[str, Any], expected_count: int) -> None:
    list_vals = [v for k, v in expanded.items() if k.startswith("any")]
    assert len(list_vals) >= expected_count
    assert all(isinstance(v, str) for v in list_vals), f"UUID-shaped doc id became {type(list_vals[0])}"


def _assert_oracle_bulk_event(event: tuple[str, str, tuple[Any, ...], dict[str, Any]], expected_len: int) -> None:
    _kind, sql, raw_args, expanded = event
    assert isinstance(raw_args[0], OracleLiteralStr), sql
    assert isinstance(expanded["1"], str), sql
    assert isinstance(raw_args[1], list)
    assert len(raw_args[1]) == expected_len
    assert all(isinstance(d, OracleLiteralStr) for d in raw_args[1]), sql
    _assert_expanded_list_is_literal_str(expanded, expected_len)


def _assert_bulk_events_oracle(conn: _RecordingConn) -> None:
    for ev in conn.events:
        if ev[0] != "executemany":
            _assert_oracle_bulk_event(ev, len(ev[2][1]))


def _assert_no_execute_for_update(conn: _RecordingConn) -> None:
    assert not any(kind == "execute" and "FOR UPDATE" in sql.upper() for kind, sql, _, _ in conn.events)


def _assert_raw16_bytes(value: Any) -> None:
    assert isinstance(value, bytes)
    assert len(value) == 16


def _assert_literal_pair_rows(raw_rows: list[tuple[Any, ...]], converted_rows: list[tuple[Any, ...]]) -> None:
    assert all(isinstance(doc_id, OracleLiteralStr) for doc_id, _ in raw_rows)
    assert all(isinstance(bank_id, OracleLiteralStr) for _, bank_id in raw_rows)
    assert all(isinstance(doc_id, str) for doc_id, _ in converted_rows)
    assert all(isinstance(bank_id, str) for _, bank_id in converted_rows)


def _assert_oracle_memory_lock(conn: _RecordingConn, expected_ids: list[str], *, check_raw16: bool = False) -> None:
    assert len(conn.executemany_calls) == 1
    lock_sql, lock_rows, lock_converted = conn.executemany_calls[0]
    assert "FROM memory_units WHERE id = :1 FOR UPDATE" in lock_sql
    assert [row[0] for row in lock_rows] == expected_ids
    if check_raw16:
        for row in lock_converted:
            _assert_raw16_bytes(row[0])


@pytest.mark.asyncio
async def test_select_document_ids_oracle_preserves_literal_binds_and_chunks() -> None:
    doc_ids = _uuid_doc_ids(1005)
    noisy = list(reversed(doc_ids)) + [doc_ids[0]]
    conn = _RecordingConn("oracle", lambda _sql, _args, exp: [{"id": exp["any0_0"]}])

    found = await documents.select_document_ids(
        conn=conn, fq_table=str, bank_id=UUID_BANK, selector=DocumentSelector(document_ids=noisy)
    )

    assert [ev[0] for ev in conn.events] == ["fetch", "fetch"]
    _assert_oracle_bulk_event(conn.events[0], 1000)
    _assert_oracle_bulk_event(conn.events[1], 5)
    assert found == sorted([doc_ids[0], doc_ids[1000]])


@pytest.mark.asyncio
async def test_select_document_ids_postgres_keeps_plain_str() -> None:
    doc_ids = _uuid_doc_ids(2)
    conn = _RecordingConn("postgresql", lambda _sql, args, _exp: [{"id": args[1][0]}])

    found = await documents.select_document_ids(
        conn=conn, fq_table=str, bank_id=UUID_BANK, selector=DocumentSelector(document_ids=doc_ids)
    )

    assert found == [doc_ids[0]]
    args = conn.events[0][2]
    assert type(args[0]) is str
    assert all(type(d) is str for d in args[1])


@pytest.mark.asyncio
async def test_lock_document_rows_oracle_uses_sorted_bank_scoped_plsql_executemany() -> None:
    doc_ids = _uuid_doc_ids(1002)
    noisy = list(reversed(doc_ids)) + [doc_ids[3]]
    conn = _RecordingConn("oracle")

    await documents.lock_document_rows(conn=conn, fq_table=str, bank_id=UUID_BANK, document_ids=noisy)

    _assert_no_execute_for_update(conn)
    assert [len(raw_rows) for _, raw_rows, _ in conn.executemany_calls] == [1000, 2]
    locked_raw: list[tuple[Any, ...]] = []
    for sql, raw_rows, converted_rows in conn.executemany_calls:
        assert "FROM documents WHERE id = :1 AND bank_id = :2 FOR UPDATE" in sql
        assert "NO_DATA_FOUND" in sql
        _assert_literal_pair_rows(raw_rows, converted_rows)
        locked_raw.extend(raw_rows)
    assert [row[0] for row in locked_raw] == doc_ids


@pytest.mark.asyncio
async def test_lock_document_rows_postgres_keeps_execute_order_by_for_update() -> None:
    doc_ids = _uuid_doc_ids(1002)
    conn = _RecordingConn("postgresql")

    await documents.lock_document_rows(conn=conn, fq_table=str, bank_id=UUID_BANK, document_ids=list(reversed(doc_ids)))

    assert len(conn.events) == 2
    assert conn.events[0][0] == "execute"
    assert "ORDER BY id FOR UPDATE" in conn.events[0][1]
    assert conn.events[0][2][1] == doc_ids[:1000]
    assert conn.events[1][2][1] == doc_ids[1000:]
    assert type(conn.events[0][2][0]) is str


@pytest.mark.asyncio
async def test_documents_source_units_oracle_preserves_literal_binds_and_chunks() -> None:
    doc_ids = _uuid_doc_ids(1003)

    def _on_fetch(_sql: str, args: tuple[Any, ...], _exp: dict[str, Any]) -> list[dict[str, Any]]:
        if len(args[1]) == 1000:
            return [
                {"id": "00000000-0000-0000-0000-000000000010", "fact_type": "world"},
                {"id": "00000000-0000-0000-0000-000000000011", "fact_type": "observation"},
            ]
        return [{"id": "00000000-0000-0000-0000-000000000012", "fact_type": "experience"}]

    conn = _RecordingConn("oracle", _on_fetch)
    result = await documents.documents_source_units(conn=conn, fq_table=str, bank_id=UUID_BANK, document_ids=doc_ids)

    assert len(conn.events) == 2
    _assert_oracle_bulk_event(conn.events[0], 1000)
    _assert_oracle_bulk_event(conn.events[1], 3)
    assert result.units_count == 3
    assert result.unit_ids == ["00000000-0000-0000-0000-000000000010", "00000000-0000-0000-0000-000000000012"]


@pytest.mark.asyncio
async def test_delete_documents_rows_oracle_locks_globally_before_links_and_delete() -> None:
    doc_ids = _uuid_doc_ids(1002)
    order: list[Any] = []

    def _on_fetch(sql: str, args: tuple[Any, ...], _exp: dict[str, Any]) -> list[dict[str, Any]]:
        size = len(args[1])
        if "FROM memory_units" in sql:
            order.append(("fetch_mem", size))
            return [{"id": _HIGH_MEM if size == 1000 else _LOW_MEM}]
        if "file_storage_key" in sql:
            order.append(("fetch_docs", size))
            return [{"id": args[1][0], "file_storage_key": f"k-{size}"}]
        return []

    conn = _RecordingConn("oracle", _on_fetch)
    deleted = await documents.delete_documents_rows(
        conn=conn,
        ops=_RecordingOps(order),
        fq_table=str,
        bank_id=UUID_BANK,
        document_ids=doc_ids,
        unit_ids=[_HIGH_MEM, _LOW_MEM],
    )

    _assert_no_execute_for_update(conn)
    _assert_oracle_memory_lock(conn, [_LOW_MEM, _HIGH_MEM], check_raw16=True)
    assert _event_index(conn, lambda ev: ev[0] == "executemany") < _event_index(
        conn, lambda ev: ev[0] == "execute" and ev[1].startswith("DELETE FROM documents")
    )
    assert order == [
        ("fetch_mem", 1000),
        ("fetch_mem", 2),
        ("delete_unit_links", UUID_BANK, [_HIGH_MEM, _LOW_MEM]),
        ("fetch_docs", 1000),
        ("fetch_docs", 2),
    ]
    assert isinstance(order[2][1], OracleLiteralStr)
    _assert_bulk_events_oracle(conn)
    assert deleted.deleted_ids == [doc_ids[0], doc_ids[1000]]
    assert deleted.file_storage_keys == ["k-1000", "k-2"]


@pytest.mark.asyncio
async def test_delete_documents_rows_postgres_locks_all_docs_once_before_links() -> None:
    doc_ids = _uuid_doc_ids(1002)
    link_calls: list[Any] = []
    conn = _RecordingConn(
        "postgresql",
        lambda sql, args, _exp: [{"id": args[1][0], "file_storage_key": None}] if "file_storage_key" in sql else [],
    )
    await documents.delete_documents_rows(
        conn=conn, ops=_RecordingOps(link_calls), fq_table=str, bank_id=UUID_BANK, document_ids=doc_ids, unit_ids=["u1"]
    )

    first = conn.events[0]
    assert first[0] == "execute"
    assert "FROM memory_units WHERE bank_id = $1 AND document_id = ANY($2) ORDER BY id FOR UPDATE" in first[1]
    assert first[2][1] == doc_ids
    assert type(first[2][0]) is str
    assert link_calls == [("delete_unit_links", UUID_BANK, ["u1"])]
    delete_events = [ev for ev in conn.events if ev[0] == "execute" and ev[1].startswith("DELETE FROM documents")]
    assert [len(ev[2][1]) for ev in delete_events] == [1000, 2]


def _assert_memory_predicate_binds(mode: str, raw_args: tuple[Any, ...], expanded: dict[str, Any]) -> None:
    assert isinstance(raw_args[0], OracleLiteralStr)
    assert isinstance(expanded["1"], str)
    if mode == "scalar_doc":
        assert isinstance(raw_args[1], OracleLiteralStr)
        assert isinstance(expanded["2"], str)
    elif mode == "list_docs":
        assert all(isinstance(d, OracleLiteralStr) for d in raw_args[1])
        _assert_expanded_list_is_literal_str(expanded, 2)
    else:
        _assert_raw16_bytes(expanded["any0_0"])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["scalar_doc", "list_docs", "uuid_pk"])
async def test_lock_memories_for_delete_oracle_literal_binds_and_ordered_lock(mode: str) -> None:
    doc_ids = _uuid_doc_ids(2)
    where, arg = {
        "scalar_doc": ("document_id = $2", doc_ids[0]),
        "list_docs": ("document_id = ANY($2)", doc_ids),
        "uuid_pk": ("id = ANY($2::uuid[])", [uuid.UUID(_LOW_MEM), uuid.UUID(_HIGH_MEM)]),
    }[mode]
    conn = _RecordingConn("oracle", lambda _sql, _args, _exp: [{"id": _HIGH_MEM}, {"id": _LOW_MEM}])

    await writes.lock_memories_for_delete(conn=conn, fq_table=str, bank_id=UUID_BANK, where=where, arg=arg)

    assert not any(ev[0] == "execute" for ev in conn.events)
    fetch_events = [ev for ev in conn.events if ev[0] == "fetch"]
    assert len(fetch_events) == 1
    _assert_memory_predicate_binds(mode, fetch_events[0][2], fetch_events[0][3])
    _assert_oracle_memory_lock(conn, [_LOW_MEM, _HIGH_MEM])


@pytest.mark.parametrize("backend", ["oracle", "postgresql"])
async def test_delete_binds_uuid_shaped_bank_and_document_as_text(backend: str) -> None:
    conn = _RecordingConn(backend)
    doc_id = _uuid_doc_ids(1)[0]
    await writes.delete_document(conn=conn, fq_table=str, bank_id=UUID_BANK, document_id=doc_id)
    await writes.delete_observations(conn=conn, fq_table=str, bank_id=UUID_BANK)

    deletes = [event for event in conn.events if event[1].startswith("DELETE")]
    assert len(deletes) == 2
    if backend == "oracle":
        assert deletes[0][3] == {"1": doc_id, "2": UUID_BANK}
        assert deletes[1][3] == {"1": UUID_BANK}
    else:
        assert deletes[0][2] == (doc_id, UUID_BANK)
        assert deletes[1][2] == (UUID_BANK,)
        assert all(type(arg) is str for event in deletes for arg in event[2])


@pytest.mark.parametrize("backend", ["oracle", "postgresql"])
async def test_edit_keeps_uuid_shaped_bank_textual_for_update_and_link_cleanup(backend, monkeypatch):
    conn = _RecordingConn(backend)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: backend == "oracle")
    await writes.apply_edit(
        conn=conn,
        fq_table=str,
        bank_id=UUID_BANK,
        unit_id=_LOW_MEM,
        text="updated",
        context=None,
        fact_type="world",
        occurred_start=None,
        occurred_end=None,
        event_date=None,
        mentioned_at=None,
        entity_ids=None,
    )
    update, links = conn.events
    if backend == "oracle":
        assert update[3]["1"] == uuid.UUID(_LOW_MEM).bytes
        assert update[3]["2"] == links[3]["2"] == UUID_BANK
    else:
        assert update[2][:2] == (_LOW_MEM, UUID_BANK)
        assert links[2][1] == UUID_BANK
        assert type(update[2][1]) is str


async def test_oracle_stale_observation_sweep_keeps_bank_text_and_memory_ids_raw() -> None:
    source, observation = uuid.UUID(_LOW_MEM), uuid.UUID(_HIGH_MEM)
    conn = _RecordingConn("oracle", lambda *_: [{"id": observation, "source_memory_ids": [source]}])
    count = await writes.delete_stale_observations(
        conn=conn, ops=None, fq_table=str, bank_id=UUID_BANK, fact_ids=[source]
    )
    assert count == 1
    reads = [params for kind, _, _, params in conn.events if kind == "fetch"]
    history = [params for _, sql, _, params in conn.events if "observation_history" in sql.lower()]
    assert len(reads) == 2
    assert all(set(params.values()) == {UUID_BANK, source.bytes} for params in reads)
    assert len(history) == 1
    assert set(history[0].values()) == {UUID_BANK, observation.bytes}
