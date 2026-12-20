"""Oracle 26ai and PostgreSQL compatibility for bank transfer export and import.

Covers:
- ``_load_pages`` recursive CTE (Oracle rejects ``RECURSIVE``, requires an explicit
  CTE column list, and rejects CLOB ``name`` in the recursive member).
- ``OracleLiteralStr`` binding across scalar and ``ANY($N)`` ``VARCHAR2`` columns
  so UUID-shaped bank/document/page/mental-model ids are not coerced to ``RAW(16)``.
- Oracle observation export/import (``list[str]`` JSON ``source_memory_ids`` vs
  ``uuid.UUID`` ``unit_index``, plus ``observation_sources`` fallback) and archived
  memory ``entity_ids`` JSON decoding.
- ``executemany`` ``COALESCE(:N, created_at)`` timestamp input sizing for all-NULL batches.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from hindsight_api.engine.db import create_database_backend
from hindsight_api.engine.db.oracle import (
    OracleConnection,
    OracleLiteralStr,
    _convert_arg,
    _convert_row_from_oracle,
    _rewrite_pg_to_oracle_cached,
)
from hindsight_api.engine.memories.pg import transfer as pg_transfer
from hindsight_api.engine.transfer import export as export_mod
from hindsight_api.engine.transfer import importer as importer_mod
from hindsight_api.engine.transfer.schema import TransferPage

_NOW = datetime(2026, 12, 13, tzinfo=UTC)
_UUID_BANK = "550e8400-e29b-41d4-a716-446655440000"
_UUID_DOC = "660e8400-e29b-41d4-a716-446655440001"
_UUID_PAGE = "770e8400-e29b-41d4-a716-446655440002"
_UUID_MM = "880e8400-e29b-41d4-a716-446655440003"


class _CapturingConn:
    def __init__(self, rows: list[dict] | None = None, *, fetchval_results: list[object] | None = None) -> None:
        self.rows = rows or []
        self.fetchval_results = list(fetchval_results or [])
        self.calls: list[tuple[str, tuple]] = []
        self.executes: list[tuple[str, tuple]] = []
        self.executemany_calls: list[tuple[str, list]] = []

    async def fetch(self, query: str, *args):
        self.calls.append((query, args))
        return self.rows

    async def fetchval(self, query: str, *args):
        self.calls.append((query, args))
        return self.fetchval_results.pop(0) if self.fetchval_results else None

    async def execute(self, query: str, *args):
        self.executes.append((query, args))

    async def executemany(self, query: str, rows):
        self.executemany_calls.append((query, list(rows)))


def _page_row(page_id: str, parent_id: str | None, **overrides: object) -> dict:
    row: dict[str, object] = {
        "id": page_id,
        "parent_id": parent_id,
        "kind": "folder",
        "name": f"name-{page_id}",
        "mental_model_id": None,
        "sort_order": 0,
        "managed": 0,
        "created_at": _NOW,
        "updated_at": _NOW,
    }
    row.update(overrides)
    return row


def _load_pages_sql(rows: list[dict] | None = None, bank_id: str = _UUID_BANK) -> tuple[str, tuple, list]:
    conn = _CapturingConn(rows)
    pages = asyncio.run(export_mod._load_pages(conn, bank_id))
    [(query, args)] = conn.calls
    return query, args, pages


def _recursive_member(sql: str) -> str:
    """The CTE body after ``UNION ALL``, up to the CTE's closing parenthesis."""
    after_union = sql.split("UNION ALL", 1)[1]
    return after_union.split("\n        )", 1)[0]


def test_load_pages_rewrites_to_an_oracle_recursive_cte():
    query, args, _ = _load_pages_sql()

    oracle = " ".join(_rewrite_pg_to_oracle_cached(query, True).query.split())

    assert "RECURSIVE" not in oracle.upper()
    assert oracle.startswith("WITH tree (id, depth) AS (")
    assert "kp.*" not in oracle
    assert ":1" in oracle and "$1" not in oracle
    assert args == (_UUID_BANK,)
    assert isinstance(args[0], OracleLiteralStr)
    assert _convert_arg(args[0]) == _UUID_BANK


def test_load_pages_keeps_lobs_out_of_the_recursive_member():
    query, _, _ = _load_pages_sql()

    member = _recursive_member(query)

    assert re.search(r"\bname\b", member) is None
    assert "SELECT kp.id, t.depth + 1" in member


def test_load_pages_postgres_sql_stays_recursive():
    query, _, _ = _load_pages_sql()

    assert "WITH RECURSIVE tree (id, depth) AS (" in query


def test_load_pages_maps_oracle_shaped_rows():
    """Oracle returns ``managed`` as NUMBER(1); the typed page carries a bool."""
    rows = [
        _page_row("root", None, managed=1, sort_order=0),
        _page_row("leaf", "root", kind="page", managed=0, sort_order=3),
    ]

    _, _, pages = _load_pages_sql(rows)

    assert [(p.id, p.parent_id, p.kind, p.managed, p.sort_order) for p in pages] == [
        ("root", None, "folder", True, 0),
        ("leaf", "root", "page", False, 3),
    ]
    assert pages[1].name == "name-leaf"


@pytest.mark.parametrize(
    ("pg_sql", "oracle_prefix"),
    [
        ("WITH RECURSIVE t (id) AS (SELECT 1 FROM DUAL) SELECT id FROM t", "WITH t (id) AS"),
        ("with recursive t (id) as (select 1 from dual) select id from t", "WITH t (id) as"),
        ("WITH\n  RECURSIVE t (id) AS (SELECT 1 FROM DUAL) SELECT id FROM t", "WITH t (id) AS"),
    ],
)
def test_oracle_rewrite_drops_recursive_keyword(pg_sql, oracle_prefix):
    assert _rewrite_pg_to_oracle_cached(pg_sql, True).query.startswith(oracle_prefix)


def test_oracle_rewrite_leaves_non_recursive_ctes_alone():
    sql = "WITH recent AS (SELECT id FROM banks) SELECT id FROM recent"

    assert _rewrite_pg_to_oracle_cached(sql, True).query == sql


def test_expand_any_lists_preserves_literal_uuid_strings_and_converts_raw_uuids():
    query = "SELECT id FROM documents WHERE id IN (/*EXPAND:1*/) AND unit_id IN (/*EXPAND:2*/)"
    params = {"1": json.dumps([_UUID_DOC]), "2": json.dumps([_UUID_PAGE])}

    _, expanded = OracleConnection._expand_any_lists(query, params, literal_list_keys=frozenset({"1"}))

    assert expanded is not None
    assert expanded["any0_0"] == _UUID_DOC
    assert expanded["any1_0"] == uuid.UUID(_UUID_PAGE).bytes


def test_set_batch_clob_inputsizes_types_all_null_coalesce_timestamps(monkeypatch):
    class _FakeCursor:
        def __init__(self) -> None:
            self.sizes: dict[str, object] = {}

        def setinputsizes(self, **kwargs):
            self.sizes.update(kwargs)

    fake_oracledb = SimpleNamespace(DB_TYPE_CLOB="CLOB", DB_TYPE_TIMESTAMP_TZ="TSTZ")
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", lambda: fake_oracledb)
    cursor = _FakeCursor()
    sql = "UPDATE memory_units SET created_at = COALESCE(:2, created_at) WHERE id = :1"

    OracleConnection._set_batch_clob_inputsizes(cursor, [{"1": b"\x00" * 16, "2": None}], sql)

    assert cursor.sizes == {"2": "TSTZ"}


def test_convert_row_from_oracle_decodes_entity_ids_json_clob():
    row = _convert_row_from_oracle(["entity_ids"], (json.dumps([_UUID_PAGE]),))

    assert row == ([_UUID_PAGE],)


def test_restore_pages_binds_uuid_varchar_columns_as_oracle_literal_str():
    """Collision remapping generates a UUID string; every VARCHAR2 column must stay a string."""
    conn = _CapturingConn(fetchval_results=[1, None])
    pages = [
        TransferPage(id=_UUID_PAGE, parent_id=None, kind="folder", name=_UUID_DOC, sort_order=0, managed=True),
        TransferPage(
            id="child-page",
            parent_id=_UUID_PAGE,
            kind="page",
            name="Leaf",
            mental_model_id=_UUID_MM,
            sort_order=1,
            managed=False,
        ),
    ]

    assert asyncio.run(importer_mod._restore_pages(conn, _UUID_BANK, pages)) == 2

    probe_query, probe_args = conn.calls[0]
    assert "knowledge_pages" in probe_query
    assert isinstance(probe_args[0], OracleLiteralStr) and probe_args[0] == _UUID_PAGE
    assert isinstance(probe_args[1], OracleLiteralStr) and probe_args[1] == _UUID_BANK

    # Root collided and got remapped to a fresh uuid4 string; both inserts must wrap it.
    _, root_args = conn.executes[0]
    _, child_args = conn.executes[1]
    assert isinstance(root_args[0], OracleLiteralStr) and root_args[0] != _UUID_PAGE
    assert isinstance(root_args[1], OracleLiteralStr) and root_args[1] == _UUID_BANK
    assert isinstance(root_args[4], OracleLiteralStr) and root_args[4] == _UUID_DOC
    assert isinstance(child_args[2], OracleLiteralStr) and child_args[2] == root_args[0]
    assert isinstance(child_args[5], OracleLiteralStr) and child_args[5] == _UUID_MM


def test_apply_mental_model_derived_state_skips_pg_search_vector_and_wraps_ids_on_oracle(monkeypatch):
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    conn = _CapturingConn()
    config = SimpleNamespace(text_search_extension="vchord", text_search_extension_native_language="english")

    asyncio.run(importer_mod._apply_mental_model_derived_state(conn, _UUID_BANK, {_UUID_MM: [0.25, 0.5]}, config))

    [(sql, args)] = conn.executes
    assert "search_vector" not in sql
    assert isinstance(args[0], OracleLiteralStr) and args[0] == _UUID_BANK
    assert isinstance(args[1], OracleLiteralStr) and args[1] == _UUID_MM


def test_load_observations_matches_oracle_json_strings_and_junction_fallback(monkeypatch):
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    src_a = uuid.UUID("11111111-1111-1111-1111-111111111111")
    src_b = uuid.UUID("22222222-2222-2222-2222-222222222222")
    obs_a = uuid.UUID("33333333-3333-3333-3333-333333333333")
    obs_b = uuid.UUID("44444444-4444-4444-4444-444444444444")

    class _ObsConn:
        def __init__(self) -> None:
            self.calls: list[tuple[str, tuple]] = []

        async def fetch(self, query: str, *args):
            self.calls.append((query, args))
            if "observation_sources" in query:
                return [{"observation_id": obs_b, "source_id": src_b}]
            return [
                {
                    "id": obs_a,
                    "text": "from json clob",
                    "tags": [],
                    "created_at": _NOW,
                    "event_date": _NOW,
                    "occurred_start": None,
                    "occurred_end": None,
                    "mentioned_at": _NOW,
                    "observation_scopes": None,
                    "proof_count": 1,
                    "source_memory_ids": [str(src_a)],
                },
                {
                    "id": obs_b,
                    "text": "from junction fallback",
                    "tags": [],
                    "created_at": _NOW,
                    "event_date": _NOW,
                    "occurred_start": None,
                    "occurred_end": None,
                    "mentioned_at": _NOW,
                    "observation_scopes": None,
                    "proof_count": 1,
                    "source_memory_ids": None,
                },
            ]

    conn = _ObsConn()
    unit_index = {
        src_a: export_mod._UnitLocation(document_id=_UUID_DOC, ordinal=0),
        src_b: export_mod._UnitLocation(document_id=_UUID_DOC, ordinal=1),
    }

    observations = asyncio.run(
        pg_transfer.load_observations(conn=conn, fq_table=lambda t: t, bank_id=_UUID_BANK, unit_index=unit_index)
    )

    assert len(observations) == 2
    assert observations[0].sources[0].fact_index == 0
    assert observations[1].sources[0].fact_index == 1
    assert isinstance(conn.calls[0][1][0], OracleLiteralStr)


def test_link_observation_sources_populates_source_memory_ids_on_oracle():
    conn = _CapturingConn()
    ops = SimpleNamespace(uses_observation_sources_table=True)
    obs_id = uuid.UUID("33333333-3333-3333-3333-333333333333")
    src_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
    links = [pg_transfer._ObservationLinks(observation_id=obs_id, source_ids=[src_id], proof_count=1)]

    asyncio.run(pg_transfer._link_observation_sources(conn, ops, lambda t: t, _UUID_BANK, links))

    assert len(conn.executemany_calls) == 2
    update_sql, update_rows = conn.executemany_calls[1]
    assert "source_memory_ids = $1" in update_sql
    assert update_rows[0][0] == [str(src_id)]
    assert isinstance(update_rows[0][3], OracleLiteralStr)


async def _load_seeded_tree(backend) -> tuple[list, dict[str, str]]:
    """Seed a three-level tree under a UUID bank_id plus another bank's folder, then read it back.

    Roots: ``b`` (sort 0) and ``a`` (sort 1); ``c`` under ``a``; page ``g`` under ``c``.
    """
    bank, other = str(uuid.uuid4()), str(uuid.uuid4())
    ids = {key: str(uuid.uuid4()) for key in ("a", "b", "c", "g", "x")}
    nodes = [
        (OracleLiteralStr(ids["a"]), OracleLiteralStr(bank), None, "folder", "A", 1, True),
        (OracleLiteralStr(ids["b"]), OracleLiteralStr(bank), None, "folder", "B", 0, False),
        (OracleLiteralStr(ids["c"]), OracleLiteralStr(bank), OracleLiteralStr(ids["a"]), "folder", "C", 0, False),
        (OracleLiteralStr(ids["g"]), OracleLiteralStr(bank), OracleLiteralStr(ids["c"]), "page", "G", 0, False),
        (OracleLiteralStr(ids["x"]), OracleLiteralStr(other), None, "folder", "elsewhere", 0, False),
    ]
    try:
        async with backend.acquire() as conn:
            for bank_id in (bank, other):
                await conn.execute(
                    "INSERT INTO banks (bank_id, name) VALUES ($1, $2)",
                    OracleLiteralStr(bank_id),
                    OracleLiteralStr(bank_id),
                )
            for node in nodes:
                await conn.execute(
                    "INSERT INTO knowledge_pages (id, bank_id, parent_id, kind, name, sort_order, managed) "
                    "VALUES ($1, $2, $3, $4, $5, $6, $7)",
                    *node,
                )
            return await export_mod._load_pages(conn, bank), ids
    finally:
        async with backend.acquire() as conn:
            for bank_id in (bank, other):
                await conn.execute("DELETE FROM knowledge_pages WHERE bank_id = $1", OracleLiteralStr(bank_id))
                await conn.execute("DELETE FROM banks WHERE bank_id = $1", OracleLiteralStr(bank_id))


def _assert_parents_first_tree(pages: list, ids: dict[str, str]) -> None:
    assert [p.id for p in pages] == [ids["b"], ids["a"], ids["c"], ids["g"]]
    by_id = {p.id: p for p in pages}
    assert by_id[ids["g"]].parent_id == ids["c"]
    assert by_id[ids["g"]].kind == "page"
    assert by_id[ids["a"]].managed is True
    assert by_id[ids["c"]].name == "C"


async def _run_against(backend_type: str, url: str) -> None:
    backend = create_database_backend(backend_type)
    await backend.initialize(url, min_size=1, max_size=2)
    try:
        _assert_parents_first_tree(*await _load_seeded_tree(backend))
    finally:
        await backend.shutdown()


@pytest.mark.asyncio
async def test_load_pages_on_postgres_reads_the_bank_tree_parents_first(pg0_db_url):
    await _run_against("postgresql", pg0_db_url)


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_load_pages_on_oracle_reads_the_bank_tree_parents_first(oracle_db_url, monkeypatch):
    """The real Oracle schema: ``name`` is a CLOB, ``WITH RECURSIVE`` raised ORA-02000, and UUID bank_id stays VARCHAR2."""
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    await _run_against("oracle", oracle_db_url)
