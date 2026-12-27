"""Deterministic regression tests for Oracle 26ai transfer/export review blockers.

Covers:
1. UUID-shaped ``bank_id`` staying ``VARCHAR2`` (``str``, never 16-byte ``RAW``) through the
   real ``OracleConnection`` adapter on export (``bank_exists_on_conn`` / ``stream_export_bank``)
   and bank creation without ``bank_config`` (``create_bank_row_on_conn`` / ``import_bank``).
2. Reconciling Oracle's ``observation_sources`` junction table with ``memory_units.source_memory_ids``
   so legacy observations (junction=[A], JSON=NULL) folded by Oracle consolidation
   (junction=[A, B], JSON=[B]) export both A and B without breaking PostgreSQL.
3. Token-aware CTE modifier rewriting (``WITH RECURSIVE``, ``AS MATERIALIZED``) preserving
   single-quoted literals (including ``''`` escapes), double-quoted identifiers, and
   ``--`` / ``/* ... */`` comments while still matching comments between ``WITH`` and ``RECURSIVE``.
"""

from __future__ import annotations

import asyncio
import io
import json
import uuid
import zipfile
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from hindsight_api.engine.consolidation.consolidator import _TemporalBounds
from hindsight_api.engine.db._oracle_query_helpers import rewrite_cte_clauses
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleBackend, OracleConnection, _rewrite_pg_to_oracle_cached
from hindsight_api.engine.memories.ora import consolidation as ora_consolidation
from hindsight_api.engine.memories.pg import transfer as pg_transfer
from hindsight_api.engine.retain import bank_utils
from hindsight_api.engine.transfer import export as export_mod
from hindsight_api.engine.transfer import importer as importer_mod
from hindsight_api.engine.transfer.schema import SCHEMA_VERSION, TransferManifest, TransferScope, TransferScopeManifest

_NOW = datetime(2026, 12, 13, tzinfo=UTC)
_UUID_BANK = "550e8400-e29b-41d4-a716-446655440000"
_UUID_DOC = "660e8400-e29b-41d4-a716-446655440001"
_UUID_PAGE = "770e8400-e29b-41d4-a716-446655440002"
_PAGE_DESC = [
    ("ID",),
    ("PARENT_ID",),
    ("KIND",),
    ("NAME",),
    ("MENTAL_MODEL_ID",),
    ("SORT_ORDER",),
    ("MANAGED",),
    ("CREATED_AT",),
    ("UPDATED_AT",),
]


class _SimulatedOracleCursor:
    """Simulated oracledb AsyncCursor recording every rewritten SQL statement and bound params."""

    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state
        self.description: list[tuple[str, ...]] | None = None
        self._rows: list[tuple[Any, ...]] = []
        self.arraysize = 100
        self.prefetchrows = 100
        self.rowcount = 0

    def setinputsizes(self, **_kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        captured_params = dict(params) if params is not None else None
        self._state["executed"].append((query, captured_params))
        desc, rows, rowcount = self._state["handler"](query, captured_params)
        self.description = desc
        self._rows = list(rows)
        self.rowcount = rowcount

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows.pop(0) if self._rows else None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        rows = list(self._rows)
        self._rows.clear()
        return rows


class _SimulatedRawOracleConn:
    """Minimal raw oracledb async connection backed by ``_SimulatedOracleCursor``."""

    def __init__(self, handler: Any) -> None:
        self.version = "23.26.4.1.0"
        self.call_timeout = 0
        self.state: dict[str, Any] = {"executed": [], "handler": handler}

    def cursor(self) -> _SimulatedOracleCursor:
        return _SimulatedOracleCursor(self.state)


class _SingleConnOracleBackend(OracleBackend):
    """Fake OracleBackend wrapping one real ``OracleConnection`` for transfer entrypoints."""

    def __init__(self, conn: OracleConnection) -> None:
        super().__init__()
        self.conn = conn
        self._ops = OracleOps()

    @property
    def ops(self) -> OracleOps:
        return self._ops

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


def _fake_oracledb_module() -> SimpleNamespace:
    return SimpleNamespace(
        DB_TYPE_CLOB="CLOB",
        DB_TYPE_BLOB="BLOB",
        DB_TYPE_VARCHAR="VARCHAR",
        DB_TYPE_TIMESTAMP_TZ="TSTZ",
        DB_TYPE_NUMBER="NUMBER",
        DatabaseError=RuntimeError,
    )


def _assert_uuid_str_param(params: dict[str, Any] | None, key: str, expected: str = _UUID_BANK) -> None:
    assert params is not None
    assert isinstance(params[key], str) and params[key] == expected


def _minimal_data_only_bank_archive(source_bank_id: str) -> bytes:
    """Build a valid whole-bank ZIP archive without ``bank_config`` (no ``banks.json``)."""
    buf = io.BytesIO()
    manifest = TransferManifest(
        schema_version=SCHEMA_VERSION,
        source_bank_id=source_bank_id,
        exported_at=_NOW,
        archive_type="bank",
        scope=TransferScopeManifest(data=True, bank_config=False, history=False),
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("manifest.json", manifest.model_dump_json())
        zf.writestr("knowledge_pages.json", "[]")
    return buf.getvalue()


def _export_query_handler(
    query: str, params: dict[str, Any] | None
) -> tuple[list[tuple[str]], list[tuple[Any, ...]], int]:
    upper = query.upper()
    if "SELECT 1 FROM BANKS WHERE BANK_ID = :1" in upper:
        _assert_uuid_str_param(params, "1")
        return [("1",)], [(1,)], 1
    if "FROM KNOWLEDGE_PAGES" in upper:
        assert "RECURSIVE" not in upper
        _assert_uuid_str_param(params, "1")
        return _PAGE_DESC, [(_UUID_PAGE, None, "folder", "Root", None, 0, 1, _NOW, _NOW)], 1
    return [], [], 0


class _ImportWithoutConfigHandler:
    """Cursor handler asserting VARCHAR2 bank_id binds throughout bank creation without bank_config."""

    def __init__(self) -> None:
        self.stored_internal_id: bytes | None = None

    def __call__(
        self, query: str, params: dict[str, Any] | None
    ) -> tuple[list[tuple[str]], list[tuple[Any, ...]], int]:
        upper = query.upper().strip()
        if upper.startswith("SAVEPOINT "):
            return [], [], 0
        if "SELECT 1 FROM BANKS WHERE BANK_ID = :1" in upper or "SELECT 1 FROM BANK_ALIASES WHERE ALIAS = :1" in upper:
            _assert_uuid_str_param(params, "1")
            return [("1",)], [], 0
        if "INSERT INTO BANKS" in upper:
            return self._handle_bank_insert(params)
        if "SELECT INTERNAL_ID FROM BANKS WHERE BANK_ID = :1" in upper:
            _assert_uuid_str_param(params, "1")
            assert self.stored_internal_id is not None
            return [("INTERNAL_ID", "DB_TYPE_RAW")], [(self.stored_internal_id,)], 1
        return [], [], 0

    def _handle_bank_insert(self, params: dict[str, Any] | None) -> tuple[list[tuple[str]], list[tuple[Any, ...]], int]:
        _assert_uuid_str_param(params, "1")
        _assert_uuid_str_param(params, "2")
        assert params is not None and isinstance(params["5"], bytes) and len(params["5"]) == 16
        self.stored_internal_id = params["5"]
        return [], [], 1


class _OracleObservationStoreConn:
    """In-memory Oracle memory_units + observation_sources store for consolidation -> export tests."""

    def __init__(self, obs_id: uuid.UUID, initial_source: uuid.UUID) -> None:
        self.unit: dict[str, Any] = {
            "id": obs_id,
            "bank_id": _UUID_BANK,
            "text": "User drinks coffee",
            "tags": [],
            "created_at": _NOW,
            "event_date": _NOW,
            "occurred_start": None,
            "occurred_end": None,
            "mentioned_at": _NOW,
            "observation_scopes": None,
            "proof_count": 1,
            "source_memory_ids": None,
        }
        self.junction: list[tuple[uuid.UUID, uuid.UUID]] = [(obs_id, initial_source)]

    async def fetchrow(self, query: str, *_args: Any) -> dict[str, Any] | None:
        if "FOR UPDATE" in query:
            return {"text": self.unit["text"], "source_memory_ids": self.unit["source_memory_ids"]}
        return None

    async def execute_rows_affected(self, query: str, *args: Any) -> int:
        assert "UPDATE memory_units" in query
        self.unit["text"] = args[0]
        self.unit["source_memory_ids"] = [str(sid) for sid in args[1]]
        self.unit["proof_count"] = args[2]
        return 1

    async def executemany(self, query: str, rows: list[tuple[Any, ...]]) -> None:
        assert "INSERT INTO observation_sources" in query
        for pair in rows:
            if pair not in self.junction:
                self.junction.append(pair)

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if "observation_sources" in query:
            requested = {str(oid) for oid in args[0]}
            matched = sorted(
                ((oid, sid) for oid, sid in self.junction if str(oid) in requested),
                key=lambda item: (str(item[0]), str(item[1])),
            )
            return [{"observation_id": oid, "source_id": sid} for oid, sid in matched]
        return [dict(self.unit)]


class _DualDialectObsConn:
    """Minimal fetch stub returning junction + JSON sources for Oracle vs PG export checks."""

    def __init__(self, obs_id: uuid.UUID, junction_sources: list[uuid.UUID], json_sources: list[Any]) -> None:
        self._obs_id = obs_id
        self._junction_sources = junction_sources
        self._json_sources = json_sources
        self.queries: list[str] = []

    async def fetch(self, query: str, *_args: Any) -> list[dict[str, Any]]:
        self.queries.append(query)
        if "observation_sources" in query:
            return [{"observation_id": self._obs_id, "source_id": sid} for sid in self._junction_sources]
        return [
            {
                "id": self._obs_id,
                "text": "merged",
                "tags": [],
                "created_at": _NOW,
                "event_date": _NOW,
                "occurred_start": None,
                "occurred_end": None,
                "mentioned_at": _NOW,
                "observation_scopes": None,
                "proof_count": 2,
                "source_memory_ids": self._json_sources,
            }
        ]


# ---------------------------------------------------------------------------
# Blocker 1: UUID bank_id must bind as str (VARCHAR2), never 16-byte RAW
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded", [False, True])
async def test_bank_filter_and_order_bind_text_while_unit_ids_stay_raw(monkeypatch, encoded):
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", _fake_oracledb_module)
    raw = _SimulatedRawOracleConn(lambda *_: ([("ID",)], [], 0))
    bank = _UUID_BANK.upper()
    values = [bank, None]
    binds = json.dumps(values) if encoded else values
    await OracleConnection(raw).fetch(
        "SELECT id FROM memory_units u WHERE u.bank_id = ANY($1::text[]) AND u.id = ANY($2::uuid[]) "
        "ORDER BY array_position($1::text[], u.bank_id), array_position($2::uuid[], u.id)",
        binds,
        binds,
    )
    [(sql, params)] = raw.state["executed"]
    assert "CASE u.bank_id" in sql and "CASE u.id" in sql
    for prefix in ("any", "ap"):
        assert params[f"{prefix}0_0"] == bank
        assert params[f"{prefix}1_0"] == uuid.UUID(bank).bytes
        assert params[f"{prefix}0_1"] is params[f"{prefix}1_1"] is None
    assert "1" not in params and "2" not in params


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded", [False, True])
async def test_one_list_may_order_facts_and_filter_banks_or_the_reverse(monkeypatch, encoded):
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", _fake_oracledb_module)
    raw = _SimulatedRawOracleConn(lambda *_: ([("ID",)], [], 0))
    value = [_UUID_BANK]
    await OracleConnection(raw).fetch(
        "SELECT id FROM memory_units u WHERE u.bank_id = ANY($1::text[]) AND u.id = ANY($1::uuid[]) "
        "ORDER BY array_position($1::uuid[], u.id), array_position($1::text[], u.bank_id)",
        json.dumps(value) if encoded else value,
    )
    [(_, params)] = raw.state["executed"]
    assert params["any0_0"] == params["ap1_0"] == _UUID_BANK
    assert params["any1_0"] == params["ap0_0"] == uuid.UUID(_UUID_BANK).bytes


@pytest.mark.asyncio
async def test_bank_order_without_a_filter_and_uuid_objects_use_column_types(monkeypatch):
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", _fake_oracledb_module)
    raw = _SimulatedRawOracleConn(lambda *_: ([("ID",)], [], 0))
    value = uuid.UUID(_UUID_BANK)
    await OracleConnection(raw).fetch(
        "SELECT id FROM memory_units WHERE bank_id = $1 AND id = $2 ORDER BY array_position($3, bank_id)",
        value,
        value,
        [_UUID_BANK],
    )
    [(_, params)] = raw.state["executed"]
    assert params == {"1": _UUID_BANK, "2": value.bytes, "ap0_0": _UUID_BANK}


def test_stream_export_bank_binds_uuid_bank_id_as_varchar_on_oracle_adapter(monkeypatch):
    """Real OracleConnection must bind UUID bank_id as str in bank_exists_on_conn and _load_pages."""
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", _fake_oracledb_module)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)

    raw_conn = _SimulatedRawOracleConn(_export_query_handler)
    oracle_conn = OracleConnection(raw_conn)

    async def _empty_iter(*_args: Any, **_kwargs: Any):
        if False:
            yield []

    async def _empty_obs(**_kwargs: Any):
        return []

    memories = SimpleNamespace(
        iter_transfer_documents=_empty_iter,
        load_transfer_observations=_empty_obs,
        iter_entity_maintenance_queue=_empty_iter,
        iter_archived_memories=_empty_iter,
    )

    async def _run() -> bytes:
        chunks = [
            chunk
            async for chunk in export_mod.stream_export_bank(
                oracle_conn,
                _UUID_BANK,
                scope=TransferScope(data=True, bank_config=False, history=False),
                memories=memories,
            )
        ]
        return b"".join(chunks)

    archive_bytes = asyncio.run(_run())
    executed = raw_conn.state["executed"]

    bank_probes = [(q, p) for q, p in executed if "FROM banks WHERE bank_id" in q]
    assert len(bank_probes) == 1
    _assert_uuid_str_param(bank_probes[0][1], "1")

    page_queries = [(q, p) for q, p in executed if "knowledge_pages" in q]
    assert len(page_queries) == 1
    _assert_uuid_str_param(page_queries[0][1], "1")

    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
        pages = json.loads(zf.read("knowledge_pages.json"))
        assert len(pages) == 1 and pages[0]["id"] == _UUID_PAGE


def test_import_bank_without_bank_config_binds_uuid_bank_id_as_varchar_on_oracle_adapter(monkeypatch):
    """Creating a UUID bank row without bank_config binds bank_id/name as str and internal_id as RAW(16)."""
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", _fake_oracledb_module)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    monkeypatch.setattr("hindsight_api.engine.bank_life._is_oracle", lambda: True)
    monkeypatch.setattr("hindsight_api.engine.retain.bank_utils.per_bank_indexes_are_eager", lambda: False)

    raw_conn = _SimulatedRawOracleConn(_ImportWithoutConfigHandler())
    backend = _SingleConnOracleBackend(OracleConnection(raw_conn))

    fake_memories = SimpleNamespace(
        ensure_bank_storage=lambda _bank_id: asyncio.sleep(0),
        store_owned_for=lambda _bank_id: False,
    )
    monkeypatch.setattr("hindsight_api.engine.memories.get_memories", lambda: fake_memories)
    monkeypatch.setattr(
        "hindsight_api.engine.db._oracle_helpers.maybe_gather_oracle_post_load_stats",
        lambda *_args, **_kwargs: asyncio.sleep(0),
    )

    async def _resolve_config():
        return SimpleNamespace(text_search_extension="native", text_search_extension_native_language="english")

    result = asyncio.run(
        importer_mod.import_bank(
            backend=backend,
            embeddings_model=None,
            entity_resolver=None,
            resolve_config=_resolve_config,
            format_date_fn=None,
            archive=_minimal_data_only_bank_archive(_UUID_BANK),
            target_bank_id=_UUID_BANK,
            scope=TransferScope(data=True, bank_config=False, history=False),
            ops=backend.ops,
        )
    )

    assert result.bank_id == _UUID_BANK
    inserts = [(q, p) for q, p in raw_conn.state["executed"] if "INSERT INTO banks" in q]
    assert len(inserts) == 1
    _assert_uuid_str_param(inserts[0][1], "1")
    _assert_uuid_str_param(inserts[0][1], "2")
    assert isinstance(inserts[0][1]["5"], bytes) and len(inserts[0][1]["5"]) == 16


def test_bank_utils_other_bank_id_binds_preserve_uuid_str_on_oracle_adapter(monkeypatch):
    """Profile read, disposition/mission updates, and memory-kind batch lookup keep UUID bank_id as str."""
    monkeypatch.setattr("hindsight_api.engine.db.oracle._import_oracledb", _fake_oracledb_module)
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)

    def _handler(query: str, _params: dict[str, Any] | None):
        upper = query.upper()
        if "SELECT NAME, DISPOSITION, MISSION" in upper:
            return (
                [("NAME",), ("DISPOSITION",), ("MISSION",)],
                [(_UUID_BANK, '{"skepticism": 3, "literalism": 3, "empathy": 3}', "")],
                1,
            )
        if "SELECT BANK_ID FROM BANKS" in upper:
            return [("BANK_ID",)], [(_UUID_BANK,)], 1
        return [], [], 1

    raw_conn = _SimulatedRawOracleConn(_handler)
    oracle_conn = OracleConnection(raw_conn)
    backend = _SingleConnOracleBackend(oracle_conn)

    async def _invalidate(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr("hindsight_api.engine.bank_info_cache.invalidate", _invalidate)
    monkeypatch.setattr(
        "hindsight_api.engine.retain.bank_utils.get_bank_profile",
        lambda _pool, _bank_id: asyncio.sleep(0),
    )

    async def _run() -> tuple[Any, set[str]]:
        profile = await bank_utils.get_bank_profile_if_exists_on_conn(oracle_conn, _UUID_BANK)
        await bank_utils.update_bank_disposition(backend, _UUID_BANK, {"skepticism": 4, "literalism": 3, "empathy": 2})
        await bank_utils.set_bank_mission(backend, _UUID_BANK, "Remember facts")
        memory_ids = await bank_utils._memory_kind_ids(backend, [_UUID_BANK])
        return profile, memory_ids

    profile, memory_ids = asyncio.run(_run())

    assert profile is not None and profile["name"] == _UUID_BANK
    assert memory_ids == {_UUID_BANK}
    for _query, params in raw_conn.state["executed"]:
        assert params is not None
        for key in ("1", "any0_0"):
            if key in params:
                _assert_uuid_str_param(params, key)


# ---------------------------------------------------------------------------
# Blocker 2: Legacy observation (junction=[A], JSON=NULL) + consolidation -> [A, B]
# ---------------------------------------------------------------------------


def test_legacy_observation_after_oracle_consolidation_exports_both_sources(monkeypatch):
    """Legacy junction=[A], JSON=NULL followed by Oracle consolidation (junction=[A,B], JSON=[B]) exports [A, B]."""
    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)

    src_a = uuid.UUID("11111111-1111-1111-1111-111111111111")
    src_b = uuid.UUID("22222222-2222-2222-2222-222222222222")
    obs_id = uuid.UUID("33333333-3333-3333-3333-333333333333")
    conn = _OracleObservationStoreConn(obs_id, src_a)

    folded = asyncio.run(
        ora_consolidation.fold_sources_into_observation(
            conn=conn,
            fq_table=lambda t: t,
            bank_id=_UUID_BANK,
            observation_id=str(obs_id),
            expected_text="User drinks coffee",
            merged_text="User drinks coffee and espresso",
            source_memory_ids=[src_b],
            bounds=_TemporalBounds(event_date=_NOW, occurred_start=None, occurred_end=None, mentioned_at=_NOW),
        )
    )
    assert folded is True
    assert conn.unit["source_memory_ids"] == [str(src_b)]
    assert conn.junction == [(obs_id, src_a), (obs_id, src_b)]

    unit_index = {
        src_a: export_mod._UnitLocation(document_id=_UUID_DOC, ordinal=0),
        src_b: export_mod._UnitLocation(document_id=_UUID_DOC, ordinal=1),
    }
    exported = asyncio.run(
        pg_transfer.load_observations(conn=conn, fq_table=lambda t: t, bank_id=_UUID_BANK, unit_index=unit_index)
    )

    assert len(exported) == 1
    assert [(s.document_id, s.fact_index) for s in exported[0].sources] == [(_UUID_DOC, 0), (_UUID_DOC, 1)]
    assert exported[0].proof_count == 2


def test_load_observations_reconciles_union_deduplicated_on_oracle_and_skips_junction_on_pg(monkeypatch):
    """Oracle merges junction + JSON without duplicates; PostgreSQL never queries observation_sources."""
    src_a = uuid.UUID("11111111-1111-1111-1111-111111111111")
    src_b = uuid.UUID("22222222-2222-2222-2222-222222222222")
    src_c = uuid.UUID("33333333-3333-3333-3333-333333333333")
    obs_id = uuid.UUID("44444444-4444-4444-4444-444444444444")
    unit_index = {
        src_a: export_mod._UnitLocation(document_id=_UUID_DOC, ordinal=0),
        src_b: export_mod._UnitLocation(document_id=_UUID_DOC, ordinal=1),
        src_c: export_mod._UnitLocation(document_id=_UUID_DOC, ordinal=2),
    }

    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: True)
    ora_conn = _DualDialectObsConn(obs_id, [src_a, src_b], [str(src_b), str(src_c)])
    ora_obs = asyncio.run(
        pg_transfer.load_observations(conn=ora_conn, fq_table=lambda t: t, bank_id=_UUID_BANK, unit_index=unit_index)
    )
    assert [s.fact_index for s in ora_obs[0].sources] == [0, 1, 2]
    assert ora_obs[0].proof_count == 3

    monkeypatch.setattr("hindsight_api.engine.schema._is_oracle", lambda: False)
    pg_conn = _DualDialectObsConn(obs_id, [src_a, src_b], [src_a, src_b])
    pg_obs = asyncio.run(
        pg_transfer.load_observations(conn=pg_conn, fq_table=lambda t: t, bank_id=_UUID_BANK, unit_index=unit_index)
    )
    assert [s.fact_index for s in pg_obs[0].sources] == [0, 1]
    assert all("observation_sources" not in q for q in pg_conn.queries)


# ---------------------------------------------------------------------------
# Blocker 3: Token-aware WITH RECURSIVE / AS MATERIALIZED rewriting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        # Untouched literals, escaped quotes, quoted identifiers, and comments
        ("SELECT 'WITH RECURSIVE' FROM dual", "SELECT 'WITH RECURSIVE' FROM dual"),
        ("SELECT 'it''s WITH RECURSIVE' FROM dual", "SELECT 'it''s WITH RECURSIVE' FROM dual"),
        ("SELECT '''WITH RECURSIVE''' FROM dual", "SELECT '''WITH RECURSIVE''' FROM dual"),
        ('SELECT "WITH RECURSIVE" FROM dual', 'SELECT "WITH RECURSIVE" FROM dual'),
        ('SELECT "a""WITH RECURSIVE" FROM dual', 'SELECT "a""WITH RECURSIVE" FROM dual'),
        ("SELECT /* WITH RECURSIVE */ 1 FROM dual", "SELECT /* WITH RECURSIVE */ 1 FROM dual"),
        ("SELECT 1 -- WITH RECURSIVE\nFROM dual", "SELECT 1 -- WITH RECURSIVE\nFROM dual"),
        ("SELECT 'AS MATERIALIZED (' FROM dual", "SELECT 'AS MATERIALIZED (' FROM dual"),
        ('SELECT "AS MATERIALIZED (" FROM dual', 'SELECT "AS MATERIALIZED (" FROM dual'),
        ("SELECT /* AS MATERIALIZED ( */ 1 FROM dual", "SELECT /* AS MATERIALIZED ( */ 1 FROM dual"),
        # Real CTE modifiers, including comments or newlines between keywords
        (
            "WITH RECURSIVE t (id) AS (SELECT 1 FROM dual) SELECT id FROM t",
            "WITH t (id) AS (SELECT 1 FROM dual) SELECT id FROM t",
        ),
        (
            "with recursive t (id) as (select 1 from dual) select id from t",
            "WITH t (id) as (select 1 from dual) select id from t",
        ),
        (
            "WITH /* walk */ RECURSIVE t (id) AS (SELECT 1 FROM dual) SELECT id FROM t",
            "WITH /* walk */ t (id) AS (SELECT 1 FROM dual) SELECT id FROM t",
        ),
        (
            "WITH -- walk\nRECURSIVE t (id) AS (SELECT 1 FROM dual) SELECT id FROM t",
            "WITH -- walk\nt (id) AS (SELECT 1 FROM dual) SELECT id FROM t",
        ),
        (
            "WITH /* multi\nline */ RECURSIVE t (id) AS (SELECT 1 FROM dual) SELECT id FROM t",
            "WITH /* multi\nline */ t (id) AS (SELECT 1 FROM dual) SELECT id FROM t",
        ),
        (
            "WITH RECURSIVE t (id) AS (SELECT 'WITH RECURSIVE' FROM dual) SELECT \"WITH RECURSIVE\" FROM t /* WITH RECURSIVE */",
            "WITH t (id) AS (SELECT 'WITH RECURSIVE' FROM dual) SELECT \"WITH RECURSIVE\" FROM t /* WITH RECURSIVE */",
        ),
        (
            "WITH cte AS MATERIALIZED (SELECT 1 FROM dual) SELECT * FROM cte",
            "WITH cte AS (SELECT 1 FROM dual) SELECT * FROM cte",
        ),
        (
            "WITH cte AS /* fence */ MATERIALIZED (SELECT 1 FROM dual) SELECT * FROM cte",
            "WITH cte AS /* fence */ (SELECT 1 FROM dual) SELECT * FROM cte",
        ),
    ],
)
def test_rewrite_cte_clauses_is_sql_token_aware(sql: str, expected: str):
    assert rewrite_cte_clauses(sql) == expected
    assert _rewrite_pg_to_oracle_cached(sql, True).query == expected
