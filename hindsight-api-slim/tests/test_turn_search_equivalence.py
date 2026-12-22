"""Focused equivalence tests for ``PostgresTurnStore.search`` and ``_turn_search`` (LIN-665)."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from hindsight_api._text_search import session_turns_indexed_text
from hindsight_api.engine.db.oracle import (
    OracleConnection,
    OracleLiteralStr,
    _convert_arg,
    _rewrite_pg_to_oracle,
)
from hindsight_api.engine.sessions import turns as turns_mod
from hindsight_api.engine.sessions.turns import PostgresTurnStore, TurnSearch, TurnSearchResult

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
T1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
BANK = "11111111-1111-1111-1111-111111111111"
SID1 = "22222222-2222-2222-2222-222222222222"
SID2 = "33333333-3333-3333-3333-333333333333"


def _config(extension: str) -> SimpleNamespace:
    return SimpleNamespace(
        text_search_extension=extension,
        bm25_max_query_terms=10,
        text_search_extension_pg_search_function_schema="paradedb",
        text_search_extension_pg_search_tokenizer="default",
        text_search_extension_pgroonga_max_query_matches=100,
    )


class _Conn:
    def __init__(self, backend_type: str | None, rows: list[dict], heads: list[dict] | None = None) -> None:
        if backend_type is not None:
            self.backend_type = backend_type
        self._rows = rows
        self._heads = heads or []
        self.calls: list[tuple[str, tuple]] = []

    async def fetch(self, sql: str, *args):
        self.calls.append((sql, args))
        return self._heads if "ts_headline" in sql else self._rows


class _Backend:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    async def acquire(self) -> _Conn:
        return self._conn

    async def release(self, _conn: _Conn) -> None:
        return None


def _sample_rows() -> list[dict]:
    return [
        {"session_id": SID1, "seq": 1, "role": "user", "created_at": T0, "snippet": "a" * 9000, "score": 0.01639344},
        {"session_id": SID2, "seq": 2, "role": "assistant", "created_at": T1, "snippet": None, "score": 0.01612903},
        {"session_id": SID1, "seq": 3, "role": "user", "created_at": T1, "snippet": "third", "score": 0.01587301},
    ]


@pytest.mark.asyncio
async def test_pg_native_search_preserves_ctes_filters_binds_and_snippets(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(turns_mod, "RANK_POOL", 7)
    rows = _sample_rows()
    heads = [{"h": " invoice rounding "}, {"h": None}, {"h": "third"}]
    conn = _Conn("postgresql", rows, heads)
    store = PostgresTurnStore(AsyncMock(return_value=_Backend(conn)))
    search = TurnSearch(query="invoice rounding", limit=2, session_ids=[SID1, SID2], start=T0, end=T1, role="user")

    with patch("hindsight_api.engine.sessions.turns.get_config", return_value=_config("native")):
        result = await store.search(BANK, search)

    assert len(conn.calls) == 2
    sql, args = conn.calls[0]
    assert "pool AS (" in sql
    assert "ORDER BY t.created_at DESC LIMIT 7" in sql
    assert "page AS (" in sql
    assert "t.text AS snippet" in sql
    assert "t.session_id = ANY($3::text[])" in sql
    assert "t.created_at >= $4" in sql
    assert "t.created_at < $5" in sql
    assert "t.role = $6" in sql
    assert "LIMIT $7)" in sql
    assert type(args[0]) is str
    assert args[0] == BANK
    assert args[1] == "invoice rounding"
    assert args[2] == [SID1, SID2]
    assert all(type(x) is str for x in args[2])
    assert args[3:] == (T0, T1, "user", 3)

    head_sql, head_args = conn.calls[1]
    assert "ts_headline('simple'" in head_sql
    assert head_args[0] == "invoice | rounding"
    assert head_args[1] == [session_turns_indexed_text(rows[0]["snippet"]), "", "third"]

    assert result.more is True
    assert [(h.session_id, h.seq, h.snippet, h.score) for h in result.hits] == [
        (SID1, 1, "invoice rounding", 0.016393),
        (SID2, 2, "", 0.016129),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("extension", ["pg_search", "pg_textsearch", "pgroonga"])
async def test_pg_bm25_extensions_skip_pool_and_keep_headline(extension: str):
    conn = _Conn("postgresql", _sample_rows()[:1], [{"h": "hit"}])
    store = PostgresTurnStore(AsyncMock(return_value=_Backend(conn)))
    search = TurnSearch(query="invoice", limit=2, session_ids=[SID1])

    with patch("hindsight_api.engine.sessions.turns.get_config", return_value=_config(extension)):
        result = await store.search(BANK, search)

    assert len(conn.calls) == 2
    sql, args = conn.calls[0]
    assert "pool AS (" not in sql and "page AS (" in sql
    assert "t.text AS snippet" in sql
    assert "t.session_id = ANY($3::text[])" in sql and "LIMIT $4)" in sql
    assert type(args[0]) is str and args[0] == BANK
    assert args[2] == [SID1] and type(args[2][0]) is str
    assert args[3] == 3
    assert result.more is False and [h.snippet for h in result.hits] == ["hit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("extension", ["native", "pg_search"])
async def test_oracle_search_uses_literal_binds_and_dbms_lob_snippet(extension: str):
    rows = [
        {"session_id": SID1, "seq": 1, "role": "user", "created_at": T0, "snippet": " oracle hit ", "score": 0.0163934},
        {"session_id": SID2, "seq": 2, "role": "assistant", "created_at": T1, "snippet": None, "score": 0.0161290},
    ]
    conn = _Conn("oracle", rows)
    store = PostgresTurnStore(AsyncMock(return_value=_Backend(conn)))
    search = TurnSearch(query="invoice rounding", limit=1, session_ids=[SID1, SID2], start=T0, end=T1, role="user")

    with patch("hindsight_api.engine.sessions.turns.get_config", return_value=_config(extension)):
        result = await store.search(BANK, search)

    assert len(conn.calls) == 1  # No ts_headline roundtrip on Oracle
    sql, args = conn.calls[0]
    assert "pool AS (" not in sql and "DBMS_LOB.SUBSTR(t.text, 240, 1) AS snippet" in sql
    assert isinstance(args[0], OracleLiteralStr) and args[0] == BANK
    assert all(isinstance(v, OracleLiteralStr) for v in args[2])
    assert args[3:] == (T0, T1, "user", 2)

    rewritten = _rewrite_pg_to_oracle(sql).query
    params = {str(i + 1): _convert_arg(a) for i, a in enumerate(args)}
    expanded_sql, expanded_params = OracleConnection._expand_any_lists(
        rewritten, params, literal_list_keys=frozenset({"3"})
    )
    assert "IN (:any0_0, :any0_1)" in expanded_sql
    assert expanded_params is not None
    assert expanded_params["1"] == BANK
    assert (expanded_params["any0_0"], expanded_params["any0_1"]) == (SID1, SID2)

    assert result.more is True
    assert [(h.session_id, h.snippet, h.score) for h in result.hits] == [(SID1, "oracle hit", 0.016393)]


@pytest.mark.asyncio
async def test_search_edge_cases_default_backend_and_unknown_backend():
    conn = _Conn(None, [])
    store = PostgresTurnStore(AsyncMock(return_value=_Backend(conn)))
    with patch("hindsight_api.engine.sessions.turns.get_config", return_value=_config("native")):
        assert await store.search(BANK, TurnSearch(query="...", limit=5)) == TurnSearchResult(hits=[], more=False)
        assert await store.search(BANK, TurnSearch(query="invoice", limit=5, session_ids=[])) == TurnSearchResult(
            hits=[], more=False
        )
        assert conn.calls == []
        empty = await store.search(BANK, TurnSearch(query="invoice", limit=5))
    assert empty == TurnSearchResult(hits=[], more=False)
    assert len(conn.calls) == 1  # No ts_headline when rows is empty
    assert "t.text AS snippet" in conn.calls[0][0]

    bad_store = PostgresTurnStore(AsyncMock(return_value=_Backend(_Conn("mysql", []))))
    with (
        patch("hindsight_api.engine.sessions.turns.get_config", return_value=_config("native")),
        pytest.raises(ValueError),
    ):
        await bad_store.search(BANK, TurnSearch(query="invoice", limit=5))
