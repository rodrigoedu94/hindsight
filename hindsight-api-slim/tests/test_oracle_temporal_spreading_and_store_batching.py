"""Unit tests for Oracle multi-hop temporal spreading and KnowledgeStore JSON_TABLE batching."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.db.oracle import (
    OracleConnection,
    OracleLiteralStr,
    _convert_args,
    _rewrite_pg_to_oracle,
)
from hindsight_api.engine.memories.pg.recall import retrieve_temporal_combined_sql
from hindsight_api.engine.search.tags import TagGroupLeaf
from hindsight_api.knowledge.store import KnowledgePassage, PassageReplacement, SearchFilters
from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore

_QUERY_EMB = "[" + ",".join(["1.0"] + ["0.0"] * 7) + "]"
_UUID_BANK = "11111111-2222-3333-4444-555555555555"


def _unit_row(
    unit_id: str,
    text: str,
    when: datetime,
    link: tuple[str, float, str] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": uuid.UUID(unit_id),
        "text": text,
        "context": None,
        "event_date": when,
        "occurred_start": when,
        "occurred_end": when,
        "mentioned_at": when,
        "fact_type": "world",
        "document_id": None,
        "chunk_id": None,
        "tags": [],
        "metadata": {},
        "proof_count": 1,
        "similarity": 0.95 if link is None else 0.9,
    }
    if link is not None:
        from_unit_id, weight, link_type = link
        row["from_unit_id"] = uuid.UUID(from_unit_id)
        row["weight"] = weight
        row["link_type"] = link_type
    return row


def _executed_matching(conn: _StubStoreConn, *needles: str) -> list[tuple[str, tuple[Any, ...]]]:
    return [(sql, args) for sql, args in conn.executed if all(needle in sql for needle in needles)]


class _StubRecallConn:
    def __init__(self, backend_type: str, responses: list[list[dict[str, Any]]]) -> None:
        self.backend_type = backend_type
        self._responses = list(responses)
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((query, args))
        return self._responses.pop(0) if self._responses else []


class _StubStoreConn:
    backend_type = "oracle"

    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.executemany_calls: list[tuple[str, list[tuple[Any, ...]]]] = []
        self.fetch_responses: list[list[dict[str, Any]]] = []
        self.fetchval_responses: list[Any] = []

    @asynccontextmanager
    async def transaction(self):
        yield

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((" ".join(sql.split()), args))
        return "OK"

    async def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        self.executemany_calls.append((" ".join(sql.split()), list(rows)))

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.executed.append((" ".join(sql.split()), args))
        return self.fetch_responses.pop(0) if self.fetch_responses else []

    async def fetchval(self, sql: str, *args: Any) -> Any:
        self.executed.append((" ".join(sql.split()), args))
        return self.fetchval_responses.pop(0) if self.fetchval_responses else None


class _StubBackend:
    backend_type = "oracle"

    def __init__(self, conn: _StubStoreConn) -> None:
        self._conn = conn

    async def acquire(self) -> _StubStoreConn:
        return self._conn

    async def release(self, _conn: _StubStoreConn) -> None:
        pass


def _sample_doc_row(doc_id: str) -> dict[str, Any]:
    now = datetime(2026, 12, 11, tzinfo=UTC)
    return {
        "document_id": doc_id,
        "filename": f"{doc_id}.txt",
        "content_type": "text/plain",
        "media_type": "text",
        "size_bytes": 100,
        "storage_key": f"k-{doc_id}",
        "content_hash": "abc",
        "status": "ready",
        "error": None,
        "passage_count": 1,
        "tags": "[]",
        "created_at": now,
        "updated_at": now,
        "source_document_id": None,
        "content_tokens": 10,
    }


@pytest.mark.asyncio
async def test_oracle_temporal_multihop_spreading_and_rewrite_parity() -> None:
    ep_id = "00000000-0000-0000-0000-000000000001"
    hop1_id = "00000000-0000-0000-0000-000000000002"
    hop2_id = "00000000-0000-0000-0000-000000000003"
    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = datetime(2025, 2, 1, tzinfo=UTC)
    mid = datetime(2025, 1, 16, 12, tzinfo=UTC)
    out_of_window = datetime(2030, 1, 1, tzinfo=UTC)

    ep = _unit_row(ep_id, "entry", mid)
    # Two links reach hop1: causal 0.5 -> 0.5*2.0*0.7 = 0.70 beats temporal 0.9 -> 0.63.
    hop1_weak = _unit_row(hop1_id, "hop1", out_of_window, (ep_id, 0.9, "temporal"))
    hop1_strong = _unit_row(hop1_id, "hop1", out_of_window, (ep_id, 0.5, "caused_by"))
    # Hop 2 propagated from hop1 (0.70 * 0.8 * 1.0 * 0.7 = 0.392).
    hop2 = _unit_row(hop2_id, "hop2", out_of_window, (hop1_id, 0.8, "temporal"))

    conn = _StubRecallConn("oracle", [[ep], [hop1_weak, hop1_strong], [hop2], []])
    results = await retrieve_temporal_combined_sql(
        conn,
        _QUERY_EMB,
        _UUID_BANK,
        ["world"],
        start,
        end,
        budget=10,
        tags=["scope-a"],
        tag_groups=[TagGroupLeaf(tags=["group-b"], match="all_strict")],
        created_after=start,
        created_before=end,
    )

    world = results["world"]
    assert [r.id for r in world] == [ep_id, hop1_id, hop2_id]
    assert world[0].temporal_score == pytest.approx(1.0)
    assert world[1].temporal_score == pytest.approx(0.70)
    assert world[2].temporal_score == pytest.approx(0.392)

    # Calls: 1 entry-point + 2 spreading hops (hop1 frontier -> hop2 frontier -> empty).
    assert len(conn.calls) == 4
    hop1_sql, hop1_args = conn.calls[1]
    assert "JSON_TABLE($2" in hop1_sql
    assert "HEXTORAW(REPLACE(jt.from_unit_id, '-', ''))" in hop1_sql
    assert "CROSS APPLY (" in hop1_sql
    assert "FETCH FIRST $5 ROWS ONLY" in hop1_sql
    assert isinstance(hop1_args[5], OracleLiteralStr)
    assert hop1_args[1] == [ep_id]

    hop2_sql, hop2_args = conn.calls[2]
    assert hop2_args[1] == [hop1_id]

    rewritten, ignore_dup, returning = _rewrite_pg_to_oracle(hop1_sql)
    assert not ignore_dup
    assert returning is None
    assert "FETCH FIRST :5 ROWS ONLY" in rewritten
    assert "FETCH EXACT FIRST" not in rewritten
    assert "VECTOR_DISTANCE(mu.embedding, :1, COSINE)" in rewritten
    assert "1" in OracleConnection._vector_bind_keys(rewritten)
    converted = _convert_args(hop1_args)
    assert json.loads(converted[1]) == [ep_id]
    assert converted[5] == _UUID_BANK


@pytest.mark.asyncio
async def test_postgres_temporal_spreading_keeps_unnest_lateral() -> None:
    ep_id = "00000000-0000-0000-0000-000000000011"
    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = datetime(2025, 2, 1, tzinfo=UTC)
    ep = _unit_row(ep_id, "entry", datetime(2025, 1, 15, tzinfo=UTC))

    conn = _StubRecallConn("postgresql", [[ep], []])
    await retrieve_temporal_combined_sql(conn, _QUERY_EMB, "bank-pg", ["world"], start, end, budget=5)

    assert len(conn.calls) == 2
    spread_sql, _ = conn.calls[1]
    assert "FROM unnest($2::uuid[]) AS src(from_unit_id)" in spread_sql
    assert "CROSS JOIN LATERAL" in spread_sql
    assert "JSON_TABLE" not in spread_sql


@pytest.mark.asyncio
async def test_oracle_store_replace_passages_batches_with_json_table() -> None:
    conn = _StubStoreConn()
    store = OracleKnowledgeStore(AsyncMock(return_value=_StubBackend(conn)))

    conn.fetch_responses.extend(
        [
            [
                {"document_id": "doc-a", "storage_key": "k-a"},
                {"document_id": "doc-b", "storage_key": "k-b"},
                {"document_id": "doc-c", "storage_key": "k-c"},
            ],
            [{"media_key": "stale-1"}, {"media_key": "kept-staged"}],
            # Window 1 [0, 200): rows from doc-a, doc-b, doc-c
            [
                {"document_id": "doc-a", "media_key": "kept-staged"},
                {"document_id": "doc-b", "media_key": None},
                {"document_id": "doc-c", "media_key": None},
            ],
            # Window 2 [200, 250): row from doc-a (staged=250)
            [{"document_id": "doc-a", "media_key": None}],
        ]
    )

    items = [
        PassageReplacement(
            document_id="doc-a",
            storage_key="k-a",
            staged=250,
            passages=[KnowledgePassage(index=250, modality="text", text="tail-a", embedding=[0.1, 0.2])],
        ),
        PassageReplacement(document_id="doc-b", storage_key="k-b", staged=5, passages=[]),
        PassageReplacement(document_id="doc-c", storage_key="k-c", staged=120, passages=[]),
    ]
    replaced = await store.replace_passages("kb-batch", items)

    assert replaced.skipped_document_ids == []
    assert replaced.stale_media_keys == ["stale-1"]

    staged_selects = _executed_matching(conn, "SELECT s.document_id", "kb_staged_passages s JOIN JSON_TABLE")
    assert len(staged_selects) == 2
    assert [(args[2], args[3]) for _, args in staged_selects] == [(0, 200), (200, 250)]
    assert json.loads(staged_selects[0][1][1]) == [
        {"document_id": "doc-a", "staged": 250},
        {"document_id": "doc-b", "staged": 5},
        {"document_id": "doc-c", "staged": 120},
    ]

    staged_inserts = _executed_matching(conn, "INSERT INTO ", "kb_passages ", "JSON_TABLE")
    vector_inserts = _executed_matching(conn, "INSERT INTO ", "kb_passage_vectors ", "JSON_TABLE")
    assert len(staged_inserts) == 2
    assert len(vector_inserts) == 2

    update_calls = [rows for sql, rows in conn.executemany_calls if "kb_documents" in sql]
    assert len(update_calls) == 1
    assert [(r[0], str(r[2])) for r in update_calls[0]] == [(3, "doc-a"), (1, "doc-b"), (1, "doc-c")]


@pytest.mark.asyncio
async def test_oracle_store_search_batches_candidates_and_rescore_with_json_table() -> None:
    conn = _StubStoreConn()
    store = OracleKnowledgeStore(AsyncMock(return_value=_StubBackend(conn)))

    # >200 candidates so we verify a single JSON_TABLE query replaces chunked OR predicates.
    n_candidates = 205
    primary_rows: list[dict[str, Any]] = [
        {"document_id": f"doc-{i:03d}", "idx": i % 3, "arm_score": 0.9 - i * 0.001} for i in range(n_candidates)
    ]
    passage_rows = [
        {
            "idx": r["idx"],
            "modality": "text",
            "text": f"passage {r['document_id']}",
            "page": 1,
            "start_ms": None,
            "end_ms": None,
            "media_key": None,
            "view_of": None,
            **_sample_doc_row(r["document_id"]),
            "score": r["arm_score"],
        }
        for r in reversed(primary_rows)
    ]

    conn.fetchval_responses.append(1)
    conn.fetch_responses.extend(
        [
            primary_rows,
            [],
            passage_rows,
            [
                {"document_id": "doc-000", "idx": 0, "role": "window", "sim": 0.85},
                {"document_id": "doc-000", "idx": 0, "role": "sentence", "sim": 0.99},
            ],
        ]
    )

    result = await store.search("kb-search", [1.0, 0.0], top_k=5, filters=SearchFilters())
    assert len(result.hits) == 5
    assert result.hits[0].document.document_id == "doc-000"
    assert result.hits[0].explain.roles["sentence"] == pytest.approx(0.99)
    assert result.hits[0].explain.roles["window"] == pytest.approx(0.85)
    # Stage 3 sentence rescore is folded into Stage 2 extra vectors fetch (no separate GROUP BY query).
    assert not _executed_matching(conn, "GROUP BY v.document_id, v.idx")

    passage_fetches = _executed_matching(conn, "kb_passages p ON ", "kb_documents d")
    assert len(passage_fetches) == 1
    assert "JSON_TABLE($3" in passage_fetches[0][0]
    assert " OR " not in passage_fetches[0][0]
    assert len(json.loads(passage_fetches[0][1][2])) == n_candidates

    extra_fetches = _executed_matching(conn, "FROM JSON_TABLE($3", "kb_passage_vectors v ON ", "v.role,")
    assert len(extra_fetches) == 1
    assert "'sentence'" in extra_fetches[0][0]

    rescore_fetches = _executed_matching(conn, "FROM JSON_TABLE($3", "kb_passage_vectors v ON ", "GROUP BY")
    assert len(rescore_fetches) == 0
