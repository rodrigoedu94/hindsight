"""Unit tests for Wave-2 OracleKnowledgeStore search, SDATA pushdown, and pool=1 deadlock safety."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.search.tags import TagGroupLeaf
from hindsight_api.engine.sql.oracle import append_sdata_bank_filter
from hindsight_api.knowledge.store import KnowledgeBankNotFound, SearchFilters, StoreSearchTrace
from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore


def _sample_kb_doc(doc_id: str) -> dict[str, Any]:
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    return {
        "document_id": doc_id,
        "filename": f"{doc_id}.md",
        "content_type": "text/markdown",
        "media_type": "text",
        "size_bytes": 256,
        "storage_key": f"kb/{doc_id}.md",
        "content_hash": f"hash-{doc_id}",
        "status": "ready",
        "error": None,
        "passage_count": 2,
        "tags": "[]",
        "created_at": now,
        "updated_at": now,
        "source_document_id": None,
        "content_tokens": 30,
    }


def _sample_passage_row(doc_id: str, idx: int, **overrides: Any) -> dict[str, Any]:
    return {
        **_sample_kb_doc(doc_id),
        "idx": idx,
        "modality": "text",
        "text": overrides.get("text", "same"),
        "page": overrides.get("page"),
        "start_ms": None,
        "end_ms": None,
        "media_key": None,
        "view_of": None,
        "score": overrides.get("score", 0.9),
    }


class _SeqConn:
    backend_type = "oracle"

    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple]] = []
        self.fetch_responses: list[list[dict]] = []
        self.fetchval_responses: list[object] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict]:
        self.executed.append((" ".join(sql.split()), args))
        return self.fetch_responses.pop(0) if self.fetch_responses else []

    async def fetchval(self, sql: str, *args: Any, **_kwargs: Any) -> Any:
        self.executed.append((" ".join(sql.split()), args))
        return self.fetchval_responses.pop(0) if self.fetchval_responses else None


class _SeqBackend:
    backend_type = "oracle"

    def __init__(self, conn: _SeqConn) -> None:
        self._conn = conn

    @asynccontextmanager
    async def acquire_cm(self):
        yield self._conn

    async def acquire(self):
        return self._conn

    async def release(self, _conn: Any) -> None:
        return None


class _ParallelKbConn:
    """Per-connection mock dispatching by SQL shape so concurrent tasks never race on a shared FIFO."""

    def __init__(self, *, bank_exists: bool = True, slow_vector: bool = False, cancelled_flag: list[bool]) -> None:
        self.bank_exists = bank_exists
        self.slow_vector = slow_vector
        self.cancelled_flag = cancelled_flag
        self.queries: list[str] = []

    async def fetchrow(self, sql: str, *_args: Any) -> dict[str, Any]:
        self.queries.append(sql)
        return {"found_bank": 1 if self.bank_exists else None, "total_n": 100}

    async def fetchval(self, sql: str, *_args: Any, **_kwargs: Any) -> Any:
        self.queries.append(sql)
        if "all_indexes" in sql:
            return 1
        if "banks" in sql:
            return 1 if self.bank_exists else None
        return 2

    async def _fetch_primary_arm(self) -> list[dict[str, Any]]:
        if self.slow_vector:
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                self.cancelled_flag.append(True)
                raise
        return [
            {"document_id": "doc-1", "idx": 0, "arm_score": 0.90},
            {"document_id": "doc-2", "idx": 0, "arm_score": 0.60},
        ]

    async def fetch(self, sql: str, *_args: Any) -> list[dict[str, Any]]:
        self.queries.append(sql)
        if "kb_passages x" in sql and "CONTAINS" not in sql:
            return await self._fetch_primary_arm()
        static_dispatch = (
            ("term_idx", [{"term_idx": 0, "df": 5}, {"term_idx": 1, "df": 10}]),
            ("CONTAINS(x.text", [{"document_id": "doc-1", "idx": 0, "arm_score": 45.0}]),
            (
                "kb_passages p ",
                [
                    _sample_passage_row("doc-1", 0, page=1, text="oracle vector index", score=0.90),
                    _sample_passage_row("doc-2", 0, page=None, text="unpaged passage", score=0.60),
                ],
            ),
            (
                "kb_passage_vectors v",
                [
                    {"document_id": "doc-1", "idx": 0, "role": "window", "sim": 0.85},
                    {"document_id": "doc-1", "idx": 0, "role": "sentence", "sim": 0.98},
                    {"document_id": "doc-2", "idx": 0, "role": "sentence", "sim": 0.99},
                ],
            ),
        )
        for marker, payload in static_dispatch:
            if marker in sql:
                return payload
        return []


class _ParallelKbPool:
    backend_type = "oracle"
    supports_parallel_queries = True

    def __init__(self, *, bank_exists: bool = True, slow_vector: bool = False) -> None:
        self.ops = OracleOps()
        self.bank_exists = bank_exists
        self.slow_vector = slow_vector
        self.cancelled_flag: list[bool] = []
        self.conns: list[_ParallelKbConn] = []

    async def acquire(self) -> _ParallelKbConn:
        conn = _ParallelKbConn(
            bank_exists=self.bank_exists, slow_vector=self.slow_vector, cancelled_flag=self.cancelled_flag
        )
        self.conns.append(conn)
        return conn

    async def release(self, _conn: _ParallelKbConn) -> None:
        return None


def test_sdata_skips_bank_ids_with_leading_or_trailing_whitespace() -> None:
    assert append_sdata_bank_filter("{oracle}", " acme") == "{oracle}"
    assert append_sdata_bank_filter("{oracle}", "acme ") == "{oracle}"
    assert append_sdata_bank_filter("{oracle}", "  acme  ") == "{oracle}"
    assert append_sdata_bank_filter("{oracle}", "my bank") == "({oracle}) AND SDATA(bank_key = 'my bank')"
    assert append_sdata_bank_filter("{oracle}", "a" * 201) == "{oracle}"


@pytest.mark.asyncio
async def test_oracle_store_search_tags_exact_and_missing_bank() -> None:
    conn = _SeqConn()
    store = OracleKnowledgeStore(AsyncMock(return_value=_SeqBackend(conn)))
    conn.fetchval_responses.append(None)
    with pytest.raises(KnowledgeBankNotFound):
        await store.search("missing-kb", [1.0, 0.0], top_k=5, filters=SearchFilters())

    conn.fetchval_responses.extend([1, 10, 2])
    conn.fetch_responses.extend(
        [
            [{"document_id": "doc-1", "idx": 0, "arm_score": 0.92}],
            [],
            [{"document_id": "doc-1", "idx": 0, "arm_score": 50.0}],
            [_sample_passage_row("doc-1", 0, text="Oracle 26ai vector search", score=0.92)],
            [],
            [_sample_passage_row("doc-1", 1, text="neighbor", score=0.0)],
        ]
    )
    trace = StoreSearchTrace()
    res = await store.search(
        "kb-1",
        [1.0, 0.0],
        top_k=5,
        filters=SearchFilters(tags=["alpha"], tag_groups=[TagGroupLeaf(tags=["beta"], match="all_strict")]),
        query_text="oracle",
        around=1,
        trace=trace,
    )
    assert len(res.hits) == 1 and ("doc-1", 1) in res.nearby and trace.candidates == 1

    conn.fetchval_responses.extend([1, 1])
    conn.fetch_responses.extend([[], [], [], []])
    await store.search("kb-1", [1.0, 0.0], top_k=5, filters=SearchFilters(tags=["alpha"], tags_match="exact"))
    assert "COUNT(DISTINCT jt.tag)" in next(sql for sql, _ in reversed(conn.executed) if "FETCH EXACT FIRST" in sql)
    await store.search("kb-1", [1.0, 0.0], top_k=5, filters=SearchFilters(tags=[], tags_match="exact"))
    assert "NOT JSON_EXISTS(d.tags, '$[*]')" in next(
        sql for sql, _ in reversed(conn.executed) if "FETCH EXACT FIRST" in sql
    )


@pytest.mark.asyncio
async def test_oracle_search_batches_multi_term_df_with_indexed_union_and_accum() -> None:
    conn = _SeqConn()
    store = OracleKnowledgeStore(AsyncMock(return_value=_SeqBackend(conn)))
    conn.fetchval_responses.extend([1, 20])
    conn.fetch_responses.extend(
        [
            [{"document_id": "doc-1", "idx": 0, "arm_score": 0.91}],
            [],
            [{"term_idx": 0, "df": 2}, {"term_idx": 1, "df": 3}],
            [{"document_id": "doc-1", "idx": 0, "arm_score": 42.0}],
            [_sample_passage_row("doc-1", 0, text="Oracle vector search", score=0.91)],
            [],
        ]
    )
    res = await store.search("kb-1", [1.0, 0.0], top_k=5, filters=SearchFilters(), query_text="oracle vector")
    assert len(res.hits) == 1
    df_sql, df_args = next((s, a) for s, a in conn.executed if "AS term_idx" in s)
    assert "UNION ALL" in df_sql and df_args[1:] == ("{oracle}", "{vector}")
    _, kw_args = next((s, a) for s, a in conn.executed if "ORDER BY SCORE(1) DESC" in s)
    assert " ACCUM " in kw_args[-1] and " OR " not in kw_args[-1]


@pytest.mark.asyncio
async def test_oracle_store_search_skips_documents_join_and_breaks_ties() -> None:
    conn = _SeqConn()
    store = OracleKnowledgeStore(AsyncMock(return_value=_SeqBackend(conn)))
    conn.fetchval_responses.extend([1, 5, 1])
    conn.fetch_responses.extend([[], [], [], []])
    await store.search(
        "kb-unfiltered", [1.0, 0.0], top_k=5, filters=SearchFilters(document_ids=["doc-1"]), query_text="oracle"
    )
    arm_sqls = [sql for sql, _ in conn.executed if "FETCH EXACT FIRST" in sql or "FETCH FIRST" in sql]
    assert len(arm_sqls) == 3 and all("JOIN " not in sql for sql in arm_sqls)

    conn2 = _SeqConn()
    conn2.fetchval_responses.append(1)
    conn2.fetch_responses.extend(
        [
            [
                {"document_id": "doc-b", "idx": 1, "arm_score": 0.9},
                {"document_id": "doc-a", "idx": 2, "arm_score": 0.9},
                {"document_id": "doc-a", "idx": 0, "arm_score": 0.9},
            ],
            [],
            [_sample_passage_row("doc-b", 1), _sample_passage_row("doc-a", 2), _sample_passage_row("doc-a", 0)],
            [],
        ]
    )
    res = await OracleKnowledgeStore(AsyncMock(return_value=_SeqBackend(conn2))).search(
        "bank-1", query_text="same", vector=[0.1, 0.2], top_k=3, around=0, filters=SearchFilters()
    )
    assert [(h.document.document_id, h.passage.index) for h in res.hits] == [("doc-a", 0), ("doc-a", 2), ("doc-b", 1)]


@pytest.mark.asyncio
async def test_oracle_store_search_arms_include_sql_tie_breakers() -> None:
    conn = _SeqConn()
    conn.fetchval_responses.extend([1, 10])
    conn.fetch_responses.extend(
        [
            [{"document_id": "doc-a", "idx": 0, "arm_score": 0.9}],
            [],
            [{"term_idx": 0, "df": 1}, {"term_idx": 1, "df": 1}],
            [{"document_id": "doc-a", "idx": 0, "arm_score": 50.0}],
            [_sample_passage_row("doc-a", 0, text="alpha beta")],
            [],
        ]
    )
    await OracleKnowledgeStore(AsyncMock(return_value=_SeqBackend(conn))).search(
        "bank-1", query_text="alpha beta", vector=[0.1, 0.2], top_k=3, around=0, filters=SearchFilters()
    )
    arm1_sql = next(sql for sql, _ in conn.executed if "kb_passages x" in sql and "FETCH EXACT FIRST" in sql)
    arm2_sql = next(
        sql for sql, _ in conn.executed if "kb_passage_vectors x" in sql and "GROUP BY x.document_id, x.idx" in sql
    )
    arm3_sql = next(sql for sql, _ in conn.executed if "ORDER BY SCORE(1) DESC" in sql)
    assert (
        "ORDER BY VECTOR_DISTANCE(x.embedding, $1, COSINE), x.document_id ASC, x.idx ASC FETCH EXACT FIRST" in arm1_sql
    )
    assert (
        "ORDER BY MAX(1 - VECTOR_DISTANCE(x.embedding, $1, COSINE)) DESC, x.document_id ASC, x.idx ASC FETCH FIRST"
        in arm2_sql
    )
    assert "ORDER BY SCORE(1) DESC, x.document_id ASC, x.idx ASC FETCH FIRST" in arm3_sql


@pytest.mark.asyncio
async def test_kb_parallel_search_stage3_elimination_and_cancellation() -> None:
    pool = _ParallelKbPool()
    store = OracleKnowledgeStore(AsyncMock(return_value=pool))
    result = await store.search("kb-alpha", [1.0, 0.0], top_k=5, query_text="oracle vector", filters=SearchFilters())
    assert [h.document.document_id for h in result.hits] == ["doc-1", "doc-2"]
    assert result.hits[0].explain.roles["sentence"] == pytest.approx(0.98)
    assert result.hits[0].explain.roles["window"] == pytest.approx(0.85)
    assert "sentence" not in result.hits[1].explain.roles

    joined_sql = "\n".join(q for c in pool.conns for q in c.queries)
    for token in (
        "AS found_bank",
        "AS total_n",
        "FIRST_ROWS(",
        "DOMAIN_INDEX_SORT",
        "FROM JSON_TABLE($3",
        "ORDERED USE_NL(p d)",
        "INDEX(p (bank_id document_id idx))",
        "INDEX(d (bank_id document_id))",
        "INDEX(v (bank_id document_id idx role n))",
    ):
        assert token in joined_sql
    assert "GROUP BY v.document_id, v.idx" not in joined_sql

    missing_pool = _ParallelKbPool(bank_exists=False, slow_vector=True)
    with pytest.raises(KnowledgeBankNotFound):
        await OracleKnowledgeStore(AsyncMock(return_value=missing_pool)).search(
            "missing-kb", [1.0, 0.0], top_k=5, query_text="oracle", filters=SearchFilters()
        )
    assert missing_pool.cancelled_flag == [True]


@pytest.mark.asyncio
async def test_kb_parallel_search_pool_size_one_with_acquire_retry_no_deadlock(monkeypatch: pytest.MonkeyPatch) -> None:
    sem = asyncio.Semaphore(1)
    acquire_calls = 0
    retried_task: asyncio.Task[Any] | None = None
    kw_entered_df = asyncio.Event()
    bank_retry_blocked = asyncio.Event()
    bank_waited_behind_kw = False

    class _BarrierKbConn(_ParallelKbConn):
        async def fetch(self, sql: str, *args: Any) -> list[Any]:
            if "AS df" in sql:
                kw_entered_df.set()
                await asyncio.wait_for(bank_retry_blocked.wait(), timeout=1.0)
            return await super().fetch(sql, *args)

    class _SingleConnRetryPool:
        backend_type = "oracle"
        supports_parallel_queries = True

        def __init__(self) -> None:
            self.ops = OracleOps()
            self.conn = _BarrierKbConn(bank_exists=True, slow_vector=False, cancelled_flag=[])

        async def acquire(self) -> _BarrierKbConn:
            nonlocal acquire_calls, retried_task, bank_waited_behind_kw
            acquire_calls += 1
            if acquire_calls == 1:
                retried_task = asyncio.current_task()
                raise asyncio.TimeoutError("simulated pool timeout")
            if asyncio.current_task() is retried_task:
                await asyncio.wait_for(kw_entered_df.wait(), timeout=1.0)
                bank_waited_behind_kw = True
                bank_retry_blocked.set()
            await sem.acquire()
            return self.conn

        async def release(self, _c: _BarrierKbConn) -> None:
            sem.release()

        def get_size(self) -> int:
            return 1

        def get_idle_size(self) -> int:
            return 0 if sem.locked() else 1

    monkeypatch.setattr("hindsight_api.engine.db_utils._backoff_delay", lambda *_args: 0.05)
    store = OracleKnowledgeStore(AsyncMock(return_value=_SingleConnRetryPool()))
    result = await asyncio.wait_for(
        store.search("kb-alpha", [1.0, 0.0], top_k=5, query_text="oracle vector", filters=SearchFilters()), timeout=2.0
    )
    assert bank_waited_behind_kw is True
    assert [h.document.document_id for h in result.hits] == ["doc-1", "doc-2"]
    assert "keyword" in result.hits[0].explain.found_by
