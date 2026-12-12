"""Tests for v1.3.2 Oracle compatibility and Wave-4 Oracle curation & retrieval upgrades.

Deterministic unit tests cover pure logic (config validation, sigmoid temperature math,
failover temperature propagation, and post-cooldown cron scheduling). Live Oracle 26ai E2E
tests verify keyset pagination, slim hydration + enable_trace=True through MemoryEngine,
dedup exact-scope/adjudication/locks, and real MaintenanceLoop cooldown recovery.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import os
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, cast

import pytest
import pytest_asyncio

from hindsight_api._oracle_config import (
    DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE,
    OracleRerankerConfig,
)
from hindsight_api.config import (
    DEFAULT_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS,
    ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS,
    HindsightConfig,
    clear_config_cache,
)
from hindsight_api.engine.consolidation import consolidator
from hindsight_api.engine.cross_encoder import CrossEncoderModel, MultiCrossEncoder
from hindsight_api.engine.embeddings import Embeddings
from hindsight_api.engine.maintenance import MaintenanceLoop
from hindsight_api.engine.memories import get_memories
from hindsight_api.engine.memories.base import DocumentCursor
from hindsight_api.engine.memories.ora import slim_recall as ora_slim_recall
from hindsight_api.engine.memories.pg import documents as pg_documents
from hindsight_api.engine.memories.pg import reads as pg_reads
from hindsight_api.engine.memory_engine import MemoryEngine, _mm_refresh_paused_clause
from hindsight_api.engine.oracle_indb import OracleInDbCrossEncoder
from hindsight_api.engine.query_analyzer import DateparserQueryAnalyzer
from hindsight_api.engine.response_models import LLMCallResult, TokenUsage
from hindsight_api.engine.schema import fq_store_table, fq_table
from hindsight_api.engine.search.reranking import CrossEncoderReranker
from hindsight_api.engine.search.types import MergedCandidate, RetrievalResult
from hindsight_api.engine.task_backend import WorkerTaskBackend
from hindsight_api.models import RequestContext
from hindsight_api.tracing import unregister_span_recorder

# ---------------------------------------------------------------------------
# Pure Deterministic Unit Tests (Config, Sigmoid Math, Failover, Scheduling)
# ---------------------------------------------------------------------------


def _make_candidates(n: int) -> list[MergedCandidate]:
    return [
        MergedCandidate(
            retrieval=RetrievalResult(id=str(uuid.uuid4()), text=f"Fact {i}", fact_type="world"),
            rrf_score=1.0 / (i + 1),
        )
        for i in range(n)
    ]


def _unit_vec_floats(index: int, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


def _unit_vec(index: int, dim: int = 384) -> str:
    return str(_unit_vec_floats(index, dim))


def _mm_schedule_row(mm_id: str, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_name": "public",
        "bank_id": "b1",
        "mental_model_id": mm_id,
        "refresh_cron": None,
        "full_refresh_cron": None,
        "refresh_after_consolidation": False,
        "last_refreshed_at": None,
        "last_full_refreshed_at": None,
        "last_refresh_failed_at": None,
    }
    base.update(overrides)
    return base


class _StubMember(CrossEncoderModel):
    def __init__(self, provider: str, **opts: Any) -> None:
        self._provider = provider
        self._scores: list[float] | None = opts.get("scores")
        self._error: Exception | None = opts.get("error")
        if opts.get("sigmoid_temperature") is not None:
            self.sigmoid_temperature = opts["sigmoid_temperature"]

    @property
    def provider_name(self) -> str:
        return self._provider

    async def initialize(self) -> None:
        return None

    async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self._error is not None:
            raise self._error
        assert self._scores is not None
        return list(self._scores[: len(pairs)])


class _StubEmbeddings(Embeddings):
    def __init__(self, *, default_index: int = 1, dim: int = 384) -> None:
        self._dim = dim
        self.default_index = default_index

    @property
    def provider_name(self) -> str:
        return "stub"

    @property
    def dimension(self) -> int:
        return self._dim

    async def initialize(self) -> None:
        return None

    async def encode(self, texts: list[str]) -> list[list[float]]:
        vec = _unit_vec_floats(self.default_index, self._dim)
        return [list(vec) for _ in texts]


class _StubLLM:
    """Minimal external-LLM boundary double that records calls and returns scripted JSON."""

    provider = "stub"

    def __init__(self, responder: Callable[[str, list[dict[str, Any]]], str]) -> None:
        self._responder = responder
        self.calls: list[tuple[str, list[dict[str, Any]]]] = []

    def with_config(self, *_args: Any, **_kwargs: Any) -> _StubLLM:
        return self

    async def cleanup(self) -> None:
        return None

    async def call(self, *, messages: list[dict[str, Any]], scope: str = "", **kwargs: Any) -> LLMCallResult:
        self.calls.append((scope, messages))
        raw = self._responder(scope, messages)
        response_format = kwargs.get("response_format")
        skip_validation = bool(kwargs.get("skip_validation", False))
        if response_format is not None and not skip_validation:
            content: Any = response_format.model_validate_json(raw)
        elif skip_validation:
            content = json.loads(raw)
        else:
            content = raw
        return LLMCallResult(content=content, usage=TokenUsage())


def test_wave4c_oracle_reranker_config_reads_and_validates_sigmoid_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    """OracleRerankerConfig defaults sigmoid_temperature to 3.5 and rejects non-positive values."""
    monkeypatch.delenv("HINDSIGHT_API_RERANKER_ORACLE_SIGMOID_TEMPERATURE", raising=False)
    cfg = OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")
    assert cfg.sigmoid_temperature == pytest.approx(DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE)
    assert cfg.sigmoid_temperature == pytest.approx(3.5)

    monkeypatch.setenv("HINDSIGHT_API_RERANKER_ORACLE_SIGMOID_TEMPERATURE", "2.5")
    assert OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_").sigmoid_temperature == pytest.approx(2.5)

    monkeypatch.setenv("HINDSIGHT_API_RERANKER_ORACLE_SIGMOID_TEMPERATURE", "0")
    with pytest.raises(ValueError, match="finite number > 0"):
        OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")

    with pytest.raises(ValueError, match="sigmoid_temperature"):
        OracleInDbCrossEncoder(database_url=None, sigmoid_temperature=-1.0)


@pytest.mark.asyncio
async def test_wave4c_oracle_sigmoid_calibration_preserves_order_and_separation() -> None:
    """T=3.5 calibration preserves monotonicity, avoids saturation, and calibrates [0, 1] logits."""
    raw_logits = [7.0, 5.0, 3.5, 0.8, 0.2, -3.5]
    reranker = CrossEncoderReranker(cross_encoder=_StubMember("oracle", scores=raw_logits, sigmoid_temperature=3.5))
    reranker._initialized = True
    results = (await reranker.rerank("oracle query", _make_candidates(len(raw_logits)))).results

    norms = [r.cross_encoder_score_normalized for r in results]
    expected = [1.0 / (1.0 + math.exp(-x / 3.5)) for x in raw_logits]
    assert norms == pytest.approx(expected, rel=1e-6)
    assert all(a > b for a, b in zip(norms, norms[1:], strict=False))
    assert norms[0] - norms[2] > 0.14
    assert norms[2] * 1.10 < norms[0]

    unit_logits = [0.8, 0.2]
    unit_reranker = CrossEncoderReranker(
        cross_encoder=_StubMember("oracle", scores=unit_logits, sigmoid_temperature=3.5)
    )
    unit_reranker._initialized = True
    unit_results = (await unit_reranker.rerank("weak match", _make_candidates(2))).results
    assert [r.cross_encoder_score_normalized for r in unit_results] == pytest.approx(
        [1.0 / (1.0 + math.exp(-x / 3.5)) for x in unit_logits], rel=1e-6
    )


@pytest.mark.asyncio
async def test_wave4c_failover_chain_preserves_effective_oracle_temperature() -> None:
    """MultiCrossEncoder failover propagates the serving member's configured sigmoid_temperature."""
    raw_logits = [6.0, 2.0]
    chains = [
        (
            MultiCrossEncoder(
                [
                    _StubMember("tei", error=RuntimeError("tei down")),
                    _StubMember("oracle", scores=raw_logits, sigmoid_temperature=2.2),
                ]
            ),
            2.2,
        ),
        (
            MultiCrossEncoder(
                [
                    _StubMember("oracle", error=RuntimeError("primary oracle down"), sigmoid_temperature=1.5),
                    _StubMember("oracle", scores=raw_logits, sigmoid_temperature=5.0),
                ]
            ),
            5.0,
        ),
    ]
    for chain, expected_temp in chains:
        reranker = CrossEncoderReranker(cross_encoder=chain)
        reranker._initialized = True
        res = await reranker.rerank("query", _make_candidates(2))
        assert res.provider_name == "oracle"
        assert [r.cross_encoder_score_normalized for r in res.results] == pytest.approx(
            [1.0 / (1.0 + math.exp(-x / expected_temp)) for x in raw_logits], rel=1e-6
        )


def test_wave4d_failed_refresh_cooldown_config_and_predicate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cooldown defaults to 6h (21600s), supports 0 and -1, and computes exact UTC cutoffs."""
    monkeypatch.delenv(ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS, raising=False)
    assert HindsightConfig.from_env().mental_model_failed_refresh_cooldown_seconds == (
        DEFAULT_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS
    )
    assert DEFAULT_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS == 21600

    monkeypatch.setenv(ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS, "0")
    assert HindsightConfig.from_env().mental_model_failed_refresh_cooldown_seconds == 0

    monkeypatch.setenv(ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS, "-1")
    assert HindsightConfig.from_env().mental_model_failed_refresh_cooldown_seconds == -1

    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    sql, params = _mm_refresh_paused_clause(3, now=now, cooldown_seconds=21600)
    assert "last_refresh_failed_at > $3" in sql
    assert params == [now - timedelta(hours=6)]
    assert _mm_refresh_paused_clause(3, now=now, cooldown_seconds=0) == ("1 = 0", [])
    perpetual_sql, perpetual_params = _mm_refresh_paused_clause(3, now=now, cooldown_seconds=-1)
    assert "last_refresh_failed_at > $" not in perpetual_sql
    assert perpetual_params == []


def test_wave4d_post_cooldown_respects_full_refresh_cron_schedule() -> None:
    """Post-cooldown recovery must not promote cron-only models outside their cron window."""
    saturday = datetime(2026, 12, 12, 11, 0, tzinfo=timezone.utc)
    sunday = datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc)
    last_sunday = datetime(2026, 12, 6, 3, 5, tzinfo=timezone.utc)
    wednesday = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    failed_7h_ago = saturday - timedelta(hours=7)

    sunday_full_only = _mm_schedule_row(
        "mm-full-sunday",
        full_refresh_cron="0 3 * * 0",
        last_refreshed_at=wednesday,
        last_full_refreshed_at=last_sunday,
        last_refresh_failed_at=failed_7h_ago,
    )
    sunday_refresh_only = _mm_schedule_row(
        "mm-cron-sunday",
        refresh_cron="0 3 * * 0",
        last_refreshed_at=last_sunday,
        last_refresh_failed_at=failed_7h_ago,
    )
    after_cons_ready = _mm_schedule_row(
        "mm-after-cons-ready",
        refresh_after_consolidation=True,
        last_refreshed_at=wednesday,
        last_refresh_failed_at=failed_7h_ago,
    )
    after_cons_paused = _mm_schedule_row(
        "mm-after-cons-paused",
        refresh_after_consolidation=True,
        last_refreshed_at=wednesday,
        last_refresh_failed_at=saturday - timedelta(hours=1),
    )

    rows = [sunday_full_only, sunday_refresh_only, after_cons_ready, after_cons_paused]
    due_sat = MaintenanceLoop._collect_due_mm_refreshes(rows, saturday, cooldown_seconds=21600)
    assert [(item.row["mental_model_id"], item.full) for item in due_sat] == [("mm-after-cons-ready", False)]
    assert MaintenanceLoop._collect_due_mm_refreshes(rows, saturday, cooldown_seconds=-1) == []

    due_sun = MaintenanceLoop._collect_due_mm_refreshes(
        [sunday_full_only, sunday_refresh_only], sunday, cooldown_seconds=21600
    )
    assert [(item.row["mental_model_id"], item.full) for item in due_sun] == [
        ("mm-full-sunday", True),
        ("mm-cron-sunday", False),
    ]


# ---------------------------------------------------------------------------
# Live Oracle 26ai E2E Functional Tests
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(scope="function")
async def oracle_engine(oracle_db_url: str) -> AsyncIterator[MemoryEngine]:
    """Initialize a real MemoryEngine backed by live Oracle 26ai with stubbed ML/LLM edges."""
    old_backend = os.environ.get("HINDSIGHT_API_DATABASE_BACKEND")
    os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = "oracle"
    clear_config_cache()
    engine = MemoryEngine(
        db_url=oracle_db_url,
        memory_llm_provider="openai",
        memory_llm_api_key="test-key",
        memory_llm_model="gpt-4o-mini",
        embeddings=_StubEmbeddings(default_index=1, dim=384),
        cross_encoder=_StubMember("oracle", scores=[1.0] * 32, sigmoid_temperature=3.5),
        query_analyzer=DateparserQueryAnalyzer(),
        pool_min_size=2,
        pool_max_size=6,
        run_migrations=False,
        task_backend=WorkerTaskBackend(),
        skip_llm_verification=True,
    )
    await engine.initialize()
    try:
        yield engine
    finally:
        try:
            await engine.close()
        finally:
            unregister_span_recorder(engine._llm_recorder)
        if old_backend is None:
            os.environ.pop("HINDSIGHT_API_DATABASE_BACKEND", None)
        else:
            os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = old_backend
        clear_config_cache()


@pytest_asyncio.fixture(scope="function")
async def oracle_bank(oracle_engine: MemoryEngine) -> AsyncIterator[tuple[MemoryEngine, Any, str]]:
    """Create and clean up an isolated bank in live Oracle 26ai."""
    backend = oracle_engine._backend
    bank_id = f"w4-{uuid.uuid4().hex[:12]}"
    async with backend.acquire() as conn:
        await conn.execute(f"INSERT INTO {fq_table('banks')} (bank_id, name) VALUES ($1, $2)", bank_id, bank_id)
    try:
        yield oracle_engine, backend, bank_id
    finally:
        async with backend.acquire() as conn:
            await conn.execute(
                f"DELETE FROM {fq_store_table('observation_sources')} "
                f"WHERE observation_id IN (SELECT id FROM {fq_store_table('memory_units')} WHERE bank_id = $1)",
                bank_id,
            )
            for table_fn, table_name in (
                (fq_table, "async_operations"),
                (fq_table, "mental_models"),
                (fq_store_table, "memory_units"),
                (fq_store_table, "documents"),
                (fq_table, "banks"),
            ):
                await conn.execute(f"DELETE FROM {table_fn(table_name)} WHERE bank_id = $1", bank_id)


async def _insert_unit(conn: Any, bank_id: str, **row: Any) -> None:
    source_ids: list[uuid.UUID] | None = row.get("source_ids")
    await conn.execute(
        f"INSERT INTO {fq_store_table('memory_units')} "
        "(id, bank_id, text, context, fact_type, embedding, tags, metadata, "
        "source_memory_ids, proof_count, event_date, created_at, updated_at) "
        "VALUES ($1, $2, $3, 'ctx', $4, $5::vector, $6, $7, $8, $9, $10, $10, $10)",
        row["uid"],
        bank_id,
        row["text"],
        row["fact_type"],
        row["emb"],
        row["tags"],
        row.get("metadata") or {},
        source_ids,
        len(source_ids) if source_ids else 1,
        row["event_date"],
    )


async def _insert_mm_rows(
    conn: Any,
    bank_id: str,
    rows: list[tuple[str, dict[str, Any], datetime, datetime | None, datetime, datetime]],
) -> None:
    for mm_id, trigger, last_ref, last_full, last_seen, failed_at in rows:
        await conn.execute(
            f"INSERT INTO {fq_table('mental_models')} "
            "(id, bank_id, subtype, name, description, source_query, content, trigger, "
            "last_refreshed_at, last_full_refreshed_at, last_memory_seen_at, last_refresh_failed_at) "
            "VALUES ($1, $2, 'pinned', $3, 'desc', 'status?', 'old content', $4, $5, $6, $7, $8)",
            mm_id,
            bank_id,
            f"Model {mm_id}",
            trigger,
            last_ref,
            last_full,
            last_seen,
            failed_at,
        )


@asynccontextmanager
async def _hold_row_lock(backend: Any, uid: uuid.UUID, bank_id: str) -> AsyncIterator[None]:
    """Hold an Oracle FOR UPDATE lock on a memory_units row across a concurrent operation."""
    lock_held, release_lock = asyncio.Event(), asyncio.Event()

    async def _worker() -> None:
        async with backend.acquire() as lock_conn:
            async with lock_conn.transaction():
                await lock_conn.fetchrow(
                    f"SELECT id FROM {fq_store_table('memory_units')} WHERE id = $1 AND bank_id = $2 FOR UPDATE",
                    uid,
                    bank_id,
                )
                lock_held.set()
                await release_lock.wait()

    holder = asyncio.create_task(_worker())
    try:
        await asyncio.wait_for(lock_held.wait(), timeout=5.0)
        yield
    finally:
        release_lock.set()
        await holder


async def _walk_memory_pages(backend: Any, bank_id: str) -> list[str]:
    seen: list[str] = []
    token = ""
    async with backend.acquire() as conn:
        for _ in range(10):
            page = await pg_reads.scan_memories(
                conn=conn, fq_table=fq_store_table, bank_id=bank_id, limit=1, page_token=token
            )
            seen.extend(m.text for m in page.memories)
            if not page.next_page_token:
                return seen
            token = page.next_page_token
    pytest.fail(f"scan_memories looped infinitely; seen={seen}")


async def _walk_document_pages(backend: Any, bank_id: str, time_field: str | None) -> list[str]:
    seen: list[str] = []
    cursor = None
    for _ in range(10):
        res = await pg_documents.list_documents(
            backend=backend,
            fq_table=fq_store_table,
            bank_id=bank_id,
            search_query=None,
            tags=None,
            tags_match="any",
            tag_groups=None,
            time_field=time_field,
            start_date=None,
            end_date=None,
            limit=1,
            offset=0,
            cursor=cursor,
        )
        seen.extend(item["id"] for item in res["items"])
        next_token = res["next_cursor"]
        if next_token is None:
            return seen
        cursor = DocumentCursor.decode(next_token)
    pytest.fail(f"list_documents(time_field={time_field}) looped infinitely; seen={seen}")


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_keyset_pagination_microsecond_timestamps_no_loop(
    oracle_bank: tuple[MemoryEngine, Any, str],
) -> None:
    """Fix 1 E2E: scan_memories and list_documents paginate sub-second timestamps without looping or skipping."""
    _engine, backend, bank_id = oracle_bank
    base = datetime(2026, 12, 10, 14, 30, 45, tzinfo=timezone.utc)
    emb = _unit_vec(1)
    async with backend.acquire() as conn:
        for idx in range(1, 5):
            ts = base.replace(microsecond=idx * 111111)
            await _insert_unit(
                conn, bank_id, uid=uuid.uuid4(), text=f"mem-{idx}", fact_type="world", emb=emb, tags=[], event_date=ts
            )
            await conn.execute(
                f"INSERT INTO {fq_store_table('documents')} (id, bank_id, original_text, created_at, updated_at) "
                "VALUES ($1, $2, $3, $4, $4)",
                f"doc-{idx}",
                bank_id,
                f"content-{idx}",
                ts,
            )

    assert await _walk_memory_pages(backend, bank_id) == ["mem-1", "mem-2", "mem-3", "mem-4"]
    assert await _walk_document_pages(backend, bank_id, None) == ["doc-4", "doc-3", "doc-2", "doc-1"]
    assert await _walk_document_pages(backend, bank_id, "created_at") == ["doc-4", "doc-3", "doc-2", "doc-1"]


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_slim_hydration_concurrent_retag_and_delete_no_leak(
    oracle_bank: tuple[MemoryEngine, Any, str],
) -> None:
    """Fix 2 E2E: slim hydration drops concurrently retagged or deleted rows without leaking payloads."""
    _engine, backend, bank_id = oracle_bank
    u_keep, u_retag, u_delete = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    emb = _unit_vec(7)
    ts = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)

    async with backend.acquire() as conn:
        for uid, text, tag_k in (
            (u_keep, "Scope A survivor payload", "keep"),
            (u_retag, "Secret moving from A to B", "retag"),
            (u_delete, "Deleted mid-recall payload", "delete"),
        ):
            await _insert_unit(
                conn,
                bank_id,
                uid=uid,
                text=text,
                fact_type="world",
                emb=emb,
                tags=["scope-a"],
                event_date=ts,
                metadata={"k": tag_k},
            )

    store = get_memories()
    token = ora_slim_recall.enter_oracle_slim_recall(backend)
    try:
        grouped = await store.recall_unified(
            conn=backend,
            bank_id=bank_id,
            fact_types=["world"],
            query_embedding=emb,
            query_text="payload",
            limit=10,
            tags=["scope-a"],
            tags_match="all_strict",
            enable_graph=False,
            enable_text_search=False,
        )
        slim_hits = grouped["world"].semantic
        assert {r.id for r in slim_hits} == {str(u_keep), str(u_retag), str(u_delete)}
        assert all(r.hydrated is False and r.text == "" for r in slim_hits)

        async with backend.acquire() as conn:
            await conn.execute(
                f"UPDATE {fq_store_table('memory_units')} SET tags = $1 WHERE id = $2 AND bank_id = $3",
                ["scope-b"],
                u_retag,
                bank_id,
            )
            await conn.execute(
                f"DELETE FROM {fq_store_table('memory_units')} WHERE id = $1 AND bank_id = $2", u_delete, bank_id
            )

        await store.hydrate_results(bank_id=bank_id, results=slim_hits)
        assert [r.id for r in slim_hits] == [str(u_keep)]
        assert slim_hits[0].text == "Scope A survivor payload"
        assert slim_hits[0].metadata == {"k": "keep"}
    finally:
        ora_slim_recall.exit_oracle_slim_recall(token)


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_enable_trace_disables_slim_recall(
    oracle_bank: tuple[MemoryEngine, Any, str],
) -> None:
    """Fix 4 E2E: MemoryEngine.recall_async with enable_trace=True disables slim so trace has full text/context."""
    engine, backend, bank_id = oracle_bank
    cast(_StubEmbeddings, engine.embeddings).default_index = 7
    u_keep = uuid.uuid4()
    ts = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    async with backend.acquire() as conn:
        await _insert_unit(
            conn,
            bank_id,
            uid=u_keep,
            text="Scope A survivor payload",
            fact_type="world",
            emb=_unit_vec(7),
            tags=["scope-a"],
            event_date=ts,
            metadata={"k": "keep"},
        )

    traced = await engine.recall_async(
        bank_id=bank_id,
        query="payload",
        fact_type=["world"],
        tags=["scope-a"],
        tags_match="all_strict",
        enable_trace=True,
        request_context=RequestContext(),
    )
    assert traced.trace is not None
    semantic_blocks = [b for b in traced.trace["retrieval_results"] if b["method_name"] == "semantic"]
    assert len(semantic_blocks) == 1 and len(semantic_blocks[0]["results"]) == 1
    semantic_hit = semantic_blocks[0]["results"][0]
    assert semantic_hit["node_id"] == str(u_keep)
    assert semantic_hit["text"] == "Scope A survivor payload"
    assert semantic_hit["context"] == "ctx"
    assert traced.trace["rrf_merged"][0]["text"] == "Scope A survivor payload"

    untraced = await engine.recall_async(
        bank_id=bank_id,
        query="payload",
        fact_type=["world"],
        tags=["scope-a"],
        tags_match="all_strict",
        enable_trace=False,
        request_context=RequestContext(),
    )
    assert untraced.trace is None
    assert [r.id for r in untraced.results] == [str(u_keep)]
    assert untraced.results[0].text == "Scope A survivor payload"


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_dedup_exact_scope_and_under_lock_revalidation(
    oracle_bank: tuple[MemoryEngine, Any, str],
) -> None:
    """Fix 3A E2E: dedup blocks [A]->[A,B] during probe and rejects concurrent retag under FOR UPDATE lock."""
    engine, backend, bank_id = oracle_bank
    emb = _unit_vec(11)
    src_1, src_2, src_3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    obs_ab, obs_a, obs_global, obs_upd = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    t0, t1 = datetime(2026, 12, 10, 10, tzinfo=timezone.utc), datetime(2026, 12, 11, 10, tzinfo=timezone.utc)

    async with backend.acquire() as conn:
        for sid, label in ((src_1, "Fact 1"), (src_2, "Fact 2"), (src_3, "Fact 3")):
            await _insert_unit(
                conn, bank_id, uid=sid, text=label, fact_type="world", emb=emb, tags=["A"], event_date=t0
            )
        for uid, text, tags in ((obs_ab, "AB obs", ["A", "B"]), (obs_global, "Global obs", [])):
            await _insert_unit(
                conn,
                bank_id,
                uid=uid,
                text=text,
                fact_type="observation",
                emb=emb,
                tags=tags,
                event_date=t0,
                source_ids=[src_1],
            )

    store = get_memories()
    merge_llm = _StubLLM(lambda _scope, _msgs: '{"action": "merge", "text": "Merged obs", "reason": "same"}')
    cfg = dataclasses.replace(
        HindsightConfig.from_env(), consolidation_dedup_threshold=0.90, llm_temperature_consolidation=0.0
    )

    blocked = await consolidator._dedup_adjudicate(backend, engine, bank_id, cfg, merge_llm, "A obs", emb, ["A"], None)
    assert blocked.best_id is None and blocked.should_merge is False and merge_llm.calls == []

    async with backend.acquire() as conn:
        await _insert_unit(
            conn,
            bank_id,
            uid=obs_a,
            text="A obs",
            fact_type="observation",
            emb=emb,
            tags=["A"],
            event_date=t0,
            source_ids=[src_1],
        )
    matched_a = await consolidator._dedup_adjudicate(
        backend, engine, bank_id, cfg, merge_llm, "A obs v2", emb, ["A"], None
    )
    matched_g = await consolidator._dedup_adjudicate(
        backend, engine, bank_id, cfg, merge_llm, "Global v2", emb, [], None
    )
    assert matched_a.best_id == str(obs_a) and matched_a.should_merge is True and matched_g.best_id == str(obs_global)

    async with backend.acquire() as conn:
        async with conn.transaction():
            assert await store.fold_sources_into_observation(
                conn=conn,
                fq_table=fq_store_table,
                bank_id=bank_id,
                observation_id=str(obs_a),
                expected_text="A obs",
                merged_text="Merged A",
                source_memory_ids=[src_2],
                bounds=consolidator._TemporalBounds(event_date=t1),
                embeddings=engine.embeddings,
                expected_tags=["A"],
            )
        await conn.execute(
            f"UPDATE {fq_store_table('memory_units')} SET tags = $1 WHERE id = $2 AND bank_id = $3",
            ["A", "B"],
            obs_a,
            bank_id,
        )
        await _insert_unit(
            conn,
            bank_id,
            uid=obs_upd,
            text="Upd A",
            fact_type="observation",
            emb=emb,
            tags=["A"],
            event_date=t1,
            source_ids=[src_3],
        )
        async with conn.transaction():
            assert not await store.fold_sources_into_observation(
                conn=conn,
                fq_table=fq_store_table,
                bank_id=bank_id,
                observation_id=str(obs_a),
                expected_text="Merged A",
                merged_text="Blocked",
                source_memory_ids=[src_3],
                bounds=consolidator._TemporalBounds(event_date=t1),
                embeddings=engine.embeddings,
                expected_tags=["A"],
            )
            assert not await store.fold_observation_into_twin(
                conn=conn,
                fq_table=fq_store_table,
                bank_id=bank_id,
                observation_id=str(obs_upd),
                observation_text="Upd A",
                twin_id=str(obs_a),
                twin_text="Merged A",
                merged_text="Blocked",
                embeddings=engine.embeddings,
                expected_tags=["A"],
            )


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_dedup_keep_decision_skips_for_update_lock(
    oracle_bank: tuple[MemoryEngine, Any, str],
) -> None:
    """Fix 3B E2E: real dedup adjudication with keep verdict skips FOR UPDATE on the candidate twin."""
    engine, backend, bank_id = oracle_bank
    cast(_StubEmbeddings, engine.embeddings).default_index = 13
    emb = _unit_vec(13)
    src_id, twin_id = uuid.uuid4(), uuid.uuid4()
    t0 = datetime(2026, 12, 10, 10, tzinfo=timezone.utc)

    async with backend.acquire() as conn:
        await _insert_unit(
            conn, bank_id, uid=src_id, text="Fact", fact_type="world", emb=emb, tags=["A"], event_date=t0
        )
        await _insert_unit(
            conn,
            bank_id,
            uid=twin_id,
            text="Twin",
            fact_type="observation",
            emb=emb,
            tags=["A"],
            event_date=t0,
            source_ids=[src_id],
        )
        src_updated_at = await conn.fetchval(
            f"SELECT updated_at FROM {fq_store_table('memory_units')} WHERE id = $1 AND bank_id = $2", src_id, bank_id
        )

    def _stub_consolidation_llm(scope: str, _messages: list[dict[str, Any]]) -> str:
        if scope == "consolidation_dedup":
            return '{"action": "keep", "text": "", "reason": "distinct observation"}'
        return (
            '{"facts": [{"fact_id": "F1", "about": "topic", "kind": "lasting", '
            '"existing": [], "adds": "yes", "new": ["Distinct A obs"]}], "deletes": []}'
        )

    stub_llm = _StubLLM(_stub_consolidation_llm)
    engine._consolidation_llm_config = cast(Any, stub_llm)
    cfg = dataclasses.replace(
        HindsightConfig.from_env(),
        consolidation_dedup_threshold=0.90,
        max_observations_per_scope=-1,
        llm_temperature_consolidation=0.0,
    )

    async with _hold_row_lock(backend, twin_id, bank_id):
        results, _deleted, failed = await asyncio.wait_for(
            consolidator._process_memory_batch(
                pool=backend,
                memory_engine=engine,
                llm_config=stub_llm,
                bank_id=bank_id,
                memories=[{"id": str(src_id), "text": "Fact", "tags": ["A"], "updated_at": src_updated_at}],
                request_context=RequestContext(),
                config=cfg,
            ),
            timeout=5.0,
        )

    assert failed is False and results == [{"action": "created"}]
    dedup_calls = [msgs for scope, msgs in stub_llm.calls if scope == "consolidation_dedup"]
    assert len(dedup_calls) == 1 and "Twin" in dedup_calls[0][0]["content"]

    async with backend.acquire() as conn:
        rows = await conn.fetch(
            f"SELECT text FROM {fq_store_table('memory_units')} WHERE bank_id = $1 AND fact_type = 'observation'",
            bank_id,
        )
    assert sorted(row["text"] for row in rows) == ["Distinct A obs", "Twin"]


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_maintenance_mm_refresh_cooldown_recovery_deduplicated(
    oracle_bank: tuple[MemoryEngine, Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 6 E2E: real MaintenanceLoop + Oracle staleness recover post-cooldown without violating cron."""
    engine, backend, bank_id = oracle_bank
    now = datetime.now(timezone.utc)
    suffix = uuid.uuid4().hex[:6]
    mm_paused, mm_ready, mm_fresh = f"mm-paused-{suffix}", f"mm-ready-{suffix}", f"mm-fresh-{suffix}"
    mm_full_not_due, mm_cron_not_due, mm_full_due = (
        f"mm-full-not-due-{suffix}",
        f"mm-cron-not-due-{suffix}",
        f"mm-full-due-{suffix}",
    )
    not_due_dow = (now + timedelta(days=2)).isoweekday() % 7
    due_dow = (now - timedelta(days=2)).isoweekday() % 7

    async with backend.acquire() as conn:
        await _insert_unit(
            conn,
            bank_id,
            uid=uuid.uuid4(),
            text="Fresh world memory",
            fact_type="world",
            emb=_unit_vec(17),
            tags=[],
            event_date=now - timedelta(hours=2),
        )
        await _insert_mm_rows(
            conn,
            bank_id,
            [
                (
                    mm_paused,
                    {"refresh_after_consolidation": True},
                    now - timedelta(hours=24),
                    None,
                    now - timedelta(hours=24),
                    now - timedelta(hours=1),
                ),
                (
                    mm_ready,
                    {"refresh_after_consolidation": True},
                    now - timedelta(hours=24),
                    None,
                    now - timedelta(hours=24),
                    now - timedelta(hours=7),
                ),
                (
                    mm_fresh,
                    {"refresh_after_consolidation": True},
                    now - timedelta(hours=24),
                    None,
                    now - timedelta(minutes=10),
                    now - timedelta(hours=7),
                ),
                (
                    mm_full_not_due,
                    {"full_refresh_cron": f"0 3 * * {not_due_dow}"},
                    now - timedelta(hours=10),
                    now - timedelta(hours=12),
                    now - timedelta(hours=24),
                    now - timedelta(hours=7),
                ),
                (
                    mm_cron_not_due,
                    {"refresh_cron": f"0 3 * * {not_due_dow}"},
                    now - timedelta(hours=10),
                    None,
                    now - timedelta(hours=24),
                    now - timedelta(hours=7),
                ),
                (
                    mm_full_due,
                    {"full_refresh_cron": f"0 3 * * {due_dow}"},
                    now - timedelta(days=8),
                    now - timedelta(days=10),
                    now - timedelta(hours=24),
                    now - timedelta(hours=7),
                ),
            ],
        )

    monkeypatch.setenv(ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS, "21600")
    clear_config_cache()
    assert await engine._automatic_refresh_paused(bank_id, mm_paused) is True
    assert await engine._automatic_refresh_paused(bank_id, mm_ready) is False

    loop = MaintenanceLoop(engine=engine)
    await loop._run_scheduled_mm_refresh()
    await loop._run_scheduled_mm_refresh()

    async with backend.acquire() as conn:
        ops = await conn.fetch(
            f"SELECT status, task_payload FROM {fq_table('async_operations')} "
            "WHERE bank_id = $1 AND operation_type = 'refresh_mental_model'",
            bank_id,
        )
    by_mm = {op["task_payload"]["mental_model_id"]: op for op in ops}
    assert len(ops) == 2 and set(by_mm) == {mm_ready, mm_full_due}
    assert all(op["status"] == "pending" for op in ops)
    assert by_mm[mm_ready]["task_payload"].get("_mode") is None
    assert by_mm[mm_full_due]["task_payload"].get("_mode") == "full"
