"""Tests for v1.3.2 Oracle compatibility and Wave-4 Oracle curation & retrieval upgrades.

Deterministic unit tests cover only pure logic (config validation, sigmoid temperature math,
and failover temperature propagation). Live Oracle 26ai E2E tests verify keyset pagination,
slim hydration under concurrent retag/delete, dedup exact-scope/locks, and cooldown recovery.
"""

from __future__ import annotations

import asyncio
import math
import os
import types
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import Any, cast
from unittest.mock import AsyncMock, patch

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
from hindsight_api.engine.db import create_database_backend
from hindsight_api.engine.maintenance import MaintenanceLoop
from hindsight_api.engine.memories.base import DocumentCursor
from hindsight_api.engine.memories.ora import slim_recall as ora_slim_recall
from hindsight_api.engine.memories.pg import documents as pg_documents
from hindsight_api.engine.memories.pg import reads as pg_reads
from hindsight_api.engine.memories.postgres import PostgresMemories
from hindsight_api.engine.memory_engine import MemoryEngine, _mm_refresh_paused_clause
from hindsight_api.engine.oracle_indb import OracleInDbCrossEncoder
from hindsight_api.engine.response_models import LLMCallResult, TokenUsage
from hindsight_api.engine.schema import fq_store_table, fq_table
from hindsight_api.engine.search.reranking import CrossEncoderReranker
from hindsight_api.engine.search.types import MergedCandidate, RetrievalResult
from hindsight_api.models import RequestContext

# ---------------------------------------------------------------------------
# Pure Deterministic Unit Tests (Config, Sigmoid Math, Failover Temperature)
# ---------------------------------------------------------------------------


def _make_candidates(n: int) -> list[MergedCandidate]:
    return [
        MergedCandidate(
            retrieval=RetrievalResult(id=str(uuid.uuid4()), text=f"Fact {i}", fact_type="world"),
            rrf_score=1.0 / (i + 1),
        )
        for i in range(n)
    ]


class _StubMember(CrossEncoderModel):
    def __init__(
        self,
        provider: str,
        *,
        scores: list[float] | None = None,
        error: Exception | None = None,
        sigmoid_temperature: float | None = None,
    ) -> None:
        self._provider = provider
        self._scores = scores
        self._error = error
        if sigmoid_temperature is not None:
            self.sigmoid_temperature = sigmoid_temperature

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


# ---------------------------------------------------------------------------
# Live Oracle 26ai E2E Functional Tests
# ---------------------------------------------------------------------------


def _unit_vec(index: int, dim: int = 384) -> str:
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return str(vec)


@pytest_asyncio.fixture(scope="function")
async def oracle_live_backend(oracle_db_url: str) -> AsyncIterator[Any]:
    """Initialize a live OracleBackend against the migrated test schema."""
    old_backend = os.environ.get("HINDSIGHT_API_DATABASE_BACKEND")
    os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = "oracle"
    clear_config_cache()
    backend = create_database_backend("oracle")
    await backend.initialize(oracle_db_url, min_size=2, max_size=6)
    try:
        yield backend
    finally:
        await backend.shutdown()
        if old_backend is None:
            os.environ.pop("HINDSIGHT_API_DATABASE_BACKEND", None)
        else:
            os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = old_backend
        clear_config_cache()


@pytest_asyncio.fixture(scope="function")
async def oracle_bank(oracle_live_backend: Any) -> AsyncIterator[tuple[Any, str]]:
    """Create and clean up an isolated bank in live Oracle 26ai."""
    bank_id = f"w4-{uuid.uuid4().hex[:12]}"
    async with oracle_live_backend.acquire() as conn:
        await conn.execute(f"INSERT INTO {fq_table('banks')} (bank_id, name) VALUES ($1, $2)", bank_id, bank_id)
    try:
        yield oracle_live_backend, bank_id
    finally:
        async with oracle_live_backend.acquire() as conn:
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


async def _insert_unit(
    conn: Any,
    bank_id: str,
    *,
    uid: uuid.UUID,
    text: str,
    fact_type: str,
    emb: str,
    tags: list[str],
    event_date: datetime,
    source_ids: list[uuid.UUID] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    await conn.execute(
        f"""
        INSERT INTO {fq_store_table("memory_units")}
            (id, bank_id, text, context, fact_type, embedding, tags, metadata,
             source_memory_ids, proof_count, event_date, created_at, updated_at)
        VALUES ($1, $2, $3, 'ctx', $4, $5::vector, $6, $7, $8, $9, $10, $10, $10)
        """,
        uid,
        bank_id,
        text,
        fact_type,
        emb,
        tags,
        metadata or {},
        source_ids,
        len(source_ids) if source_ids else 1,
        event_date,
    )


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
async def test_e2e_oracle_keyset_pagination_microsecond_timestamps_no_loop(oracle_bank: tuple[Any, str]) -> None:
    """Fix 1 E2E: scan_memories and list_documents paginate sub-second timestamps without looping or skipping."""
    backend, bank_id = oracle_bank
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
async def test_e2e_oracle_slim_hydration_concurrent_retag_and_delete_no_leak(oracle_bank: tuple[Any, str]) -> None:
    """Fixes 2 & 4 E2E: slim hydration re-enforces scope, drops deleted/retagged rows, and trace skips slim."""
    backend, bank_id = oracle_bank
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

    store = PostgresMemories({})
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
                f"DELETE FROM {fq_store_table('memory_units')} WHERE id = $1 AND bank_id = $2",
                u_delete,
                bank_id,
            )

        await store.hydrate_results(bank_id=bank_id, results=slim_hits)
        assert [r.id for r in slim_hits] == [str(u_keep)]
        assert slim_hits[0].text == "Scope A survivor payload"
        assert slim_hits[0].metadata == {"k": "keep"}
    finally:
        ora_slim_recall.exit_oracle_slim_recall(token)

    traced_hits = (
        await store.recall_unified(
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
    )["world"].semantic
    assert len(traced_hits) == 1 and traced_hits[0].text == "Scope A survivor payload"


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_dedup_exact_scope_and_under_lock_revalidation(oracle_bank: tuple[Any, str]) -> None:
    """Fix 3A E2E: dedup blocks [A]->[A,B] during probe and rejects concurrent retag under FOR UPDATE lock."""
    backend, bank_id = oracle_bank
    emb = _unit_vec(11)
    src_1, src_2, src_3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    obs_ab, obs_a, obs_global, obs_upd = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    t0 = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 11, 10, 0, 0, tzinfo=timezone.utc)

    async with backend.acquire() as conn:
        for sid, label in ((src_1, "Fact 1"), (src_2, "Fact 2"), (src_3, "Fact 3")):
            await _insert_unit(
                conn, bank_id, uid=sid, text=label, fact_type="world", emb=emb, tags=["A"], event_date=t0
            )
        await _insert_unit(
            conn,
            bank_id,
            uid=obs_ab,
            text="AB obs",
            fact_type="observation",
            emb=emb,
            tags=["A", "B"],
            event_date=t0,
            source_ids=[src_1],
        )
        await _insert_unit(
            conn,
            bank_id,
            uid=obs_global,
            text="Global obs",
            fact_type="observation",
            emb=emb,
            tags=[],
            event_date=t0,
            source_ids=[src_1],
        )

    store = PostgresMemories({})
    merge_llm = types.SimpleNamespace(
        call=AsyncMock(
            return_value=LLMCallResult(
                content='{"action": "merge", "text": "Merged obs", "reason": "same"}',
                usage=TokenUsage(),
            )
        )
    )
    cfg = types.SimpleNamespace(consolidation_dedup_threshold=0.90, llm_temperature_consolidation=0.0)
    dummy_engine = cast(MemoryEngine, types.SimpleNamespace(embeddings=object()))

    with patch("hindsight_api.engine.memories.get_memories", return_value=store):
        blocked = await consolidator._dedup_adjudicate(
            backend, dummy_engine, bank_id, cfg, merge_llm, "A obs", emb, tags=["A"], exclude_id=None
        )
        assert blocked.best_id is None and blocked.should_merge is False
        merge_llm.call.assert_not_awaited()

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
            backend, dummy_engine, bank_id, cfg, merge_llm, "A obs variant", emb, tags=["A"], exclude_id=None
        )
        assert matched_a.best_id == str(obs_a) and matched_a.should_merge is True
        matched_global = await consolidator._dedup_adjudicate(
            backend, dummy_engine, bank_id, cfg, merge_llm, "Global variant", emb, tags=[], exclude_id=None
        )
        assert matched_global.best_id == str(obs_global)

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
                embeddings=cast(Any, object()),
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
                embeddings=cast(Any, object()),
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
                embeddings=cast(Any, object()),
                expected_tags=["A"],
            )


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_dedup_keep_decision_skips_for_update_lock(oracle_bank: tuple[Any, str]) -> None:
    """Fix 3B E2E: a keep dedup verdict does not acquire FOR UPDATE on the candidate twin row."""
    backend, bank_id = oracle_bank
    emb = _unit_vec(13)
    src_id, twin_id = uuid.uuid4(), uuid.uuid4()
    t0 = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)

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

    lock_held, release_lock = asyncio.Event(), asyncio.Event()

    async def _hold_lock() -> None:
        async with backend.acquire() as lock_conn:
            await lock_conn.fetchrow(
                f"SELECT id FROM {fq_store_table('memory_units')} WHERE id = $1 AND bank_id = $2 FOR UPDATE",
                twin_id,
                bank_id,
            )
            lock_held.set()
            await release_lock.wait()

    holder = asyncio.create_task(_hold_lock())
    try:
        await asyncio.wait_for(lock_held.wait(), timeout=5.0)
        store = PostgresMemories({})
        batch_engine = cast(
            MemoryEngine,
            types.SimpleNamespace(
                _backend=backend,
                embeddings=object(),
                _consolidation_llm_config=types.SimpleNamespace(with_config=lambda *a, **k: object()),
                _validator_with_hook=lambda _name: None,
                decision_engine_for=lambda _op: None,
            ),
        )
        create = consolidator._CreateAction(text="Distinct A obs", source_fact_ids=[str(src_id)])
        with (
            patch("hindsight_api.engine.memories.get_memories", return_value=store),
            patch.object(
                consolidator,
                "_find_related_observations",
                new=AsyncMock(return_value=types.SimpleNamespace(results=[], source_facts={})),
            ),
            patch.object(
                consolidator.embedding_utils, "generate_embeddings_batch", new=AsyncMock(return_value=[[0.0] * 384])
            ),
            patch.object(
                consolidator,
                "_consolidate_batch_with_llm",
                new=AsyncMock(return_value=consolidator._BatchLLMResult(creates=[create])),
            ),
            patch.object(consolidator, "_effective_scope_limit", return_value=-1),
            patch.object(consolidator, "_config_for_scope", side_effect=lambda c, _t: c),
            patch.object(consolidator, "_dedup_active", return_value=True),
            patch.object(consolidator, "_embed_observation_texts", new=AsyncMock(return_value={"Distinct A obs": emb})),
            patch.object(
                consolidator,
                "_dedup_adjudicate",
                new=AsyncMock(
                    return_value=consolidator._DedupOutcome(
                        best_id=str(twin_id), merged_text="", should_merge=False, best_text="Twin"
                    )
                ),
            ),
            patch.object(consolidator, "_sources_changed_since_read", new=AsyncMock(return_value=[])),
        ):
            results, _deleted, failed = await asyncio.wait_for(
                consolidator._process_memory_batch(
                    pool=backend,
                    memory_engine=batch_engine,
                    llm_config=object(),
                    bank_id=bank_id,
                    memories=[{"id": str(src_id), "text": "Fact", "tags": ["A"], "updated_at": t0}],
                    request_context=RequestContext(),
                    config=types.SimpleNamespace(consolidation_dedup_threshold=0.90),
                ),
                timeout=5.0,
            )
        assert failed is False and results == [{"action": "created"}]
    finally:
        release_lock.set()
        await holder


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_maintenance_mm_refresh_cooldown_recovery_deduplicated(
    oracle_bank: tuple[Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 6 E2E: Oracle MaintenanceLoop reschedules failed mental models after cooldown, deduplicated."""
    backend, bank_id = oracle_bank
    now = datetime.now(timezone.utc)
    mm_paused, mm_ready = f"mm-paused-{uuid.uuid4().hex[:6]}", f"mm-ready-{uuid.uuid4().hex[:6]}"

    async with backend.acquire() as conn:
        for mm_id, failed_at in ((mm_paused, now - timedelta(hours=1)), (mm_ready, now - timedelta(hours=7))):
            await conn.execute(
                f"""
                INSERT INTO {fq_table("mental_models")}
                    (id, bank_id, subtype, name, description, source_query, content, trigger,
                     last_refreshed_at, last_refresh_failed_at)
                VALUES ($1, $2, 'pinned', $3, 'desc', 'status?', 'old content', $4, $5, $6)
                """,
                mm_id,
                bank_id,
                f"Model {mm_id}",
                {"refresh_after_consolidation": True},
                now - timedelta(hours=24),
                failed_at,
            )

    engine = MemoryEngine.__new__(MemoryEngine)
    engine._backend = backend
    engine._get_backend = AsyncMock(return_value=backend)
    engine._tenant_extension = types.SimpleNamespace(list_tenants=AsyncMock(return_value=[]))
    engine._operation_validator = None
    engine._authenticate_tenant = AsyncMock(return_value=None)
    engine._raise_if_mental_model_refresh_unavailable = lambda: None
    engine._write_tag_scope = AsyncMock(return_value=None)
    engine._refuse_unwritable = lambda *a, **k: None
    engine.compute_mental_model_is_stale = AsyncMock(return_value=True)
    engine._task_backend = types.SimpleNamespace(submit_task=AsyncMock(return_value=None))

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
    assert [op["task_payload"]["mental_model_id"] for op in ops] == [mm_ready]
    assert ops[0]["status"] == "pending"
