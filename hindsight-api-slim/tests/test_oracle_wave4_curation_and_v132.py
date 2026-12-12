"""Unit tests for v1.3.2 Oracle compatibility and Wave-4 Oracle curation & retrieval upgrades.

Covers:
- v1.3.2 keyset pagination ``DocumentCursor`` Oracle 26ai SQL translation (no tuple comparison).
- Wave-4A: Oracle slim retrieval (semantic, BM25, PGQ), single post-trim ``hydrate_results``,
  and disabling 2-hop PGQ graph arm during Oracle consolidation observation recall.
- Wave-4B: Semantic observation dedup active on Oracle (create-fold + update-fold via ``ora/consolidation.py``).
- Wave-4C: Temperature-scaled sigmoid calibration (``T=3.5``) for Oracle ``HS_RERANK_1`` cross-encoder.
- Wave-4D: Auto-recovery backoff cooldown on ``mental_models.last_refresh_failed_at`` (default 6h).
"""

from __future__ import annotations

import math
import types
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hindsight_api._oracle_config import (
    DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE,
    OracleRerankerConfig,
)
from hindsight_api.config import (
    DEFAULT_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS,
    ENV_MENTAL_MODEL_FAILED_REFRESH_COOLDOWN_SECONDS,
    HindsightConfig,
)
from hindsight_api.engine.consolidation import consolidator
from hindsight_api.engine.db.ops import UpdatedWindow
from hindsight_api.engine.db.oracle import _rewrite_pg_to_oracle
from hindsight_api.engine.memories.base import DocumentCursor
from hindsight_api.engine.memories.ora import pgq as ora_pgq
from hindsight_api.engine.memories.ora import slim_recall as ora_slim_recall
from hindsight_api.engine.memories.pg import documents as pg_documents
from hindsight_api.engine.memories.postgres import PostgresMemories
from hindsight_api.engine.memory_engine import MemoryEngine, _mm_refresh_paused_clause
from hindsight_api.engine.oracle_indb import OracleInDbCrossEncoder
from hindsight_api.engine.search.reranking import CrossEncoderReranker
from hindsight_api.engine.search.types import MergedCandidate, RetrievalResult
from hindsight_api.engine.sql.oracle import OracleDialect

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pool(conn: Any, *, backend_type: str = "oracle") -> Any:
    class _FakePool:
        def __init__(self) -> None:
            self.backend_type = backend_type
            self.ops = types.SimpleNamespace(has_text_sdata_index=AsyncMock(return_value=False))

        async def acquire(self) -> Any:
            return conn

        async def release(self, _conn: Any) -> None:
            return None

    return _FakePool()


def _make_candidates(n: int) -> list[MergedCandidate]:
    return [
        MergedCandidate(
            retrieval=RetrievalResult(id=str(uuid.uuid4()), text=f"Fact {i}", fact_type="world"),
            rrf_score=1.0 / (i + 1),
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# 1. v1.3.2 — DocumentCursor Oracle 26ai compatibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("time_field", "after"),
    [
        (None, ["2026-12-10T10:00:00+00:00", "2026-12-09T09:00:00+00:00", "doc-42"]),
        ("created_at", ["2026-12-09T09:00:00+00:00", "doc-42"]),
    ],
)
async def test_v132_document_cursor_keyset_pagination_is_oracle_safe(
    time_field: str | None, after: list[str]
) -> None:
    """list_documents expands keyset seek predicates (never row-tuple comparisons) and translates to Oracle."""
    captured_queries: list[str] = []

    class _RecordingConn:
        async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
            captured_queries.append(query)
            return []

        async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
            captured_queries.append(query)
            return {"total": 10}

    cursor = DocumentCursor(served=20, total=100, total_is_estimate=False, after=after)
    result = await pg_documents.list_documents(
        backend=_make_pool(_RecordingConn()),
        fq_table=lambda name: name,
        bank_id="bank-1",
        search_query=None,
        tags=None,
        tags_match="any",
        tag_groups=None,
        time_field=time_field,
        start_date=None,
        end_date=None,
        limit=20,
        offset=0,
        cursor=cursor,
    )

    assert result["items"] == []
    assert len(captured_queries) == 1
    pg_sql = captured_queries[0]
    assert "(updated_at, created_at, id) <" not in pg_sql
    assert "(created_at, id) <" not in pg_sql
    assert "OR (" in pg_sql

    rewritten = _rewrite_pg_to_oracle(pg_sql).query
    assert "OFFSET :" in rewritten
    assert "FETCH FIRST :" in rewritten
    assert "$" not in rewritten


# ---------------------------------------------------------------------------
# 2. Wave-4A — Oracle Slim Retrieval + Single Post-Trim Hydration + No PGQ in Consolidation
# ---------------------------------------------------------------------------


def test_wave4a_oracle_slim_semantic_arms_skip_clobs_and_self_join() -> None:
    """Slim semantic SQL omits CLOB columns and skips the PK self-join on memory_units."""
    dialect = OracleDialect()
    sql = dialect.build_semantic_arms(
        table="memory_units",
        cols=ora_slim_recall.SLIM_RECALL_COLS,
        fact_types=["world", "experience", "observation"],
        embedding_param="$1",
        bank_id_param="$2",
        fetch_limit=60,
        min_similarity=0.3,
    )[0]

    assert "JOIN memory_units" not in sql
    for clob_col in ("context", "metadata", "tags"):
        assert clob_col not in sql
    assert "id, fact_type" in sql


def test_wave4a_oracle_pgq_slim_omits_clobs_and_unnecessary_table_join() -> None:
    """Slim PGQ CTEs skip memory_units joins when unfiltered and fetch only tags when tag-filtered."""
    window = UpdatedWindow(after=None, before=None, first_param_index=4)
    pool = _make_pool(types.SimpleNamespace(backend_type="oracle"))

    token = ora_slim_recall.enter_oracle_slim_recall(pool)
    try:
        entity_slim = ora_pgq.build_pgq_entity_expansion_cte("g", "memory_units", 50, window)
        sc_slim = ora_pgq.build_pgq_semantic_causal_cte("g", "memory_units", window, max_causal_hops=2)
        assert "JOIN memory_units mu" not in entity_slim
        assert "JOIN memory_units mu" not in sc_slim
        for col in ("mu.text", "mu.context", "mu.metadata"):
            assert col not in entity_slim
            assert col not in sc_slim

        ctx = ora_slim_recall.get_oracle_slim_recall_context()
        assert ctx is not None
        ctx.include_tags = True
        entity_tags = ora_pgq.build_pgq_entity_expansion_cte("g", "memory_units", 50, window)
        assert "mu.id, mu.fact_type, mu.tags" in entity_tags
        assert "mu.text" not in entity_tags
        assert "mu.metadata" not in entity_tags
    finally:
        ora_slim_recall.exit_oracle_slim_recall(token)


@pytest.mark.asyncio
async def test_wave4a_hydrate_results_ora_hydrates_survivors_once_in_place() -> None:
    """Slim RetrievalResults hydrate in a single Oracle round-trip and skip repeat hydration."""
    u1, u2 = str(uuid.uuid4()), str(uuid.uuid4())
    r1 = RetrievalResult.from_db_row({"id": u1, "fact_type": "world", "similarity": 0.91})
    r2 = RetrievalResult.from_db_row({"id": u2, "fact_type": "observation", "similarity": 0.87})
    assert r1.hydrated is False
    assert r2.hydrated is False
    assert r1.text == ""

    src_id = str(uuid.uuid4())
    fetch_mock = AsyncMock(
        return_value=[
            {
                "id": u1,
                "text": "Oracle 26ai runs ONNX in-database.",
                "context": "infra",
                "event_date": None,
                "occurred_start": None,
                "occurred_end": None,
                "mentioned_at": None,
                "fact_type": "world",
                "document_id": "doc-1",
                "chunk_id": "chunk-1",
                "tags": '["prod"]',
                "metadata": '{"source": "audit"}',
                "proof_count": 1,
                "source_memory_ids": None,
            },
            {
                "id": u2,
                "text": "User prefers Oracle 26ai slim retrieval.",
                "context": None,
                "event_date": None,
                "occurred_start": None,
                "occurred_end": None,
                "mentioned_at": None,
                "fact_type": "observation",
                "document_id": None,
                "chunk_id": None,
                "tags": ["prod"],
                "metadata": None,
                "proof_count": 2,
                "source_memory_ids": f'["{src_id}"]',
            },
        ]
    )
    pool = _make_pool(types.SimpleNamespace(fetch=fetch_mock, backend_type="oracle"))
    store = PostgresMemories({})

    token = ora_slim_recall.enter_oracle_slim_recall(pool)
    try:
        await store.hydrate_results(bank_id="bank-1", results=[r1, r2])
        # Second call must be a zero-query no-op because both rows are now hydrated.
        await store.hydrate_results(bank_id="bank-1", results=[r1, r2])
    finally:
        ora_slim_recall.exit_oracle_slim_recall(token)

    fetch_mock.assert_awaited_once()
    assert r1.hydrated is True
    assert r1.text == "Oracle 26ai runs ONNX in-database."
    assert r1.tags == ["prod"]
    assert r1.metadata == {"source": "audit"}
    assert r1.source_memory_ids is None

    assert r2.hydrated is True
    assert r2.text == "User prefers Oracle 26ai slim retrieval."
    assert r2.proof_count == 2
    assert r2.source_memory_ids == [src_id]


@pytest.mark.asyncio
async def test_wave4a_consolidation_find_related_observations_disables_graph_on_oracle() -> None:
    """_find_related_observations passes _enable_graph_retrieval=False on Oracle only."""
    fake_engine = types.SimpleNamespace(recall_async=AsyncMock(return_value=types.SimpleNamespace(results=[])))
    fake_cfg = types.SimpleNamespace(
        consolidation_recall_budget="low",
        consolidation_max_tokens=1024,
        consolidation_source_facts_max_tokens=1024,
        consolidation_source_facts_max_tokens_per_observation=-1,
    )

    with patch.object(consolidator, "get_config", return_value=types.SimpleNamespace(database_backend="oracle")):
        await consolidator._find_related_observations(
            memory_engine=cast(MemoryEngine, fake_engine),
            bank_id="bank-1",
            query="user likes coffee",
            request_context=MagicMock(),
            config=fake_cfg,
        )
    assert fake_engine.recall_async.await_args.kwargs["_enable_graph_retrieval"] is False

    fake_engine.recall_async.reset_mock()
    with patch.object(consolidator, "get_config", return_value=types.SimpleNamespace(database_backend="postgresql")):
        await consolidator._find_related_observations(
            memory_engine=cast(MemoryEngine, fake_engine),
            bank_id="bank-1",
            query="user likes coffee",
            request_context=MagicMock(),
            config=fake_cfg,
        )
    assert fake_engine.recall_async.await_args.kwargs["_enable_graph_retrieval"] is None


# ---------------------------------------------------------------------------
# 3. Wave-4B — Oracle Semantic Observation Dedup (create-fold + update-fold)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wave4b_apply_dedup_create_fold_uses_oracle_helper() -> None:
    """_apply_dedup_create_fold runs Oracle-safe fold_sources_into_observation without PG array SQL."""
    twin_id = str(uuid.uuid4())
    existing_src = uuid.uuid4()
    new_src = uuid.uuid4()

    executed_sql: list[str] = []

    class _FakeOracleConn:
        backend_type = "oracle"

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            executed_sql.append(sql)
            return [{"id": new_src}]

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
            executed_sql.append(sql)
            return {"text": "Existing observation", "source_memory_ids": f'["{existing_src}"]'}

        async def execute(self, sql: str, *args: Any) -> str:
            executed_sql.append(sql)
            return "OK"

        async def execute_rows_affected(self, sql: str, *args: Any) -> int:
            executed_sql.append(sql)
            return 1

        async def executemany(self, sql: str, params: list[Any]) -> None:
            executed_sql.append(sql)

    store = PostgresMemories({})
    outcome = consolidator._DedupOutcome(
        best_id=twin_id,
        best_text="Existing observation",
        merged_text="Merged observation",
        should_merge=True,
    )
    bounds = consolidator._TemporalBounds(event_date=datetime(2026, 12, 10, tzinfo=timezone.utc))

    with (
        patch("hindsight_api.engine.memories.get_memories", return_value=store),
        patch.object(consolidator, "_filter_live_source_memories", AsyncMock(return_value=[new_src])),
    ):
        folded_id = await consolidator._apply_dedup_create_fold(
            _FakeOracleConn(),
            cast(MemoryEngine, types.SimpleNamespace(embeddings=MagicMock())),
            "bank-1",
            outcome,
            [new_src],
            bounds,
        )

    assert folded_id == twin_id
    combined_sql = "\n".join(executed_sql).lower()
    assert "unnest(" not in combined_sql
    assert "array_agg(" not in combined_sql
    assert "coalesce(least(" in combined_sql
    assert "observation_sources" in combined_sql


class _FakeUpdateFoldOracleConn:
    backend_type = "oracle"

    def __init__(self, obs_id: str, twin_id: str) -> None:
        self.obs_id = obs_id
        self.twin_id = twin_id
        self.src_a = uuid.uuid4()
        self.src_b = uuid.uuid4()
        self.now = datetime(2026, 12, 10, tzinfo=timezone.utc)
        self.executed_sql: list[str] = []
        self.deleted_ids: list[str] = []

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
        self.executed_sql.append(sql)
        return {"text": "Updated obs", "source_memory_ids": f'["{self.src_a}"]'}

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.executed_sql.append(sql)
        if "WHERE id = ANY" in sql:
            return [{"id": self.src_a}]
        return [
            {
                "id": self.obs_id,
                "text": "Updated obs",
                "source_memory_ids": f'["{self.src_a}"]',
                "event_date": self.now,
                "occurred_start": self.now,
                "occurred_end": self.now,
                "mentioned_at": self.now,
            },
            {
                "id": self.twin_id,
                "text": "Twin obs",
                "source_memory_ids": f'["{self.src_b}"]',
                "event_date": self.now,
                "occurred_start": self.now,
                "occurred_end": self.now,
                "mentioned_at": self.now,
            },
        ]

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed_sql.append(sql)
        if "DELETE FROM" in sql and "memory_units" in sql:
            self.deleted_ids.append(str(args[0]))
        return "OK"

    async def execute_rows_affected(self, sql: str, *args: Any) -> int:
        self.executed_sql.append(sql)
        return 1

    async def executemany(self, sql: str, params: list[Any]) -> None:
        self.executed_sql.append(sql)


@pytest.mark.asyncio
async def test_wave4b_apply_dedup_update_fold_uses_oracle_helper_and_deletes_duplicate() -> None:
    """_apply_dedup_update_fold runs Oracle-safe fold_observation_into_twin and deletes the folded row."""
    obs_id, twin_id = str(uuid.uuid4()), str(uuid.uuid4())
    conn = _FakeUpdateFoldOracleConn(obs_id, twin_id)

    store = PostgresMemories({})
    outcome = consolidator._DedupOutcome(
        best_id=twin_id,
        best_text="Twin obs",
        merged_text="Merged twin obs",
        should_merge=True,
    )
    cfg = types.SimpleNamespace(consolidation_dedup_threshold=0.92)

    with patch("hindsight_api.engine.memories.get_memories", return_value=store):
        folded = await consolidator._apply_dedup_update_fold(
            conn,
            cast(MemoryEngine, types.SimpleNamespace(embeddings=MagicMock())),
            "bank-1",
            cfg,
            outcome,
            obs_id,
            "Updated obs",
        )

    assert folded is True
    assert conn.deleted_ids == [obs_id]
    combined_sql = "\n".join(conn.executed_sql).lower()
    assert "unnest(" not in combined_sql
    assert "coalesce(least(" in combined_sql
    assert "observation_sources" in combined_sql


# ---------------------------------------------------------------------------
# 4. Wave-4C — HS_RERANK_1 Sigmoid Temperature Calibration
# ---------------------------------------------------------------------------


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
    """T=3.5 calibration prevents +3.5..+7.0 logits from saturating and beating ±10% recency boost."""
    raw_logits = [7.0, 5.0, 3.5, 0.0, -3.5]
    ce = AsyncMock()
    ce.predict = AsyncMock(return_value=raw_logits)
    ce.provider_name = "oracle"
    ce.sigmoid_temperature = 3.5
    ce.prunes_candidates = False

    reranker = CrossEncoderReranker(cross_encoder=ce)
    reranker._initialized = True
    results = (await reranker.rerank("oracle query", _make_candidates(len(raw_logits)))).results

    norms = [r.cross_encoder_score_normalized for r in results]
    expected = [1.0 / (1.0 + math.exp(-x / 3.5)) for x in raw_logits]
    assert norms == pytest.approx(expected, rel=1e-6)
    # Strict monotonicity preserved
    assert all(a > b for a, b in zip(norms, norms[1:], strict=False))
    # Separation between +7.0 and +3.5 is ~0.15 (vs ~0.028 uncalibrated) and survives a 10% recency boost
    assert norms[0] - norms[2] > 0.14
    assert norms[2] * 1.10 < norms[0]


@pytest.mark.asyncio
async def test_wave4c_oracle_in_unit_interval_logits_still_apply_temperature_sigmoid() -> None:
    """Oracle raw logits that happen to fall in [0, 1] are still sigmoid-calibrated, not passed through."""
    raw_logits = [0.8, 0.2]
    ce = AsyncMock()
    ce.predict = AsyncMock(return_value=raw_logits)
    ce.provider_name = "oracle"
    ce.sigmoid_temperature = 3.5
    ce.prunes_candidates = False

    reranker = CrossEncoderReranker(cross_encoder=ce)
    reranker._initialized = True
    results = (await reranker.rerank("weak match", _make_candidates(2))).results

    assert results[0].cross_encoder_score_normalized == pytest.approx(1.0 / (1.0 + math.exp(-0.8 / 3.5)), rel=1e-6)
    assert results[1].cross_encoder_score_normalized == pytest.approx(1.0 / (1.0 + math.exp(-0.2 / 3.5)), rel=1e-6)


# ---------------------------------------------------------------------------
# 5. Wave-4D — Auto-Recovery Backoff on mental_models.last_refresh_failed_at
# ---------------------------------------------------------------------------


def test_wave4d_failed_refresh_cooldown_config_and_sql_clause(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cooldown defaults to 6 hours (21600s) and builds Oracle/PG portable SQL predicates."""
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
    assert ":3" in _rewrite_pg_to_oracle(f"SELECT 1 FROM mental_models WHERE bank_id = $1 AND id = $2 AND {sql}").query

    assert _mm_refresh_paused_clause(3, now=now, cooldown_seconds=0) == ("1 = 0", [])
    perpetual_sql, perpetual_params = _mm_refresh_paused_clause(3, now=now, cooldown_seconds=-1)
    assert "last_refresh_failed_at > $" not in perpetual_sql
    assert perpetual_params == []


@pytest.mark.asyncio
async def test_wave4d_automatic_refresh_paused_recovers_after_cooldown() -> None:
    """_automatic_refresh_paused returns True during cooldown and False once cooldown elapses."""
    now = datetime.now(timezone.utc)
    failed_at_holder = {"ts": now - timedelta(hours=1)}

    class _FakeConn:
        async def fetchval(self, sql: str, bank_id: str, mm_id: str, cutoff: datetime | None = None) -> int | None:
            ts = failed_at_holder["ts"]
            if cutoff is None:
                return 1
            return 1 if ts > cutoff else None

    engine = MemoryEngine.__new__(MemoryEngine)
    engine._get_backend = AsyncMock(return_value=_make_pool(_FakeConn()))

    with patch(
        "hindsight_api.engine.memory_engine.get_config",
        return_value=types.SimpleNamespace(mental_model_failed_refresh_cooldown_seconds=21600),
    ):
        assert await engine._automatic_refresh_paused("bank-1", "mm-1") is True
        # Once the failure is older than the 6h cooldown, automatic refresh unlocks.
        failed_at_holder["ts"] = now - timedelta(hours=6, minutes=1)
        assert await engine._automatic_refresh_paused("bank-1", "mm-1") is False

    # Zero cooldown short-circuits without touching the DB.
    engine._get_backend.reset_mock()
    with patch(
        "hindsight_api.engine.memory_engine.get_config",
        return_value=types.SimpleNamespace(mental_model_failed_refresh_cooldown_seconds=0),
    ):
        assert await engine._automatic_refresh_paused("bank-1", "mm-1") is False
    engine._get_backend.assert_not_awaited()
