"""Regression tests for PR #54 Wave-2 review findings.

Covers:
1. Postgres default graph recall path imports and uses ``asyncio``.
2. Per-schema Oracle Text preference/section-group isolation and VALID/DOMIDX checks.
3. Single-connection Oracle KB pool acquire retry without circular wait.
4. Oracle recall early BM25 cancellation and duplicate ``fact_types`` cleanup.
5. Whitespace-padded ``bank_id`` skips Oracle Text ``SDATA`` pushdown.
6. Observation source-fact hydration preserves dangling IDs and deterministic 1-token tie-breaks.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import OracleLiteralStr, _convert_arg, _rewrite_pg_to_oracle
from hindsight_api.engine.memories.base import SemanticBm25Result
from hindsight_api.engine.memories.ora import recall as ora_recall
from hindsight_api.engine.memories.pg import documents as pg_documents
from hindsight_api.engine.memories.postgres import PostgresMemories
from hindsight_api.engine.recall_hydration import RecallHydrationDeps, hydrate_recall_enrichments
from hindsight_api.engine.search.types import GraphRetrieval, GraphRetrievalTimings, RetrievalResult
from hindsight_api.engine.source_facts import select_source_facts_within_budget
from hindsight_api.engine.sql.oracle import append_sdata_bank_filter
from hindsight_api.knowledge.store import SearchFilters
from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore
from tests.test_oracle_wave2_retrieval_perf import (
    _DummyBackend,
    _load_migration_module,
    _make_mu_row,
    _ParallelKbConn,
)


def _source_fact_row(
    obs_id: uuid.UUID,
    source_id: uuid.UUID,
    *,
    obs_source_ids: list[str] | None,
    text: str | None = "one",
) -> dict[str, Any]:
    hydrated = text is not None
    return {
        "obs_id": obs_id,
        "obs_source_memory_ids": obs_source_ids,
        "source_id": source_id,
        "id": source_id if hydrated else None,
        "text": text,
        "fact_type": "world" if hydrated else None,
        "context": "ctx" if hydrated else None,
        "occurred_start": None,
        "occurred_end": None,
        "mentioned_at": None,
        "document_id": "d1" if hydrated else None,
        "chunk_id": "ch1" if hydrated else None,
        "tags": ["t1"] if hydrated else None,
        "metadata": {} if hydrated else None,
    }


@pytest.mark.asyncio
async def test_postgres_recall_unified_runs_default_graph_path_with_asyncio(monkeypatch: pytest.MonkeyPatch) -> None:
    store = PostgresMemories({})
    sem_row = RetrievalResult.from_db_row(_make_mu_row("u-pg-sem", "world", source="semantic", similarity=0.9))
    graph_row = RetrievalResult.from_db_row(_make_mu_row("u-pg-graph", "world", source="semantic", similarity=0.8))

    async def _fake_non_graph(*_args: Any) -> tuple[dict[str, Any], dict[str, list[Any]]]:
        return {"world": SemanticBm25Result(semantic=[sem_row], bm25=[], graph_seeds=[sem_row])}, {}

    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=GraphRetrieval([graph_row], GraphRetrievalTimings("world")))
    monkeypatch.setattr(store, "_recall_non_graph_arms", _fake_non_graph)
    monkeypatch.setattr("hindsight_api.engine.search.retrieval.get_default_graph_retriever", lambda: retriever)

    out = await store.recall_unified(
        conn=SimpleNamespace(backend_type="postgresql"),
        bank_id="bank-pg",
        fact_types=["world"],
        query_embedding="[0.1]",
        query_text="hello",
        limit=5,
        enable_graph=True,
    )
    assert [r.id for r in out["world"].graph] == ["u-pg-graph"]


@pytest.mark.asyncio
async def test_kb_parallel_search_pool_size_one_with_acquire_retry_no_deadlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sem = asyncio.Semaphore(1)
    acquire_calls = 0
    retried_task: asyncio.Task[Any] | None = None
    kw_entered_df = asyncio.Event()
    bank_retry_blocked = asyncio.Event()
    bank_waited_behind_kw = False

    class _BarrierKbConn(_ParallelKbConn):
        async def fetch(self, sql: str, *args: Any) -> list[Any]:
            if "AS df" in sql:
                # Hold the lone pool connection until bank_task's retry is actually
                # queued on sem.acquire(), so holding the connection across
                # `await bank_task` would deterministically deadlock.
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

    # Keep real asyncio.sleep backoff (bounded to 0.05s, never mocked away).
    monkeypatch.setattr("hindsight_api.engine.db_utils._backoff_delay", lambda *_args: 0.05)
    store = OracleKnowledgeStore(AsyncMock(return_value=_SingleConnRetryPool()))
    result = await asyncio.wait_for(
        store.search("kb-alpha", [1.0, 0.0], top_k=5, query_text="oracle vector", filters=SearchFilters()),
        timeout=2.0,
    )
    assert bank_waited_behind_kw is True
    assert [h.document.document_id for h in result.hits] == ["doc-1", "doc-2"]
    assert "keyword" in result.hits[0].explain.found_by


@pytest.mark.asyncio
async def test_early_bm25_failure_cancels_slow_semantic_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    sem_cancelled = False

    async def _slow_sem(*_args: Any) -> list[dict[str, Any]]:
        nonlocal sem_cancelled
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            sem_cancelled = True
            raise
        return []

    async def _fast_fail_bm25(*_args: Any) -> list[dict[str, Any]]:
        await asyncio.sleep(0.01)
        raise RuntimeError("bm25 boom")

    monkeypatch.setattr(ora_recall, "_fetch_semantic_arm_ora", _slow_sem)
    monkeypatch.setattr(ora_recall, "_fetch_bm25_arm_ora", _fast_fail_bm25)
    req = ora_recall.OracleParallelRecallRequest(
        bank_id="bank-alpha",
        fact_types=["world"],
        query_embedding="[0.1]",
        query_text="oracle",
        limit=10,
        graph_seed_min_similarity=0.5,
    )
    with pytest.raises(RuntimeError, match="bm25 boom"):
        await asyncio.wait_for(
            ora_recall.retrieve_recall_arms_with_graph_ora(MagicMock(), req, AsyncMock(return_value=[])),
            timeout=1.0,
        )
    assert sem_cancelled is True


@pytest.mark.asyncio
async def test_duplicate_fact_types_deduplicated_without_orphan_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_fts: list[str] = []
    active_checkouts = 0

    async def _fast_sem(*_args: Any) -> list[dict[str, Any]]:
        return [_make_mu_row("u-1", "world", source="semantic", similarity=0.9)]

    async def _graph_with_checkout(ft: str, _seeds: list[RetrievalResult] | None) -> list[Any]:
        nonlocal active_checkouts
        seen_fts.append(ft)
        active_checkouts += 1
        try:
            if ft == "experience":
                await asyncio.sleep(0.01)
                raise RuntimeError("graph boom")
            await asyncio.sleep(10)
            return []
        finally:
            active_checkouts -= 1

    monkeypatch.setattr(ora_recall, "_fetch_semantic_arm_ora", _fast_sem)
    monkeypatch.setattr(ora_recall, "_fetch_bm25_arm_ora", AsyncMock(return_value=[]))
    dup_req = ora_recall.OracleParallelRecallRequest(
        bank_id="bank-alpha",
        fact_types=["world", "world", "experience"],
        query_embedding="[0.1]",
        query_text="oracle",
        limit=10,
        graph_seed_min_similarity=0.5,
    )
    with pytest.raises(RuntimeError, match="graph boom"):
        await asyncio.wait_for(
            ora_recall.retrieve_recall_arms_with_graph_ora(MagicMock(), dup_req, _graph_with_checkout),
            timeout=1.0,
        )
    assert seen_fts.count("world") == 1
    assert active_checkouts == 0


def test_sdata_skips_bank_ids_with_leading_or_trailing_whitespace() -> None:
    assert append_sdata_bank_filter("{oracle}", " acme") == "{oracle}"
    assert append_sdata_bank_filter("{oracle}", "acme ") == "{oracle}"
    assert append_sdata_bank_filter("{oracle}", "  acme  ") == "{oracle}"
    assert append_sdata_bank_filter("{oracle}", "my bank") == "({oracle}) AND SDATA(bank_key = 'my bank')"


@pytest.mark.asyncio
async def test_source_facts_preserve_dangling_ids_and_deterministic_one_token_tiebreak() -> None:
    obs1, obs2 = uuid.uuid4(), uuid.uuid4()
    src1, src2, dangling = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    explicit_order = [str(src2), str(dangling), str(src1)]
    conn = MagicMock()
    conn.backend_type = "postgresql"
    # Simulate ROW_NUMBER() = 1 projection: obs_source_memory_ids is populated ONLY on
    # the first row of obs1 and NULL on subsequent rows for obs1.
    conn.fetch = AsyncMock(
        return_value=[
            _source_fact_row(obs1, src1, obs_source_ids=explicit_order, text="one"),
            _source_fact_row(obs1, src2, obs_source_ids=None, text="two"),
            _source_fact_row(obs2, dangling, obs_source_ids=None, text=None),
        ]
    )
    sources_by_obs, facts_by_id = await pg_documents.recall_observation_source_facts(
        conn=conn, fq_table=lambda t: t, bank_id="bank-alpha", observation_ids=[obs1, obs2]
    )
    sql = conn.fetch.await_args.args[0]
    assert "ROW_NUMBER() OVER (PARTITION BY obs.id ORDER BY os.source_id ASC) = 1" in sql
    assert "ORDER BY array_position($1::uuid[], obs.id), os.source_id ASC" in sql
    assert type(conn.fetch.await_args.args[2]) is str
    assert sources_by_obs[str(obs1)] == explicit_order
    assert sources_by_obs[str(obs2)] == [str(dangling)]
    assert str(dangling) not in facts_by_id
    assert set(facts_by_id) == {str(src1), str(src2)}

    sel = select_source_facts_within_budget(
        source_ids_ordered=sources_by_obs[str(obs1)],
        source_fact_ids_by_obs={str(obs1): sources_by_obs[str(obs1)]},
        text_by_id={sid: m.text for sid, m in facts_by_id.items()},
        max_total_tokens=1,
        max_tokens_per_observation=1,
        count_tokens=lambda s: len(s.split()),
    )
    assert sel.ids == [str(src2)]
    assert sel.truncated is True


@pytest.mark.asyncio
async def test_source_facts_wraps_uuid_bank_id_as_oracle_literal_str() -> None:
    obs1, src1 = uuid.uuid4(), uuid.uuid4()
    uuid_bank_id = str(uuid.uuid4())
    conn = MagicMock()
    conn.backend_type = "oracle"
    conn.fetch = AsyncMock(return_value=[_source_fact_row(obs1, src1, obs_source_ids=[str(src1)], text="one")])

    await pg_documents.recall_observation_source_facts(
        conn=conn, fq_table=lambda t: t, bank_id=uuid_bank_id, observation_ids=[obs1]
    )
    sql, _obs_ids, bound_bank = conn.fetch.await_args.args
    assert isinstance(bound_bank, OracleLiteralStr)
    assert bound_bank == uuid_bank_id
    converted = _convert_arg(bound_bank)
    assert type(converted) is str and converted == uuid_bank_id
    rewritten = _rewrite_pg_to_oracle(sql)
    assert "ROW_NUMBER() OVER (PARTITION BY obs.id ORDER BY os.source_id ASC) = 1" in rewritten.query
    assert "mu.bank_id = :2" in rewritten.query


@pytest.mark.asyncio
async def test_schema_case_sensitivity_in_migration_hash_and_ops_sdata_probe() -> None:
    mod = _load_migration_module()
    upper_tag = mod._schema_pref_tag("TENANT")
    lower_tag = mod._schema_pref_tag("tenant")
    assert upper_tag != lower_tag
    assert len(upper_tag) == 12 and len(lower_tag) == 12

    up_sql = mod._oracle_upgrade_text_sdata_index_plsql(mod._MU_TEXT_SPEC)
    down_sql = mod._oracle_downgrade_text_sdata_index_plsql(mod._MU_TEXT_SPEC)
    assert "STANDARD_HASH(v_owner, 'SHA256')" in up_sql
    assert "STANDARD_HASH(v_owner, 'SHA256')" in down_sql
    assert "STANDARD_HASH(UPPER(v_owner)" not in up_sql
    assert "STANDARD_HASH(UPPER(v_owner)" not in down_sql

    ops = OracleOps()
    conn = MagicMock()
    conn.fetchval = AsyncMock(return_value=1)
    assert await ops.has_text_sdata_index(conn, "IDX_MU_CONTENT_TEXT", "HS_MU_BANK_SG") is True
    probe_sql = conn.fetchval.await_args.args[0]
    assert "owner = COALESCE(SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA'), USER)" in probe_sql
    assert "UPPER(COALESCE(SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA'), USER))" not in probe_sql


@pytest.mark.asyncio
async def test_hydration_keeps_empty_dict_when_all_source_facts_are_dangling(monkeypatch: pytest.MonkeyPatch) -> None:
    obs_id, dangling_id = str(uuid.uuid4()), str(uuid.uuid4())
    fake_store = SimpleNamespace(
        recall_observation_source_facts=AsyncMock(return_value=({obs_id: [dangling_id]}, {})),
    )
    monkeypatch.setattr("hindsight_api.engine.recall_hydration.get_memories", lambda: fake_store)

    @asynccontextmanager
    async def _read_conn() -> Any:
        yield MagicMock()

    sr_obs = SimpleNamespace(
        id=obs_id,
        retrieval=SimpleNamespace(chunk_id=None, fact_type="observation", source_memory_ids=None, entity_ids=None),
    )
    req = SimpleNamespace(
        bank_id="bank-alpha",
        include_chunks=False,
        include_source_facts=True,
        include_entities=False,
        max_chunk_tokens=1000,
        max_source_facts_tokens=100,
        max_source_facts_tokens_per_observation=100,
        tags=None,
        tags_match="any",
        tag_groups=None,
    )
    deps = RecallHydrationDeps(
        backend=_DummyBackend(),
        ops=SimpleNamespace(uses_observation_sources_table=True),
        store_read_conn=_read_conn,
        count_tokens=lambda s: len(s.split()),
        truncate_to_tokens=lambda s, _n: SimpleNamespace(text=s),
        entity_map_from_results=lambda _ids, _names: {},
    )
    out = await hydrate_recall_enrichments(deps, req, [sr_obs], [sr_obs])
    assert out.source_facts_dict == {}
    assert out.source_fact_ids_by_obs == {obs_id: [dangling_id]}
