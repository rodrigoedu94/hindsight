"""Unit and regression tests for Oracle 26ai Wave-2 deep retrieval optimizations."""

from __future__ import annotations

import asyncio
import importlib.util
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from hindsight_api.engine.db.ops import UpdatedWindow
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.memories.ora import recall as ora_recall
from hindsight_api.engine.memories.ora.pgq import (
    build_pgq_entity_expansion_cte,
    build_pgq_semantic_causal_cte,
    expand_observations_pgq,
    query_entity_neighborhood_pgq,
)
from hindsight_api.engine.memories.pg import documents as pg_documents
from hindsight_api.engine.memories.postgres import PostgresMemories
from hindsight_api.engine.recall_hydration import RecallHydrationDeps, hydrate_recall_enrichments
from hindsight_api.engine.search.types import RetrievalResult
from hindsight_api.engine.sql.oracle import (
    ORACLE_MU_SDATA_MARKER,
    ORACLE_SDATA_BANK_KEY_MAX_BYTES,
    OracleDialect,
    append_sdata_bank_filter,
)
from hindsight_api.knowledge.store import KnowledgeBankNotFound, SearchFilters
from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore

_MIGRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "hindsight_api"
    / "alembic"
    / "versions"
    / "e9f0a1b2c3d4_oracle_graph_covering_and_text_sdata_indexes.py"
)


def _load_migration_module():
    spec = importlib.util.spec_from_file_location("oracle_wave2_migration", _MIGRATION_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_mu_row(unit_id: str, fact_type: str = "world", *, source: str = "semantic", similarity: float = 0.85) -> dict:
    return {
        "id": unit_id,
        "text": f"fact {unit_id}",
        "context": "ctx",
        "event_date": datetime(2026, 6, 1, tzinfo=timezone.utc),
        "occurred_start": None,
        "occurred_end": None,
        "mentioned_at": None,
        "fact_type": fact_type,
        "document_id": "doc-1",
        "chunk_id": "chunk-1",
        "tags": [],
        "metadata": {},
        "proof_count": 1,
        "similarity": similarity if source == "semantic" else None,
        "bm25_score": 42.0 if source == "bm25" else None,
        "source": source,
    }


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


def _sample_kb_hydrated_rows() -> list[dict[str, Any]]:
    return [
        {
            **_sample_kb_doc("doc-1"),
            "idx": 0,
            "modality": "text",
            "text": "oracle vector index",
            "page": 1,
            "start_ms": None,
            "end_ms": None,
            "media_key": None,
            "view_of": None,
            "score": 0.90,
        },
        {
            **_sample_kb_doc("doc-2"),
            "idx": 0,
            "modality": "text",
            "text": "unpaged passage",
            "page": None,
            "start_ms": None,
            "end_ms": None,
            "media_key": None,
            "view_of": None,
            "score": 0.60,
        },
    ]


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
            ("kb_passages p ", _sample_kb_hydrated_rows()),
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
            bank_exists=self.bank_exists,
            slow_vector=self.slow_vector,
            cancelled_flag=self.cancelled_flag,
        )
        self.conns.append(conn)
        return conn

    async def release(self, _conn: _ParallelKbConn) -> None:
        return None


class _ConcurrentFakeSqlStore(PostgresMemories):
    """Fake SQL memory store tracking peak concurrent enrichment calls."""

    def __init__(self, obs_id: str, src_id: str, world_id: str) -> None:
        self.obs_id = obs_id
        self.src_id = src_id
        self.world_id = world_id
        self.in_flight = 0
        self.max_concurrent = 0

    async def _track_slot(self) -> None:
        self.in_flight += 1
        self.max_concurrent = max(self.max_concurrent, self.in_flight)
        await asyncio.sleep(0.02)
        self.in_flight -= 1

    async def recall_observation_chunk_ids(self, **_kwargs: Any) -> Any:
        await self._track_slot()
        return SimpleNamespace(chunk_ids_by_observation={self.obs_id: ["ch-obs"]}, sources_by_observation=None)

    async def recall_chunks(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "ch-w": {"chunk_id": "ch-w", "chunk_text": "chunk world", "chunk_index": 0, "document_id": "d1"},
            "ch-obs": {"chunk_id": "ch-obs", "chunk_text": "chunk obs", "chunk_index": 1, "document_id": "d1"},
        }

    async def recall_observation_source_facts(self, **_kwargs: Any) -> tuple[dict, dict]:
        await self._track_slot()
        fact = SimpleNamespace(
            unit_id=self.src_id,
            text="source fact text",
            fact_type="world",
            context="",
            occurred_start=None,
            occurred_end=None,
            mentioned_at=None,
            document_id="d1",
            chunk_id="ch-obs",
            tags=[],
            metadata={},
        )
        return ({self.obs_id: [self.src_id]}, {self.src_id: fact})

    async def entity_map_for_units(self, **_kwargs: Any) -> dict[str, list[dict[str, str]]]:
        await self._track_slot()
        return {self.world_id: [{"entity_id": "e-1", "canonical_name": "Oracle"}]}


class _DummyBackend:
    async def acquire(self) -> Any:
        return MagicMock()

    async def release(self, _c: Any) -> None:
        return None


@asynccontextmanager
async def _dummy_read_conn(_bank_id: str):
    yield MagicMock()


class TestOracleWave2RetrievalOptimizations:
    """End-to-end unit coverage of Oracle 26ai Wave-2 retrieval, KB, hydration, and migration changes."""

    def test_pgq_and_relational_ctes_push_topk_before_mu_hydration(self) -> None:
        window = UpdatedWindow(after=None, before=None, first_param_index=4)
        pgq_entity = build_pgq_entity_expansion_cte("g", "memory_units", 50, window)
        pgq_sc = build_pgq_semantic_causal_cte("g", "memory_units", window, max_causal_hops=2)

        assert "entity_top AS (" in pgq_entity
        assert "/*+ LEADING(et) USE_NL(mu) */" in pgq_entity
        assert pgq_entity.index("FETCH FIRST $3 ROWS ONLY") < pgq_entity.index("JOIN memory_units mu")

        assert "sem_top AS (" in pgq_sc
        assert "causal_top AS (" in pgq_sc
        assert "/*+ LEADING(st) USE_NL(mu) */" in pgq_sc
        assert "/*+ LEADING(ct) USE_NL(mu) */" in pgq_sc

        ops = OracleOps()
        rel_entity = ops.build_entity_expansion_cte("memory_units", "unit_entities", 50, window)
        rel_sc = ops.build_semantic_causal_cte("memory_links", "memory_units", window)

        assert "entity_top AS (" in rel_entity
        assert "/*+ LEADING(et) USE_NL(mu) */" in rel_entity
        assert "causal_scores AS (" in rel_sc
        assert "causal_ranked" not in rel_sc
        assert "/*+ LEADING(ct) USE_NL(mu) */" in rel_sc

    @pytest.mark.asyncio
    async def test_expand_observations_pgq_and_neighborhood_pushdown(self) -> None:
        conn = MagicMock()
        conn.fetch = AsyncMock(return_value=[])
        window = UpdatedWindow(after=None, before=None, first_param_index=3)

        await expand_observations_pgq(
            conn,
            "hindsight_memory_graph",
            "memory_units",
            ["obs-1"],
            20,
            50,
            window,
            os_table='"S".observation_sources',
            ue_table='"S".unit_entities',
        )
        obs_sql = conn.fetch.await_args.args[0]
        assert 'JOIN "S".unit_entities ue ON ue.entity_id = se.entity_id' in obs_sql
        assert "<-[m2 IS mentions]- (tgt IS memory_unit)" not in obs_sql
        assert "obs_top AS (" in obs_sql
        assert "/*+ LEADING(ot) USE_NL(mu) */" in obs_sql

        await query_entity_neighborhood_pgq(
            conn,
            mu_table="memory_units",
            graph_name="hindsight_memory_graph",
            bank_id="bank-alpha",
            entity_ids=[uuid.uuid4()],
            max_hops=2,
            occurred_after=datetime(2026, 1, 1, tzinfo=timezone.utc),
            limit=25,
        )
        nb_sql = conn.fetch.await_args.args[0]
        assert "/*+ LEADING(n) USE_NL(mu) */" in nb_sql
        assert "u.event_date AS event_date" in nb_sql
        assert "u.occurred_start AS occurred_start" in nb_sql
        assert nb_sql.index("LIMIT $4") < nb_sql.index("JOIN memory_units mu ON mu.id = n.unit_id")

    def test_sdata_bank_filter_and_semantic_late_materialization(self) -> None:
        assert append_sdata_bank_filter("{oracle}", "bank-alpha") == "({oracle}) AND SDATA(bank_key = 'bank-alpha')"
        assert (
            append_sdata_bank_filter("{a} ACCUM {b}", "coding-agent::Acervo-AI")
            == "({a} ACCUM {b}) AND SDATA(bank_key = 'coding-agent::Acervo-AI')"
        )
        assert append_sdata_bank_filter("{x}", "bank'with'quote") == "({x}) AND SDATA(bank_key = 'bank''with''quote')"
        long_bank = "b" * (ORACLE_SDATA_BANK_KEY_MAX_BYTES + 1)
        assert append_sdata_bank_filter("{oracle}", long_bank) == "{oracle}"
        assert append_sdata_bank_filter("{oracle}", "é" * 101) == "{oracle}"
        assert append_sdata_bank_filter("{oracle}", "bad\nbank") == "{oracle}"
        assert append_sdata_bank_filter("{oracle}", " acme") == "{oracle}"
        assert append_sdata_bank_filter("{oracle}", "acme ") == "{oracle}"
        assert append_sdata_bank_filter("{oracle}", "  acme  ") == "{oracle}"
        assert append_sdata_bank_filter("{oracle}", "my bank") == "({oracle}) AND SDATA(bank_key = 'my bank')"
        assert append_sdata_bank_filter("", "bank-alpha") == ""

        arms = OracleDialect().build_semantic_arms(
            table="memory_units",
            cols="id, text, context",
            fact_types=["world", "experience"],
            embedding_param="$1",
            bank_id_param="$2",
            fetch_limit=30,
            min_similarity=0.3,
        )
        assert len(arms) == 1
        assert "/*+ LEADING(r) USE_NL(m) */ m.id, m.text, m.context" in arms[0]
        assert arms[0].index("WHERE rn_ <= 30") < arms[0].index("JOIN memory_units m ON m.id = r.id")

    @pytest.mark.asyncio
    async def test_sdata_capability_cache_and_bm25_retry_on_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ops = OracleOps()
        probe_conn = MagicMock()
        probe_conn.fetchval = AsyncMock(return_value=1)
        assert await ops.has_text_sdata_index(probe_conn, "IDX_MU_CONTENT_TEXT", ORACLE_MU_SDATA_MARKER) is True
        assert await ops.has_text_sdata_index(probe_conn, "IDX_MU_CONTENT_TEXT", ORACLE_MU_SDATA_MARKER) is True
        assert probe_conn.fetchval.await_count == 1
        probe_sql = probe_conn.fetchval.await_args.args[0]
        assert "owner = COALESCE(SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA'), USER)" in probe_sql
        assert "UPPER(COALESCE(SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA'), USER))" not in probe_sql
        assert "status = 'VALID'" in probe_sql
        assert "domidx_status = 'VALID'" in probe_sql
        assert "domidx_opstatus = 'VALID'" in probe_sql

        captured_params: list[tuple[Any, ...]] = []

        class _RetryConn:
            backend_type = "oracle"

            async def fetch(self, _sql: str, *args: Any) -> list[Any]:
                captured_params.append(args)
                if len(captured_params) == 1:
                    raise RuntimeError("ORA-30600: DRG-12258 sdata error")
                return [_make_mu_row("u-1", "world", source="bm25")]

        class _RetryPool:
            backend_type = "oracle"

            def __init__(self, c: Any, o: Any) -> None:
                self._c = c
                self.ops = o

            async def acquire(self) -> Any:
                return self._c

            async def release(self, _c: Any) -> None:
                return None

        monkeypatch.setattr(ora_recall, "fq_table", lambda t: t)
        monkeypatch.setattr(ora_recall, "build_bm25_query_text", AsyncMock(return_value="{oracle}"))
        req = ora_recall.OracleParallelRecallRequest(
            bank_id="bank-alpha",
            fact_types=["world"],
            query_embedding="[0.1]",
            query_text="oracle",
            limit=10,
        )
        rows = await ora_recall._fetch_bm25_arm_ora(_RetryPool(_RetryConn(), ops), req, ["oracle"], 0.0)
        assert len(rows) == 1
        assert "SDATA(bank_key = 'bank-alpha')" in captured_params[0][2]
        assert captured_params[1][2] == "{oracle}"

    @pytest.mark.asyncio
    async def test_early_graph_launch_and_cancellation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        events: list[str] = []
        bm25_release = asyncio.Event()

        async def _fast_sem(_pool: Any, _req: Any, _fetch: int, _min: float) -> list[dict]:
            events.append("sem_done")
            return [_make_mu_row("u-sem", "world", source="semantic", similarity=0.9)]

        async def _slow_bm25(_pool: Any, _req: Any, _tokens: list[str], _min: float) -> list[dict]:
            await bm25_release.wait()
            events.append("bm25_done")
            return [_make_mu_row("u-bm25", "world", source="bm25")]

        async def _run_graph(ft: str, seeds: list[RetrievalResult] | None) -> list[Any]:
            events.append(f"graph_start:{ft}:{len(seeds or [])}")
            bm25_release.set()
            return [RetrievalResult.from_db_row(_make_mu_row("u-graph", ft, source="semantic", similarity=0.8))]

        monkeypatch.setattr(ora_recall, "_fetch_semantic_arm_ora", _fast_sem)
        monkeypatch.setattr(ora_recall, "_fetch_bm25_arm_ora", _slow_bm25)

        req = ora_recall.OracleParallelRecallRequest(
            bank_id="bank-alpha",
            fact_types=["world"],
            query_embedding="[0.1]",
            query_text="oracle graph",
            limit=10,
            graph_seed_min_similarity=0.5,
        )
        res = await ora_recall.retrieve_recall_arms_with_graph_ora(MagicMock(), req, _run_graph)
        assert events == ["sem_done", "graph_start:world:1", "bm25_done"]
        assert [r.id for r in res.semantic_bm25["world"].semantic] == ["u-sem"]
        assert [r.id for r in res.semantic_bm25["world"].bm25] == ["u-bm25"]
        assert [r.id for r in res.graph_by_ft["world"]] == ["u-graph"]

        cancelled = False

        async def _failing_sem(_pool: Any, _req: Any, _fetch: int, _min: float) -> list[dict]:
            await asyncio.sleep(0.01)
            raise RuntimeError("semantic failed")

        async def _cancellable_bm25(_pool: Any, _req: Any, _tokens: list[str], _min: float) -> list[dict]:
            nonlocal cancelled
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled = True
                raise
            return []

        monkeypatch.setattr(ora_recall, "_fetch_semantic_arm_ora", _failing_sem)
        monkeypatch.setattr(ora_recall, "_fetch_bm25_arm_ora", _cancellable_bm25)
        with pytest.raises(RuntimeError, match="semantic failed"):
            await ora_recall.retrieve_recall_arms_with_graph_ora(MagicMock(), req, _run_graph)
        assert cancelled is True

    @pytest.mark.asyncio
    async def test_kb_parallel_search_stage3_elimination_and_cancellation(self) -> None:
        pool = _ParallelKbPool()
        store = OracleKnowledgeStore(AsyncMock(return_value=pool))
        result = await store.search(
            "kb-alpha", [1.0, 0.0], top_k=5, query_text="oracle vector", filters=SearchFilters()
        )
        assert [h.document.document_id for h in result.hits] == ["doc-1", "doc-2"]
        assert result.hits[0].explain.roles["sentence"] == pytest.approx(0.98)
        assert result.hits[0].explain.roles["window"] == pytest.approx(0.85)
        assert "sentence" not in result.hits[1].explain.roles

        joined_sql = "\n".join(q for c in pool.conns for q in c.queries)
        assert "AS found_bank" in joined_sql and "AS total_n" in joined_sql
        assert "FIRST_ROWS(" in joined_sql and "DOMAIN_INDEX_SORT" in joined_sql
        assert "FROM JSON_TABLE($3" in joined_sql
        assert (
            "/*+ ORDERED USE_NL(p d) INDEX(p (bank_id document_id idx)) INDEX(d (bank_id document_id)) */" in joined_sql
        )
        assert "/*+ ORDERED USE_NL(v) INDEX(v (bank_id document_id idx role n)) */" in joined_sql
        assert "GROUP BY v.document_id, v.idx" not in joined_sql

        missing_pool = _ParallelKbPool(bank_exists=False, slow_vector=True)
        missing_store = OracleKnowledgeStore(AsyncMock(return_value=missing_pool))
        with pytest.raises(KnowledgeBankNotFound):
            await missing_store.search("missing-kb", [1.0, 0.0], top_k=5, query_text="oracle", filters=SearchFilters())
        assert missing_pool.cancelled_flag == [True]

    @pytest.mark.asyncio
    async def test_fused_source_facts_single_query(self) -> None:
        obs1, src1 = uuid.uuid4(), uuid.uuid4()
        conn = MagicMock()
        conn.fetch = AsyncMock(
            return_value=[
                {
                    "obs_id": obs1,
                    "obs_source_memory_ids": [str(src1)],
                    "source_id": src1,
                    "id": src1,
                    "text": "one",
                    "fact_type": "world",
                    "context": "c1",
                    "occurred_start": None,
                    "occurred_end": None,
                    "mentioned_at": None,
                    "document_id": "d1",
                    "chunk_id": "ch1",
                    "tags": ["t1"],
                    "metadata": {},
                }
            ]
        )
        sources_by_obs, facts_by_id = await pg_documents.recall_observation_source_facts(
            conn=conn, fq_table=lambda t: t, bank_id="bank-alpha", observation_ids=[obs1]
        )
        conn.fetch.assert_awaited_once()
        sql = conn.fetch.await_args.args[0]
        assert "LEFT JOIN observation_sources os" in sql
        assert "LEFT JOIN memory_units mu" in sql
        assert sources_by_obs == {str(obs1): [str(src1)]}
        assert set(facts_by_id) == {str(src1)}

    @pytest.mark.asyncio
    async def test_parallel_hydration_concurrency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        obs_id, src_id, world_id = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
        fake_store = _ConcurrentFakeSqlStore(obs_id, src_id, world_id)
        monkeypatch.setattr("hindsight_api.engine.recall_hydration.get_memories", lambda: fake_store)

        sr_world = SimpleNamespace(
            id=world_id,
            retrieval=SimpleNamespace(chunk_id="ch-w", fact_type="world", source_memory_ids=None, entity_ids=None),
        )
        sr_obs = SimpleNamespace(
            id=obs_id,
            retrieval=SimpleNamespace(chunk_id=None, fact_type="observation", source_memory_ids=None, entity_ids=None),
        )
        req = SimpleNamespace(
            bank_id="bank-alpha",
            include_chunks=True,
            include_source_facts=True,
            include_entities=True,
            max_chunk_tokens=1000,
            max_source_facts_tokens=1000,
            max_source_facts_tokens_per_observation=500,
            tags=None,
            tags_match="any",
            tag_groups=None,
        )
        deps = RecallHydrationDeps(
            backend=_DummyBackend(),
            ops=SimpleNamespace(uses_observation_sources_table=True),
            store_read_conn=_dummy_read_conn,
            count_tokens=lambda s: len(s.split()),
            truncate_to_tokens=lambda s, _n: SimpleNamespace(text=s),
            entity_map_from_results=lambda _ids, _names: {},
        )
        out = await hydrate_recall_enrichments(deps, req, [sr_world, sr_obs], [sr_world, sr_obs])
        assert fake_store.max_concurrent >= 2
        assert out.parallel_wall_seconds is not None
        assert out.chunks_dict is not None and set(out.chunks_dict) == {"ch-w", "ch-obs"}
        assert out.source_facts_dict is not None and src_id in out.source_facts_dict
        assert out.fact_entity_map[world_id][0]["canonical_name"] == "Oracle"

    def test_migration_is_oracle_only_and_uses_current_schema_safely(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mod = _load_migration_module()
        assert mod.revision == "e9f0a1b2c3d4"
        assert mod.down_revision == "d8e9f0a1b2c3"

        executed: list[str] = []
        monkeypatch.setattr(mod.op, "execute", lambda stmt: executed.append(str(stmt)))

        monkeypatch.setattr(mod, "run_for_dialect", lambda *, pg=None, oracle=None: pg() if pg else None)
        mod.upgrade()
        mod.downgrade()
        assert executed == []

        monkeypatch.setattr(mod, "run_for_dialect", lambda *, pg=None, oracle=None: oracle() if oracle else None)
        mod.upgrade()
        joined = "\n".join(executed)
        assert "SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')" in joined
        assert "ALL_IND_COLUMNS" in joined.upper() and "ALL_INDEXES" in joined.upper()
        assert "USER_INDEXES" not in joined.upper()
        assert "idx_ml_from_type_weight ON memory_links (from_unit_id, link_type, weight DESC, to_unit_id)" in joined
        assert "idx_ue_entity_unit ON unit_entities (entity_id, unit_id DESC)" in joined
        assert "idx_ec_entity2_entity1 ON entity_cooccurrences (entity_id_2, entity_id_1)" in joined
        assert "idx_mu_id_ft_upd ON memory_units (id, fact_type, updated_at)" in joined
        assert "idx_kb_pvec_bank_role ON kb_passage_vectors (bank_id, role, document_id, idx)" in joined
        assert "SUBSTRB(bank_id, 1, 200) bank_key" in joined
        assert "FILTER BY fact_type" in joined
        assert "STANDARD_HASH(v_owner, 'SHA256')" in joined
        assert "STANDARD_HASH(UPPER(v_owner)" not in joined
        assert (
            "status = 'VALID'" in joined
            and "domidx_status = 'VALID'" in joined
            and "domidx_opstatus = 'VALID'" in joined
        )
        assert "DROP INDEX idx_mu_content_text FORCE" in joined
        assert "HS_MU_BANK_SG" in joined.upper() and "HS_KB_BANK_SG" in joined.upper()

        executed.clear()
        mod.downgrade()
        down_joined = "\n".join(executed)
        assert "DROP INDEX idx_ue_entity_unit" in down_joined
        assert "DROP INDEX idx_kb_pvec_bank_role" in down_joined
        assert "v_valid_baseline" in down_joined
        assert "domidx_status = 'VALID'" in down_joined and "domidx_opstatus = 'VALID'" in down_joined
        assert "DROP INDEX idx_mu_content_text FORCE" in down_joined
        assert "CTX_DDL.DROP_PREFERENCE(v_ds)" in down_joined
        assert "CTX_DDL.DROP_SECTION_GROUP(v_sg)" in down_joined
        assert "idx_ml_from_type_weight ON memory_links (from_unit_id, link_type, weight DESC)" in down_joined
