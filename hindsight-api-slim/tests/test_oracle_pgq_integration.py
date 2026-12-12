"""Live Oracle 26ai integration test verifying SQL/PGQ parity with relational expansion."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pytest

from hindsight_api.engine.db.ops import UpdatedWindow
from hindsight_api.engine.memories.ora.link_expansion import OracleLinkExpansionRetriever
from hindsight_api.engine.memories.ora.pgq import (
    EntityNeighborhoodQuery,
    ObservationExpansionSpec,
    SemanticCausalOptions,
    build_pgq_entity_expansion_cte,
    build_pgq_semantic_causal_cte,
    expand_observations_pgq,
    query_entity_neighborhood_pgq,
)

PGQ_TEST_WINDOW = UpdatedWindow(
    after=datetime(2000, 1, 1, tzinfo=timezone.utc),
    before=datetime(2100, 1, 1, tzinfo=timezone.utc),
    first_param_index=3,
)


@dataclass(frozen=True, slots=True)
class _PgqFixtures:
    bank_id: str
    mu: str
    ue: str
    ml: str
    u: dict[str, str]
    by_id: dict[str, str]
    entities: tuple[str, str, str]


class _RecordingConnection:
    """Delegates to a real connection and records the SQL each fetch() sends."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self.queries: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    async def fetch(self, query: str, *args: Any, **kwargs: Any) -> Any:
        self.queries.append(query)
        return await self._conn.fetch(query, *args, **kwargs)


def _named_scores(rows: list[Any], by_id: dict[str, str]) -> dict[str, float]:
    return {by_id[str(r["id"])]: round(float(r["score"]), 6) for r in rows}


async def _insert_graph_edges(conn: Any, fq_table: Any, fix: _PgqFixtures) -> None:
    e1, e2, e3 = fix.entities
    for eid, name in ((e1, "e1"), (e2, "e2"), (e3, "e3")):
        await conn.execute(
            f"INSERT INTO {fq_table('entities')} (id, bank_id, canonical_name) VALUES ($1, $2, $3)",
            eid,
            fix.bank_id,
            f"pgq {name}",
        )
    for unit, eid in (
        ("w_seed", e1),
        ("w_a", e1),
        ("w_b", e1),
        ("x_other", e1),
        ("w_seed", e2),
        ("w_c", e2),
        ("w_far", e3),
    ):
        await conn.execute(f"INSERT INTO {fix.ue} (unit_id, entity_id) VALUES ($1, $2)", fix.u[unit], eid)
    for a, b in ((e1, e2), (e2, e3)):
        await conn.execute(
            f"INSERT INTO {fq_table('entity_cooccurrences')} (entity_id_1, entity_id_2) VALUES ($1, $2)", a, b
        )
    for src, dst, link_type, weight in (
        ("w_seed", "w_a", "semantic", 0.9),
        ("w_b", "w_seed", "semantic", 0.8),
        ("w_seed", "w_c", "causes", 0.7),
        ("w_c", "w_far", "enables", 0.5),
        ("o_seed", "o_one", "semantic", 0.6),
        ("o_seed", "o_two", "causes", 0.4),
    ):
        await conn.execute(
            f"INSERT INTO {fix.ml} (from_unit_id, to_unit_id, link_type, weight, bank_id) VALUES ($1, $2, $3, $4, $5)",
            fix.u[src],
            fix.u[dst],
            link_type,
            weight,
            fix.bank_id,
        )
    for obs, src in (("o_seed", "w_seed"), ("o_two", "w_a"), ("o_two", "w_b"), ("o_one", "w_c"), ("o_none", "w_far")):
        await conn.execute(
            f"INSERT INTO {fq_table('observation_sources')} (observation_id, source_id) VALUES ($1, $2)",
            fix.u[obs],
            fix.u[src],
        )


async def _seed_pgq_test_graph(oracle_memory: Any, bank_id: str, monkeypatch: Any) -> _PgqFixtures:
    from hindsight_api.engine.retain.types import embedding_to_pgvector
    from hindsight_api.engine.schema import fq_store_table as fq_table

    backend = await oracle_memory._get_backend()
    ops = backend.ops
    dim = oracle_memory.embeddings.dimension
    names = ["w_seed", "w_a", "w_b", "x_other", "w_c", "w_far", "o_seed", "o_two", "o_one", "o_none"]
    fact_types = ["world", "world", "world", "experience", "world", "world"] + ["observation"] * 4
    pinned = [uuid.UUID(f"{0xF0 - 0x10 * i:02x}" + uuid.uuid4().hex[2:]) for i in range(len(names))]
    entities = (str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4()))
    n = len(names)
    mu, ue, ml = fq_table("memory_units"), fq_table("unit_entities"), fq_table("memory_links")

    async with backend.transaction() as conn:
        with monkeypatch.context() as m:
            m.setattr(uuid, "uuid4", iter(pinned).__next__)
            ids = await ops.insert_facts_batch(
                conn,
                bank_id,
                fact_texts=[f"pgq {name}" for name in names],
                embeddings=[embedding_to_pgvector([1.0] + [0.0] * (dim - 1))] * n,
                event_dates=[datetime(2024, 1, 1, tzinfo=timezone.utc)] * n,
                occurred_starts=[None] * n,
                occurred_ends=[None] * n,
                mentioned_ats=[None] * n,
                contexts=[""] * n,
                fact_types=fact_types,
                metadata_jsons=["{}"] * n,
                chunk_ids=[None] * n,
                document_ids=[None] * n,
                tags_list=["[]"] * n,
                observation_scopes_list=[None] * n,
                text_signals_list=[None] * n,
                attachment_ids_list=[None] * n,
            )
        u = dict(zip(names, (str(i) for i in ids)))
        fix = _PgqFixtures(
            bank_id=bank_id, mu=mu, ue=ue, ml=ml, u=u, by_id={v: k for k, v in u.items()}, entities=entities
        )
        await _insert_graph_edges(conn, fq_table, fix)
    return fix


async def _verify_cap_parity(conn: Any, ops: Any, fix: _PgqFixtures) -> None:
    graph = "hindsight_memory_graph"
    window = UpdatedWindow(after=None, before=None, first_param_index=4)
    opts = SemanticCausalOptions(max_causal_hops=2)
    for cap, want_entity, want_obs in (
        (0, {}, {}),
        (1, {"w_a": 1.0, "w_c": 1.0}, {}),
        (2, {"w_a": 1.0, "w_b": 1.0, "w_c": 1.0}, {"o_two": 1.0, "o_one": 1.0}),
        (4, {"w_a": 1.0, "w_b": 1.0, "w_c": 1.0}, {"o_two": 2.0, "o_one": 1.0}),
    ):
        rel_rows = await conn.fetch(
            f"WITH {ops.build_entity_expansion_cte(fix.mu, fix.ue, cap, window)}, "
            f"{ops.build_semantic_causal_cte(fix.ml, fix.mu, window)} "
            "SELECT * FROM entity_expanded UNION ALL SELECT * FROM semantic_expanded UNION ALL SELECT * FROM causal_expanded",
            [fix.u["w_seed"]],
            "world",
            10,
        )
        pgq_rows = await conn.fetch(
            f"WITH {build_pgq_entity_expansion_cte(graph, fix.mu, cap, window)}, "
            f"{build_pgq_semantic_causal_cte(graph, fix.mu, window, opts)} "
            "SELECT * FROM entity_expanded UNION ALL SELECT * FROM semantic_expanded UNION ALL SELECT * FROM causal_expanded",
            [fix.u["w_seed"]],
            "world",
            10,
        )
        for src, expected in (("entity", want_entity), ("semantic", {"w_a": 0.9, "w_b": 0.8})):
            assert _named_scores([r for r in pgq_rows if r["source"] == src], fix.by_id) == expected
            assert _named_scores([r for r in rel_rows if r["source"] == src], fix.by_id) == expected
        assert _named_scores([r for r in pgq_rows if r["source"] == "causal"], fix.by_id) == {
            "w_c": 0.7,
            "w_far": round(0.7 * 0.5 * 0.7, 6),
        }
        rel_obs = await ops.expand_observations(
            conn, fix.mu, fix.ue, fix.ml, [fix.u["o_seed"]], 10, cap, PGQ_TEST_WINDOW
        )
        pgq_obs = await expand_observations_pgq(
            conn,
            graph,
            fix.mu,
            ObservationExpansionSpec([fix.u["o_seed"]], 10, cap, PGQ_TEST_WINDOW, max_causal_hops=2),
        )
        assert _named_scores(pgq_obs.entity, fix.by_id) == _named_scores(rel_obs.entity, fix.by_id) == want_obs


async def _verify_neighborhood_and_retriever(conn: Any, ops: Any, fix: _PgqFixtures) -> None:
    e1, e2, e3 = fix.entities
    neighborhood = await query_entity_neighborhood_pgq(
        conn,
        EntityNeighborhoodQuery(
            mu_table=fix.mu,
            graph_name="hindsight_memory_graph",
            bank_id=fix.bank_id,
            entity_ids=[e1],
            max_hops=2,
            limit=50,
        ),
    )
    hops = {(fix.by_id[str(r["id"])], str(r["neighbor_entity_id"])): int(r["hop_distance"]) for r in neighborhood}
    assert hops == {
        ("w_seed", e1): 0,
        ("w_a", e1): 0,
        ("w_b", e1): 0,
        ("x_other", e1): 0,
        ("w_seed", e2): 1,
        ("w_c", e2): 1,
        ("w_far", e3): 2,
    }
    recorded = _RecordingConnection(conn)
    retriever = OracleLinkExpansionRetriever()
    combined = await retriever._expand_combined(recorded, [fix.u["w_seed"]], "world", 10, ops=ops)
    observed = await retriever._expand_observations(recorded, [fix.u["o_seed"]], 10, ops=ops)
    assert "MATCH (src IS memory_unit) -[m1 IS mentions]->" in recorded.queries[0]
    assert "-[d IS derived_from]->" in recorded.queries[1]
    assert _named_scores(combined.entity, fix.by_id) == {"w_a": 1.0, "w_b": 1.0, "w_c": 1.0}
    assert _named_scores(observed.entity, fix.by_id) == {"o_two": 2.0, "o_one": 1.0}


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_pgq_expansion_matches_relational_on_oracle(oracle_memory: Any, request_context: Any, monkeypatch: Any):
    """On a real ADB every SQL/PGQ arm runs without fallback and matches relational CTEs."""
    bank_id = f"test-pgq-{uuid.uuid4().hex[:8]}"
    try:
        await oracle_memory.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
        backend = await oracle_memory._get_backend()
        ops = backend.ops
        fix = await _seed_pgq_test_graph(oracle_memory, bank_id, monkeypatch)
        async with backend.acquire() as conn:
            if not await ops.has_property_graph(conn):
                pytest.skip("hindsight_memory_graph is absent: the test user lacks CREATE PROPERTY GRAPH")
            await _verify_cap_parity(conn, ops, fix)
            await _verify_neighborhood_and_retriever(conn, ops, fix)
    finally:
        try:
            await oracle_memory.delete_bank(bank_id, request_context=request_context)
        except Exception:
            pass
