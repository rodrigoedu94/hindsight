"""Wave-4 Oracle observation dedup, on a live Oracle 26ai.

Covers exact tag-scope matching during the dedup probe, re-validation of text and tags under the
``FOR UPDATE`` lock when folding, and a ``keep`` verdict never locking the candidate twin. Only the
LLM is a double; adjudication, folds and the consolidation batch run against the database.
"""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, cast

import pytest

from hindsight_api.config import HindsightConfig
from hindsight_api.engine.consolidation import consolidator
from hindsight_api.engine.memories import get_memories
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.schema import fq_store_table
from hindsight_api.models import RequestContext
from tests.oracle_wave4_support import (  # noqa: F401  (fixture import)
    StubEmbeddings,
    StubLLM,
    insert_unit,
    oracle_bank,
    oracle_engine,
    unit_vec,
)

_T0 = datetime(2026, 12, 10, 10, tzinfo=timezone.utc)
_T1 = datetime(2026, 12, 11, 10, tzinfo=timezone.utc)
_EMB = unit_vec(11)

OracleBank = tuple[MemoryEngine, Any, str]


@dataclass(frozen=True)
class _ScopeIds:
    """Three tag-``A`` facts and the observations the scope test writes over them."""

    src_1: uuid.UUID
    src_2: uuid.UUID
    src_3: uuid.UUID
    obs_ab: uuid.UUID
    obs_a: uuid.UUID
    obs_global: uuid.UUID
    obs_upd: uuid.UUID

    @classmethod
    def new(cls) -> _ScopeIds:
        return cls(*(uuid.uuid4() for _ in dataclasses.fields(cls)))


@dataclass(frozen=True)
class _Obs:
    uid: uuid.UUID
    text: str
    tags: list[str]
    source: uuid.UUID
    event_date: datetime = _T0


@dataclass(frozen=True)
class _Fold:
    observation_id: uuid.UUID
    expected_text: str
    merged_text: str
    source: uuid.UUID


async def _insert_obs(conn: Any, bank_id: str, obs: _Obs) -> None:
    await insert_unit(
        conn,
        bank_id,
        uid=obs.uid,
        text=obs.text,
        fact_type="observation",
        emb=_EMB,
        tags=obs.tags,
        event_date=obs.event_date,
        source_ids=[obs.source],
    )


async def _seed_scope_probe(backend: Any, bank_id: str, ids: _ScopeIds) -> None:
    """Three tag-``A`` facts, an ``[A, B]`` observation and a global one — no ``[A]`` observation yet."""
    async with backend.acquire() as conn:
        for sid, label in ((ids.src_1, "Fact 1"), (ids.src_2, "Fact 2"), (ids.src_3, "Fact 3")):
            await insert_unit(
                conn, bank_id, uid=sid, text=label, fact_type="world", emb=_EMB, tags=["A"], event_date=_T0
            )
        await _insert_obs(conn, bank_id, _Obs(ids.obs_ab, "AB obs", ["A", "B"], ids.src_1))
        await _insert_obs(conn, bank_id, _Obs(ids.obs_global, "Global obs", [], ids.src_1))


async def _adjudicate(bank: OracleBank, llm: StubLLM, text: str, tags: list[str]) -> Any:
    engine, backend, bank_id = bank
    cfg = dataclasses.replace(
        HindsightConfig.from_env(), consolidation_dedup_threshold=0.90, llm_temperature_consolidation=0.0
    )
    return await consolidator._dedup_adjudicate(backend, engine, bank_id, cfg, llm, text, _EMB, tags, None)


async def _fold_sources(conn: Any, engine: MemoryEngine, bank_id: str, fold: _Fold) -> bool:
    return await get_memories().fold_sources_into_observation(
        conn=conn,
        fq_table=fq_store_table,
        bank_id=bank_id,
        observation_id=str(fold.observation_id),
        expected_text=fold.expected_text,
        merged_text=fold.merged_text,
        source_memory_ids=[fold.source],
        bounds=consolidator._TemporalBounds(event_date=_T1),
        embeddings=engine.embeddings,
        expected_tags=["A"],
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


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_dedup_exact_scope_and_under_lock_revalidation(oracle_bank: OracleBank) -> None:
    """Fix 3A E2E: dedup blocks [A]->[A,B] during probe and rejects concurrent retag under FOR UPDATE lock."""
    engine, backend, bank_id = oracle_bank
    ids = _ScopeIds.new()
    await _seed_scope_probe(backend, bank_id, ids)
    merge_llm = StubLLM(lambda _scope, _msgs: '{"action": "merge", "text": "Merged obs", "reason": "same"}')

    blocked = await _adjudicate(oracle_bank, merge_llm, "A obs", ["A"])
    assert blocked.best_id is None and blocked.should_merge is False and merge_llm.calls == []

    async with backend.acquire() as conn:
        await _insert_obs(conn, bank_id, _Obs(ids.obs_a, "A obs", ["A"], ids.src_1))
    matched_a = await _adjudicate(oracle_bank, merge_llm, "A obs v2", ["A"])
    matched_g = await _adjudicate(oracle_bank, merge_llm, "Global v2", [])
    assert matched_a.best_id == str(ids.obs_a) and matched_a.should_merge is True
    assert matched_g.best_id == str(ids.obs_global)

    async with backend.acquire() as conn:
        async with conn.transaction():
            assert await _fold_sources(conn, engine, bank_id, _Fold(ids.obs_a, "A obs", "Merged A", ids.src_2))
        await conn.execute(
            f"UPDATE {fq_store_table('memory_units')} SET tags = $1 WHERE id = $2 AND bank_id = $3",
            ["A", "B"],
            ids.obs_a,
            bank_id,
        )
        await _insert_obs(conn, bank_id, _Obs(ids.obs_upd, "Upd A", ["A"], ids.src_3, event_date=_T1))
        async with conn.transaction():
            assert not await _fold_sources(conn, engine, bank_id, _Fold(ids.obs_a, "Merged A", "Blocked", ids.src_3))
            assert not await get_memories().fold_observation_into_twin(
                conn=conn,
                fq_table=fq_store_table,
                bank_id=bank_id,
                observation_id=str(ids.obs_upd),
                observation_text="Upd A",
                twin_id=str(ids.obs_a),
                twin_text="Merged A",
                merged_text="Blocked",
                embeddings=engine.embeddings,
                expected_tags=["A"],
            )


def _keep_verdict_llm(scope: str, _messages: list[dict[str, Any]]) -> str:
    if scope == "consolidation_dedup":
        return '{"action": "keep", "text": "", "reason": "distinct observation"}'
    return (
        '{"facts": [{"fact_id": "F1", "about": "topic", "kind": "lasting", '
        '"existing": [], "adds": "yes", "new": ["Distinct A obs"]}], "deletes": []}'
    )


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_dedup_keep_decision_skips_for_update_lock(oracle_bank: OracleBank) -> None:
    """Fix 3B E2E: real dedup adjudication with keep verdict skips FOR UPDATE on the candidate twin."""
    engine, backend, bank_id = oracle_bank
    cast(StubEmbeddings, engine.embeddings).default_index = 13
    emb = unit_vec(13)
    src_id, twin_id = uuid.uuid4(), uuid.uuid4()

    async with backend.acquire() as conn:
        await insert_unit(
            conn, bank_id, uid=src_id, text="Fact", fact_type="world", emb=emb, tags=["A"], event_date=_T0
        )
        await insert_unit(
            conn,
            bank_id,
            uid=twin_id,
            text="Twin",
            fact_type="observation",
            emb=emb,
            tags=["A"],
            event_date=_T0,
            source_ids=[src_id],
        )
        src_updated_at = await conn.fetchval(
            f"SELECT updated_at FROM {fq_store_table('memory_units')} WHERE id = $1 AND bank_id = $2", src_id, bank_id
        )

    stub_llm = StubLLM(_keep_verdict_llm)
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
