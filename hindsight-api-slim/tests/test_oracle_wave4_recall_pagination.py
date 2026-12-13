"""Wave-4 Oracle recall: keyset pagination and slim-recall hydration, on a live Oracle 26ai.

Covers sub-second keyset pagination (no loop, no skip), slim hydration dropping rows that were
retagged or deleted between retrieval and hydration, and ``enable_trace=True`` turning slim
recall off so the trace carries full payloads.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, cast

import pytest

from hindsight_api.engine.memories import get_memories
from hindsight_api.engine.memories.base import DocumentCursor
from hindsight_api.engine.memories.ora import slim_recall as ora_slim_recall
from hindsight_api.engine.memories.pg import documents as pg_documents
from hindsight_api.engine.memories.pg import reads as pg_reads
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.schema import fq_store_table
from hindsight_api.models import RequestContext
from tests.oracle_wave4_support import (  # noqa: F401  (fixture import)
    StubEmbeddings,
    insert_unit,
    oracle_bank,
    oracle_engine,
    unit_vec,
)

_TS = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)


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


_SCOPE_A_TEXT = {
    "keep": "Scope A survivor payload",
    "retag": "Secret moving from A to B",
    "delete": "Deleted mid-recall payload",
}


async def _insert_scope_a_unit(conn: Any, bank_id: str, uid: uuid.UUID, key: str) -> None:
    """A ``scope-a`` world fact whose text is ``_SCOPE_A_TEXT[key]`` and metadata ``{"k": key}``."""
    await insert_unit(
        conn,
        bank_id,
        uid=uid,
        text=_SCOPE_A_TEXT[key],
        fact_type="world",
        emb=unit_vec(7),
        tags=["scope-a"],
        event_date=_TS,
        metadata={"k": key},
    )


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_e2e_oracle_keyset_pagination_microsecond_timestamps_no_loop(
    oracle_bank: tuple[MemoryEngine, Any, str],
) -> None:
    """Fix 1 E2E: scan_memories and list_documents paginate sub-second timestamps without looping or skipping."""
    _engine, backend, bank_id = oracle_bank
    base = datetime(2026, 12, 10, 14, 30, 45, tzinfo=timezone.utc)
    emb = unit_vec(1)
    async with backend.acquire() as conn:
        for idx in range(1, 5):
            ts = base.replace(microsecond=idx * 111111)
            await insert_unit(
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
    async with backend.acquire() as conn:
        await _insert_scope_a_unit(conn, bank_id, u_keep, "keep")
        await _insert_scope_a_unit(conn, bank_id, u_retag, "retag")
        await _insert_scope_a_unit(conn, bank_id, u_delete, "delete")

    store = get_memories()
    token = ora_slim_recall.enter_oracle_slim_recall(backend)
    try:
        grouped = await store.recall_unified(
            conn=backend,
            bank_id=bank_id,
            fact_types=["world"],
            query_embedding=unit_vec(7),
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
    cast(StubEmbeddings, engine.embeddings).default_index = 7
    u_keep = uuid.uuid4()
    async with backend.acquire() as conn:
        await _insert_scope_a_unit(conn, bank_id, u_keep, "keep")

    async def _recall(enable_trace: bool) -> Any:
        return await engine.recall_async(
            bank_id=bank_id,
            query="payload",
            fact_type=["world"],
            tags=["scope-a"],
            tags_match="all_strict",
            enable_trace=enable_trace,
            request_context=RequestContext(),
        )

    traced = await _recall(enable_trace=True)
    assert traced.trace is not None
    semantic_blocks = [b for b in traced.trace["retrieval_results"] if b["method_name"] == "semantic"]
    assert len(semantic_blocks) == 1 and len(semantic_blocks[0]["results"]) == 1
    semantic_hit = semantic_blocks[0]["results"][0]
    assert semantic_hit["node_id"] == str(u_keep)
    assert semantic_hit["text"] == "Scope A survivor payload"
    assert semantic_hit["context"] == "ctx"
    assert traced.trace["rrf_merged"][0]["text"] == "Scope A survivor payload"

    untraced = await _recall(enable_trace=False)
    assert untraced.trace is None
    assert [r.id for r in untraced.results] == [str(u_keep)]
    assert untraced.results[0].text == "Scope A survivor payload"
