"""Knowledge bank search on a server whose first bank is filled after the statistics job ran (LIN-865)."""

import uuid
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from hindsight_api.config import clear_config_cache
from hindsight_api.engine.db.oracle import OracleBackend, OracleLiteralStr
from hindsight_api.knowledge.service import KIND
from hindsight_api.knowledge.store import KnowledgePassage, PassageReplacement, RoleVector, SearchFilters
from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore
from tests.oracle_kb_plan import check_candidate_plans

QUERY = [1.0, 0.4, 0.2] + [0.0] * 381
#: The first bank has more passages than one arm of the search returns.
BANK_DOCUMENTS = (150, 40)


def _vector(n: int) -> list[float]:
    return [1.0, (n * 37 % 101) / 101, (n * 53 % 89) / 89] + [0.0] * 381


def _page(bank: str, seed: int, index: int) -> KnowledgePassage:
    return KnowledgePassage(
        index=index,
        modality="text",
        text=f"{bank} red page {index}",
        page=index + 1,
        embedding=_vector(seed),
        extra_vectors=[RoleVector("window", 0, _vector(seed + 7)), RoleVector("sentence", 0, _vector(seed + 19))],
    )


async def _seed(backend: OracleBackend, bank: str, offset: int) -> None:
    """Fill a bank whose document ids every other bank also has, with vectors of its own."""
    documents = range(BANK_DOCUMENTS[offset])
    async with backend.acquire() as conn, conn.transaction():
        await conn.execute("INSERT INTO banks (bank_id, kind) VALUES ($1, $2)", OracleLiteralStr(bank), KIND)
        await conn.executemany(
            "INSERT INTO kb_documents (bank_id, document_id, content_type, media_type, content_hash, tags) "
            "VALUES ($1, $2, 'text/plain', 'text', 'hash', $3)",
            [(OracleLiteralStr(bank), OracleLiteralStr(f"d{n:03}"), ("[]", '["odd"]')[n % 2]) for n in documents],
        )
    await OracleKnowledgeStore(AsyncMock(return_value=backend)).replace_passages(
        bank,
        [PassageReplacement(f"d{n:03}", [_page(bank, 2 * n + i + 11 * offset, i) for i in (0, 1)]) for n in documents],
    )


async def _analyze_empty_tables(backend: OracleBackend) -> None:
    async with backend.acquire() as conn:
        for table in ("KB_DOCUMENTS", "KB_PASSAGES", "KB_PASSAGE_VECTORS"):
            assert not await conn.fetchval(f"SELECT COUNT(*) FROM {table}"), f"{table} is not empty"
            await conn.execute(f"BEGIN DBMS_STATS.GATHER_TABLE_STATS(USER, '{table}', no_invalidate => FALSE); END;")


@pytest_asyncio.fixture
async def banks(oracle_db_url, monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    clear_config_cache()
    backend = OracleBackend()
    await backend.initialize(oracle_db_url, min_size=1, max_size=4)
    names = [f"kb-twin-{uuid.uuid4().hex[:8]}" for _ in BANK_DOCUMENTS]
    try:
        await _analyze_empty_tables(backend)
        for offset, bank in enumerate(names):
            await _seed(backend, bank, offset)
        yield OracleKnowledgeStore(AsyncMock(return_value=backend)), names
    finally:
        try:
            async with backend.acquire() as conn:
                for bank in names:
                    await conn.execute("DELETE FROM banks WHERE bank_id = $1", OracleLiteralStr(bank))
        finally:
            await backend.shutdown()
            clear_config_cache()


async def _same_hits_without_cartesian(store: OracleKnowledgeStore, bank: str, filters: SearchFilters) -> list:
    async def search():
        return await store.search(bank, QUERY, top_k=20, filters=filters, query_text="red page")

    with check_candidate_plans():
        found = await search()
    with check_candidate_plans("previous"):
        assert await search() == found
    return found.hits


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_oracle_search_reads_candidates_by_key_after_empty_table_statistics(banks):
    store, names = banks
    for bank in names:
        hits = await _same_hits_without_cartesian(store, bank, SearchFilters())
        odd = await _same_hits_without_cartesian(store, bank, SearchFilters(tags=["odd"], tags_match="any_strict"))
        assert len(hits) == len(odd) == 20
        assert all(hit.passage.text.startswith(f"{bank} ") for hit in hits + odd)
        assert all(hit.document.tags == ["odd"] for hit in odd)


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_oracle_search_candidate_cursors_avoid_cartesian_joins(banks):
    store, names = banks
    with check_candidate_plans("cursor"):
        found = await store.search(names[0], QUERY, top_k=20, filters=SearchFilters(), query_text="red page")
    assert len(found.hits) == 20
