"""Database regression for bulk curation on the shared store."""

import uuid

import asyncpg
import pytest

from hindsight_api.config import clear_config_cache
from hindsight_api.engine.db import create_database_backend
from hindsight_api.engine.db.oracle import OracleLiteralStr
from hindsight_api.engine.db.postgresql import PostgresConnection
from hindsight_api.engine.memories.pg import writes


@pytest.mark.asyncio
async def test_postgres_bulk_archive_round_trip_with_causal_link(pg0_db_url):
    raw = await asyncpg.connect(pg0_db_url)
    try:
        await _archive_round_trip(PostgresConnection(raw))
    finally:
        await raw.close()


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_oracle_bulk_archive_round_trip_with_causal_link(oracle_db_url, monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    clear_config_cache()
    backend = create_database_backend("oracle")
    await backend.initialize(oracle_db_url, min_size=1, max_size=2)
    try:
        async with backend.acquire() as conn:
            await _archive_round_trip(conn)
    finally:
        await backend.shutdown()
        clear_config_cache()


async def _archive_round_trip(conn):
    bank = OracleLiteralStr(str(uuid.uuid4())) if conn.backend_type == "oracle" else str(uuid.uuid4())
    reason = str(uuid.uuid4())
    ids = [uuid.uuid4(), uuid.uuid4()]
    try:
        async with conn.transaction():
            await conn.execute("INSERT INTO banks (bank_id, name) VALUES ($1, $1)", bank)
            await conn.executemany(
                "INSERT INTO memory_units (id, bank_id, text, fact_type, event_date) VALUES ($1,$2,$3,'world',now())",
                [(uid, bank, f"fact-{uid}") for uid in ids],
            )
            await conn.execute(
                "INSERT INTO memory_links (from_unit_id, to_unit_id, link_type, weight, bank_id) "
                "VALUES ($1,$2,'caused_by',0.5,$3)",
                *ids,
                bank,
            )
            moved = await writes.invalidate_memories(
                conn=conn, fq_table=str, bank_id=str(bank), unit_ids=list(map(str, ids)), reason=reason
            )
            assert moved == sorted(map(str, ids))
            assert await conn.fetchval("SELECT count(*) FROM memory_units WHERE bank_id=$1", bank) == 0
            assert (
                await conn.fetchval("SELECT invalidation_reason FROM invalidated_memory_units WHERE id=$1", moved[0])
                == reason
            )
            for uid in reversed(moved):
                restored = await writes.restore_memory(conn=conn, fq_table=str, bank_id=str(bank), unit_id=uid)
                assert restored and restored.text == f"fact-{uid}"
            assert await conn.fetchval("SELECT count(*) FROM invalidated_memory_units WHERE bank_id=$1", bank) == 0
            assert (
                await conn.fetchval(
                    "SELECT count(*) FROM memory_links WHERE bank_id=$1 AND link_type='caused_by'", bank
                )
                == 1
            )
            # The second invalidation can recover the edge only from the first archived endpoint.
            for uid in moved:
                assert await writes.invalidate_memory(
                    conn=conn, fq_table=str, bank_id=str(bank), unit_id=uid, reason=None
                )
            for uid in moved:
                assert await writes.restore_memory(conn=conn, fq_table=str, bank_id=str(bank), unit_id=uid)
            assert (
                await conn.fetchval(
                    "SELECT weight FROM memory_links WHERE from_unit_id=$1 AND to_unit_id=$2 AND link_type='caused_by'",
                    *ids,
                )
                == 0.5
            )
    finally:
        await conn.execute("DELETE FROM banks WHERE bank_id=$1", bank)
