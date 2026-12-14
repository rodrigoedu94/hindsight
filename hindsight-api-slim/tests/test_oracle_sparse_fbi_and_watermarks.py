"""Unit tests for Oracle Sparse FBI consolidation queries and UTC watermark normalization."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from hindsight_api.engine.db.result import DictResultRow
from hindsight_api.engine.memories.ora import banks as ora_banks
from hindsight_api.engine.memories.ora import counts as ora_counts
from hindsight_api.engine.memories.ora import reads as ora_reads
from hindsight_api.engine.memories.ora.pgq import build_pgq_seed_ids_cte
from hindsight_api.engine.memories.postgres import PostgresMemories


@pytest.mark.asyncio
async def test_ora_watermarks_attach_utc_tzinfo_to_naive_sys_extract_utc() -> None:
    naive = datetime(2026, 12, 14, 6, 0, 0)
    conn = MagicMock()
    conn.backend_type = "oracle"
    conn.fetchval = AsyncMock(return_value=naive)

    latest = await ora_reads.latest_memory_write_at(conn=conn, fq_table=lambda t: t, bank_id="b1")
    scoped = await ora_reads.newest_memory_updated_at(
        conn=conn, fq_table=lambda t: t, bank_id="b1", until=datetime(2026, 12, 15, tzinfo=timezone.utc)
    )
    assert latest == datetime(2026, 12, 14, 6, 0, 0, tzinfo=timezone.utc)
    assert scoped == datetime(2026, 12, 14, 6, 0, 0, tzinfo=timezone.utc)

    conn.fetch = AsyncMock(return_value=[DictResultRow({"bank_id": "b1", "last_fact_at": naive})])
    listed = await ora_banks.list_bank_rows(conn=conn, fq_table=lambda t: t, where_clause="", params=[])
    paged = await ora_banks.bank_page_rows(conn=conn, fq_table=lambda t: t, bank_ids=["b1"], sql_owned=["b1"])
    assert listed[0]["last_fact_at"].tzinfo == timezone.utc
    assert paged[0]["last_fact_at"].tzinfo == timezone.utc


@pytest.mark.asyncio
async def test_oracle_sparse_fbi_consolidation_queries_match_indexed_expression() -> None:
    store = PostgresMemories({})
    conn = MagicMock()
    conn.backend_type = "oracle"
    conn.fetchval = AsyncMock(return_value=1)
    conn.fetch = AsyncMock(return_value=[{"bank_id": "b1", "count": 3}])

    assert await store.has_pending_consolidation(conn=conn, fq_table=lambda t: t, bank_id="b1") is True
    pending_sql = conn.fetchval.await_args.args[0]
    assert ora_counts.ORACLE_UNCONSOLIDATED_FBI_EXPR in pending_sql
    assert "FETCH FIRST 1 ROW ONLY" in pending_sql

    backlog = await store.count_consolidation_backlog(
        conn=conn, schema="HS_TEST", per_bank=True, bank_ids=AsyncMock(return_value=["b1"])
    )
    assert backlog == {"b1": 3}
    backlog_sql = conn.fetch.await_args.args[0]
    assert ora_counts.ORACLE_UNCONSOLIDATED_FBI_EXPR in backlog_sql
    assert "SET LOCAL" not in backlog_sql


def test_pgq_seed_ids_cte_uses_json_table_hextoraw() -> None:
    cte = build_pgq_seed_ids_cte("$1")
    assert "JSON_TABLE(" in cte
    assert "HEXTORAW(REPLACE(jt.id_hex, '-', ''))" in cte
    assert "ANY(" not in cte
