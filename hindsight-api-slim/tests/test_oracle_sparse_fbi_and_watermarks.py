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


@pytest.mark.asyncio
async def test_count_consolidation_backlog_ora_returns_zero_gauge_and_escapes_schema() -> None:
    conn = MagicMock()
    conn.backend_type = "oracle"
    conn.fetchval = AsyncMock(return_value=0)

    result = await ora_counts.count_consolidation_backlog_ora(conn=conn, schema='TENANT"A', per_bank=False)
    assert result == {None: 0}
    sql = conn.fetchval.await_args.args[0]
    assert '"TENANT""A".memory_units' in sql

    with pytest.raises(ValueError, match="Invalid Oracle identifier"):
        await ora_counts.count_consolidation_backlog_ora(conn=conn, schema="", per_bank=False)


def test_sparse_fbi_migration_uses_current_schema_all_views() -> None:
    from pathlib import Path

    mig = (
        Path(__file__).resolve().parents[1]
        / "hindsight_api"
        / "alembic"
        / "versions"
        / "a9c3e5f7b1d2_oracle_sparse_fbi_and_nondesc_updated_at.py"
    ).read_text(encoding="utf-8")
    assert "FROM all_ind_columns" in mig
    assert "all_ind_expressions" in mig
    assert "SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')" in mig
    assert "table_owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')" in mig
    assert "table_name = 'MEMORY_UNITS'" in mig
    assert "user_ind_columns" not in mig


def test_sparse_fbi_migration_verifies_definitions_and_handles_interrupted_downgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    from pathlib import Path

    mig_path = (
        Path(__file__).resolve().parents[1]
        / "hindsight_api"
        / "alembic"
        / "versions"
        / "a9c3e5f7b1d2_oracle_sparse_fbi_and_nondesc_updated_at.py"
    )
    spec = importlib.util.spec_from_file_location("mig_a9c3e5f7b1d2", mig_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    executed: list[str] = []
    monkeypatch.setattr(mod, "_oracle_exec_ignoring", lambda sql, *codes: executed.append(sql))

    # Interrupted downgrade (index already dropped before retry): must recreate DESC index.
    monkeypatch.setattr(mod, "_oracle_mu_index_columns", lambda _name: [])
    mod._oracle_downgrade()
    assert any("CREATE INDEX idx_mu_bank_updated_at ON memory_units (bank_id, updated_at DESC)" in s for s in executed)

    # Unrelated custom same-name indexes on MEMORY_UNITS must NOT be dropped on downgrade...
    executed.clear()
    monkeypatch.setattr(mod, "_oracle_mu_index_columns", lambda _name: [("CUSTOM_COL", "ASC", "")])
    mod._oracle_downgrade()
    assert executed == []

    # ...and must fail loudly on upgrade instead of silently accepting a mismatched index.
    with pytest.raises(RuntimeError, match="Unexpected existing definition"):
        mod._oracle_upgrade()
