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
    assert "c.table_owner" in mig
    assert "c.table_name" in mig
    assert "user_ind_columns" not in mig


def _load_sparse_fbi_migration():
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
    return mod


def test_sparse_fbi_migration_verifies_definitions_and_handles_interrupted_downgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_sparse_fbi_migration()
    executed: list[str] = []
    state: dict[str, tuple[tuple[str, str, str, str, str, str], ...]] = {}

    def fake_exec(sql: str, *_codes: int) -> None:
        executed.append(sql)
        if sql.startswith("DROP INDEX idx_mu_unconsolidated"):
            state.pop("idx_mu_unconsolidated", None)
        elif sql.startswith("DROP INDEX idx_mu_bank_updated_at"):
            state.pop("idx_mu_bank_updated_at", None)
        elif "ON memory_units (bank_id, updated_at DESC)" in sql:
            state["idx_mu_bank_updated_at"] = (
                ("TENANT", "TENANT", "MEMORY_UNITS", "BANK_ID", "ASC", ""),
                ("TENANT", "TENANT", "MEMORY_UNITS", "SYS_NC00032$", "DESC", "SYS_EXTRACT_UTC(UPDATED_AT)"),
            )

    monkeypatch.setattr(mod, "_oracle_exec_ignoring", fake_exec)
    monkeypatch.setattr(mod, "_oracle_index_def", lambda name: state.get(name, ()))

    mod._oracle_downgrade()
    assert any("CREATE INDEX idx_mu_bank_updated_at ON memory_units (bank_id, updated_at DESC)" in s for s in executed)

    executed.clear()
    state["idx_mu_bank_updated_at"] = (
        ("TENANT", "TENANT", "MEMORY_UNITS", "BANK_ID", "ASC", ""),
        ("TENANT", "TENANT", "MEMORY_UNITS", "SYS_NC00032$", "DESC", "TRUNC(SYS_EXTRACT_UTC(UPDATED_AT))"),
    )
    with pytest.raises(RuntimeError, match="Unexpected definition"):
        mod._oracle_upgrade()
    assert executed == []

    state["idx_mu_unconsolidated"] = (
        (
            "TENANT",
            "TENANT",
            "MEMORY_UNITS",
            "SYS_NC00032$",
            "ASC",
            mod._canon_expr(
                'CASE WHEN ("CONSOLIDATED_AT" IS NOT NULL AND "CONSOLIDATION_FAILED_AT" IS NOT NULL '
                'AND ("FACT_TYPE"=\'experience\' OR "FACT_TYPE"=\'world\')) THEN "BANK_ID" END'
            ),
        ),
    )
    state["idx_mu_bank_updated_at"] = (
        ("TENANT", "TENANT", "MEMORY_UNITS", "BANK_ID", "ASC", ""),
        ("TENANT", "TENANT", "MEMORY_UNITS", "SYS_NC00032$", "DESC", "SYS_EXTRACT_UTC(UPDATED_AT)"),
    )
    mod._oracle_downgrade()
    assert executed == []

    state["idx_mu_bank_updated_at"] = (("TENANT", "TENANT", "OTHER_TABLE", "BANK_ID", "ASC", ""),)
    with pytest.raises(RuntimeError, match="Unexpected definition"):
        mod._oracle_upgrade()
    assert executed == []

    state.clear()
    monkeypatch.setattr(mod, "_oracle_exec_ignoring", lambda sql, *_codes: executed.append(sql))
    with pytest.raises(RuntimeError, match="Unexpected definition"):
        mod._oracle_upgrade()


def test_sparse_fbi_migration_preserves_literal_and_identifier_case() -> None:
    mod = _load_sparse_fbi_migration()

    for bad_expr in (
        'CASE WHEN ("CONSOLIDATED_AT" IS NULL AND "CONSOLIDATION_FAILED_AT" IS NULL AND ("FACT_TYPE"=\'experience\' OR "FACT_TYPE"=\'WORLD\')) THEN "BANK_ID" END',
        'CASE WHEN ("CONSOLIDATED_AT" IS NULL AND "CONSOLIDATION_FAILED_AT" IS NULL AND ("FACT_TYPE"=\'experience\' OR "FACT_TYPE"=\'w"orld\')) THEN "BANK_ID" END',
    ):
        assert not mod._is_unconsolidated_sparse_fbi(
            (("TENANT", "TENANT", "MEMORY_UNITS", "SYS_NC00032$", "ASC", mod._canon_expr(bad_expr)),)
        )

    assert not mod._is_desc_updated_at_index(
        (
            ("TENANT", "TENANT", "memory_units", "BANK_ID", "ASC", ""),
            (
                "TENANT",
                "TENANT",
                "memory_units",
                "SYS_NC00032$",
                "DESC",
                mod._canon_expr('SYS_EXTRACT_UTC("UPDATED_AT")'),
            ),
        )
    )
    assert not mod._is_desc_updated_at_index(
        (
            ("TENANT", "TENANT", "MEMORY_UNITS", "BANK_ID", "ASC", ""),
            (
                "TENANT",
                "TENANT",
                "MEMORY_UNITS",
                "SYS_NC00032$",
                "DESC",
                mod._canon_expr('SYS_EXTRACT_UTC("updated_at")'),
            ),
        )
    )
