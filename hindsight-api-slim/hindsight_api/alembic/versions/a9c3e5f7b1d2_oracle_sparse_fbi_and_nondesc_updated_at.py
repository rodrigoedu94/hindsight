"""Oracle 26ai B-tree physics: Sparse FBI idx_mu_unconsolidated and non-DESC idx_mu_bank_updated_at.

1. ``idx_mu_unconsolidated``: Oracle B-trees omit entries whose entire key is NULL.
   Indexing ``CASE WHEN consolidated_at IS NULL AND consolidation_failed_at IS NULL
   AND fact_type IN ('experience', 'world') THEN bank_id END`` gives an Oracle-native
   equivalent to PostgreSQL's partial index: 0 leaf blocks when the consolidation
   backlog is drained, and sub-millisecond ``INDEX RANGE SCAN`` / ``INDEX FULL SCAN``
   on pending probes and all-bank backlog gauges (replacing full table / index+rowid
   scans on ``memory_units``).

2. ``idx_mu_bank_updated_at``: Recreating the index as
   ``(bank_id, SYS_EXTRACT_UTC(updated_at))`` without ``DESC`` removes Oracle's
   hidden ``SYS_OP_DESCEND`` virtual column, unlocking ``INDEX RANGE SCAN (MIN/MAX)``
   for ``MAX(SYS_EXTRACT_UTC(updated_at))`` watermarks (~2-4 buffer gets vs 28k+).

PostgreSQL already has partial ``idx_memory_units_unconsolidated`` and does not wrap
``DESC`` index columns in ``SYS_OP_DESCEND``, so the PG slot is intentionally absent.

Revision ID: a9c3e5f7b1d2
Revises: 46fd60b4fa66
Create Date: 2026-12-14
"""

from collections.abc import Sequence

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "a9c3e5f7b1d2"
down_revision: str | Sequence[str] | None = "46fd60b4fa66"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ORACLE_UNCONSOLIDATED_INDEX = "idx_mu_unconsolidated"
_ORACLE_UPDATED_AT_INDEX = "idx_mu_bank_updated_at"

_SPARSE_FBI_DDL = (
    f"CREATE INDEX {_ORACLE_UNCONSOLIDATED_INDEX} ON memory_units ("
    "CASE WHEN consolidated_at IS NULL AND consolidation_failed_at IS NULL "
    "AND fact_type IN ('experience', 'world') THEN bank_id END)"
)


def _oracle_exec_ignoring(sql: str, *codes: int) -> None:
    """Run one DDL statement, swallowing the given ORA- codes so retries are idempotent."""
    tolerated = " OR ".join(f"SQLCODE = {code}" for code in codes)
    escaped = sql.replace("'", "''")
    op.get_bind().exec_driver_sql(
        f"BEGIN EXECUTE IMMEDIATE '{escaped}'; EXCEPTION WHEN OTHERS THEN IF {tolerated} THEN NULL; ELSE RAISE; END IF; END;"
    )


def _oracle_mu_index_columns(index_name: str) -> list[tuple[str, str, str]]:
    """Return ``(column_name, descend, expression)`` tuples for ``index_name`` on ``MEMORY_UNITS`` in CURRENT_SCHEMA."""
    rows = (
        op.get_bind()
        .exec_driver_sql(
            "SELECT c.column_name, c.descend, e.column_expression "
            "FROM all_ind_columns c "
            "LEFT JOIN all_ind_expressions e "
            "ON e.index_owner = c.index_owner "
            "AND e.index_name = c.index_name "
            "AND e.column_position = c.column_position "
            "WHERE c.index_owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
            "AND c.table_owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
            "AND c.table_name = 'MEMORY_UNITS' "
            "AND c.index_name = UPPER(:1) "
            "ORDER BY c.column_position",
            (index_name,),
        )
        .fetchall()
    )
    return [(str(col or "").upper(), str(desc or "").upper(), str(expr or "").upper()) for col, desc, expr in rows]


def _has_tokens(text: str, tokens: tuple[str, ...]) -> bool:
    return all(tok in text for tok in tokens)


def _is_desc_updated_at_index(cols: list[tuple[str, str, str]]) -> bool:
    if len(cols) != 2:
        return False
    return (cols[0][0], cols[0][1], cols[1][1]) == ("BANK_ID", "ASC", "DESC") and "UPDATED_AT" in (
        cols[1][2] or cols[1][0]
    )


def _is_nondesc_utc_updated_at_index(cols: list[tuple[str, str, str]]) -> bool:
    if len(cols) != 2:
        return False
    return (cols[0][0], cols[0][1], cols[1][1]) == ("BANK_ID", "ASC", "ASC") and _has_tokens(
        cols[1][2], ("SYS_EXTRACT_UTC", "UPDATED_AT")
    )


def _is_unconsolidated_sparse_fbi(cols: list[tuple[str, str, str]]) -> bool:
    if len(cols) != 1:
        return False
    return _has_tokens(cols[0][2], ("CONSOLIDATED_AT", "CONSOLIDATION_FAILED_AT", "FACT_TYPE", "BANK_ID"))


def _oracle_upgrade() -> None:
    updated_cols = _oracle_mu_index_columns(_ORACLE_UPDATED_AT_INDEX)
    if _is_desc_updated_at_index(updated_cols):
        _oracle_exec_ignoring(f"DROP INDEX {_ORACLE_UPDATED_AT_INDEX}", -1418)
        updated_cols = []
    if not updated_cols:
        _oracle_exec_ignoring(
            f"CREATE INDEX {_ORACLE_UPDATED_AT_INDEX} ON memory_units (bank_id, SYS_EXTRACT_UTC(updated_at))",
            -955,
            -1408,
        )
    elif not _is_nondesc_utc_updated_at_index(updated_cols):
        raise RuntimeError(f"Unexpected existing definition for {_ORACLE_UPDATED_AT_INDEX}: {updated_cols!r}")

    unconsolidated_cols = _oracle_mu_index_columns(_ORACLE_UNCONSOLIDATED_INDEX)
    if not unconsolidated_cols:
        _oracle_exec_ignoring(_SPARSE_FBI_DDL, -955, -1408)
    elif not _is_unconsolidated_sparse_fbi(unconsolidated_cols):
        raise RuntimeError(
            f"Unexpected existing definition for {_ORACLE_UNCONSOLIDATED_INDEX}: {unconsolidated_cols!r}"
        )


def _oracle_downgrade() -> None:
    unconsolidated_cols = _oracle_mu_index_columns(_ORACLE_UNCONSOLIDATED_INDEX)
    if _is_unconsolidated_sparse_fbi(unconsolidated_cols):
        _oracle_exec_ignoring(f"DROP INDEX {_ORACLE_UNCONSOLIDATED_INDEX}", -1418)

    updated_cols = _oracle_mu_index_columns(_ORACLE_UPDATED_AT_INDEX)
    if _is_nondesc_utc_updated_at_index(updated_cols):
        _oracle_exec_ignoring(f"DROP INDEX {_ORACLE_UPDATED_AT_INDEX}", -1418)
        updated_cols = []
    if not updated_cols:
        _oracle_exec_ignoring(
            f"CREATE INDEX {_ORACLE_UPDATED_AT_INDEX} ON memory_units (bank_id, updated_at DESC)",
            -955,
            -1408,
        )


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)  # PG slot intentionally absent, see module docstring


def downgrade() -> None:
    run_for_dialect(oracle=_oracle_downgrade)
