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


def _oracle_index_has_desc(index_name: str) -> bool:
    """Return True if ``index_name`` currently has any DESC column."""
    row = (
        op.get_bind()
        .exec_driver_sql(
            "SELECT COUNT(*) FROM user_ind_columns WHERE index_name = UPPER(:1) AND descend = 'DESC'",
            (index_name,),
        )
        .fetchone()
    )
    return bool(row and row[0] > 0)


def _oracle_upgrade() -> None:
    if _oracle_index_has_desc(_ORACLE_UPDATED_AT_INDEX):
        _oracle_exec_ignoring(f"DROP INDEX {_ORACLE_UPDATED_AT_INDEX}", -1418)
    _oracle_exec_ignoring(
        f"CREATE INDEX {_ORACLE_UPDATED_AT_INDEX} ON memory_units (bank_id, SYS_EXTRACT_UTC(updated_at))",
        -955,
        -1408,
    )
    _oracle_exec_ignoring(_SPARSE_FBI_DDL, -955, -1408)


def _oracle_downgrade() -> None:
    _oracle_exec_ignoring(f"DROP INDEX {_ORACLE_UNCONSOLIDATED_INDEX}", -1418)
    _oracle_exec_ignoring(f"DROP INDEX {_ORACLE_UPDATED_AT_INDEX}", -1418)
    _oracle_exec_ignoring(
        f"CREATE INDEX {_ORACLE_UPDATED_AT_INDEX} ON memory_units (bank_id, updated_at DESC)",
        -955,
        -1408,
    )


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)  # PG slot intentionally absent, see module docstring


def downgrade() -> None:
    run_for_dialect(oracle=_oracle_downgrade)
