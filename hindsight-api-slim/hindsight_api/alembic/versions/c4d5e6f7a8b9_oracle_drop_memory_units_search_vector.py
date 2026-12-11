"""Drop unused search_vector CLOB from memory_units on Oracle.

Oracle full-text search uses an Oracle Text ``CTXSYS.CONTEXT`` index directly
on ``memory_units(text)``; no Oracle code path reads or writes
``memory_units.search_vector``. On Oracle Autonomous AI Database 26ai Always
Free (``23.26.4.1.0``), ``_partition_large_extents`` enforces an 8 MB initial
extent floor for every LOB partition of ``memory_units`` (``LIST (bank_id)
AUTOMATIC``), so keeping an unused CLOB column costs 8.0625 MB per materialized
bank partition (8 MB LOB partition + 64 KB LOB index partition).

Dropping ``search_vector`` is metadata-only on Oracle 23ai/26ai (matching
``e7c3a9f1b2d5`` for ``invalidated_memory_units``), reduces per-bank partition
overhead from 88.625 MB to 80.5625 MB (~9.1% immediate savings with zero
behavioral change or length cap), and leaves PostgreSQL untouched.

Revision ID: c4d5e6f7a8b9
Revises: b9e1f3a5c7d2
Create Date: 2026-12-11
"""

from collections.abc import Sequence

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "c4d5e6f7a8b9"
down_revision: str | Sequence[str] | None = "b9e1f3a5c7d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _pg_upgrade() -> None:
    pass


def _pg_downgrade() -> None:
    pass


def _oracle_upgrade() -> None:
    # Oracle lacks `DROP COLUMN IF EXISTS`; swallow ORA-00904 (column does not
    # exist) so the migration is idempotent across already-cleaned schemas.
    op.execute(
        """
        BEGIN
            EXECUTE IMMEDIATE 'ALTER TABLE memory_units DROP COLUMN search_vector';
        EXCEPTION WHEN OTHERS THEN
            IF SQLCODE != -904 THEN RAISE; END IF;
        END;
        """
    )


def _oracle_downgrade() -> None:
    # Swallow ORA-01430 (column already exists) for idempotency.
    op.execute(
        """
        BEGIN
            EXECUTE IMMEDIATE 'ALTER TABLE memory_units ADD (search_vector CLOB)';
        EXCEPTION WHEN OTHERS THEN
            IF SQLCODE != -1430 THEN RAISE; END IF;
        END;
        """
    )


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=_oracle_downgrade)
