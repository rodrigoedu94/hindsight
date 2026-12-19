"""Merge the fork and 1.3.3 heads and persist Oracle passage grouping keys.

Revision ID: ca438ab1e2d7
Revises: a9c3e5f7b1d2, 987888d4c7fa
Create Date: 2026-12-19 UTC, Codex
"""

from collections.abc import Sequence

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect
from hindsight_api.alembic._oracle_grants import GRANT_SESSION_TABLES_PLSQL

revision: str = "ca438ab1e2d7"
down_revision: str | Sequence[str] | None = ("a9c3e5f7b1d2", "987888d4c7fa")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES = ("kb_passages", "kb_staged_passages")


def _oracle_upgrade() -> None:
    # Oracle commits each DDL separately. A retry may already have added the first column.
    for table in _TABLES:
        op.execute(f"""
            BEGIN
                EXECUTE IMMEDIATE 'ALTER TABLE {table} ADD (view_of CLOB)';
            EXCEPTION WHEN OTHERS THEN
                IF SQLCODE != -1430 THEN RAISE; END IF;
            END;
        """)

    op.execute(GRANT_SESSION_TABLES_PLSQL)


def _oracle_downgrade() -> None:
    for table in reversed(_TABLES):
        op.execute(f"""
            BEGIN
                EXECUTE IMMEDIATE 'ALTER TABLE {table} DROP COLUMN view_of';
            EXCEPTION WHEN OTHERS THEN
                IF SQLCODE != -904 THEN RAISE; END IF;
            END;
        """)


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(oracle=_oracle_downgrade)
