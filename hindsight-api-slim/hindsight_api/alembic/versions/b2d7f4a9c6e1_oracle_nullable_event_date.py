"""Let Oracle store a memory without a date, as PostgreSQL does

Revision ID: b2d7f4a9c6e1
Revises: fa782e4b6c91
Create Date: 2026-12-23

``event_date`` was NOT NULL in the Oracle baseline, while aa2b3c4d5e6f had already made it nullable
on PostgreSQL. A retain with ``timestamp: null`` therefore failed on Oracle with ORA-01400.
"""

from collections.abc import Sequence

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "b2d7f4a9c6e1"
down_revision: str | Sequence[str] | None = "fa782e4b6c91"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _oracle_upgrade() -> None:
    for table in ("memory_units", "invalidated_memory_units"):
        # ORA-01451: already nullable, so a run repeated after a partial failure still converges.
        op.execute(
            f"""
            BEGIN
                EXECUTE IMMEDIATE 'ALTER TABLE {table} MODIFY (event_date NULL)';
            EXCEPTION
                WHEN OTHERS THEN
                    IF SQLCODE != -1451 THEN RAISE; END IF;
            END;
            """
        )


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)


def downgrade() -> None:
    # Earlier code reads a missing date, and restoring NOT NULL would need invented dates.
    run_for_dialect()
