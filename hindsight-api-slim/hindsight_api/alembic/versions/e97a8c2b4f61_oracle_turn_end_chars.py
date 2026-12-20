"""Keep Oracle turn markers wide enough for every SessionMessage.id.

Revision ID: e97a8c2b4f61
Revises: ca438ab1e2d7
Create Date: 2026-12-20 07:35 UTC, Codex
"""

from collections.abc import Sequence

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "e97a8c2b4f61"
down_revision: str | Sequence[str] | None = "ca438ab1e2d7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _oracle_upgrade() -> None:
    # Preserve the original capacity even for schemas created with CHAR semantics.
    op.execute("ALTER TABLE sessions MODIFY (last_turn_end VARCHAR2(512 CHAR))")


def _oracle_downgrade() -> None:
    # Older code can read this column. Narrowing to BYTE would reject existing multibyte ids.
    pass


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(oracle=_oracle_downgrade)
