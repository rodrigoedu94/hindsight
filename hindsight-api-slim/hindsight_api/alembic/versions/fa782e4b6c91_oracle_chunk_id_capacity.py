"""Keep the escaped chunk key intact on Oracle, including both references to it.

An AL32UTF8 bank and document can occupy 256 and 512 CHAR in earlier schemas.
The escaped form needs at most four bytes per source character, plus the two
separators and the decimal chunk index. 3,200 bytes fits a standard VARCHAR2.
"""

from collections.abc import Sequence

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "fa782e4b6c91"
down_revision: str | Sequence[str] | None = "e97a8c2b4f61"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _oracle_upgrade() -> None:
    for table in ("chunks", "memory_units", "invalidated_memory_units"):
        op.execute(f"ALTER TABLE {table} MODIFY (chunk_id VARCHAR2(3200 BYTE))")


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)


def downgrade() -> None:
    # Earlier code reads the same keys, and narrowing would reject existing rows.
    run_for_dialect()
