"""Merge the Oracle 26ai delta head with the upstream 1.3.1 head.

``deploy/v1.3.1-26ai`` carries an Oracle-only delta that was written on top of
``kbtok1a2b3c4`` while upstream 1.3.1 advanced along a different branch from the
same ancestor, leaving two Alembic heads:

  * ``f7a8b9c0d1e2`` — Oracle 26ai delta
    (``o2b3c4d5e6f7`` property graph and PGQ indexes ->
     ``e3c4d5e6f7a8`` knowledge-bank tables ->
     ``f7a8b9c0d1e2`` runtime-grant re-apply)

  * ``d4f8b2e6a1c9`` — upstream 1.3.1
    (``b7e4c1a9d2f6`` knowledge-ingest parents ->
     ``c0a5f7e2d913`` cancel payloadless pending consolidations ->
     ``d4f8b2e6a1c9`` consolidation outage failure counters)

Both fork from ``kbtok1a2b3c4``, so ``alembic upgrade head`` is ambiguous and any
new revision has to pick one parent, orphaning the other. This revision
linearises the DAG into a single head. It has no schema effect on either
dialect; both slots are explicit no-ops.

Revision ID: b9e1f3a5c7d2
Revises: f7a8b9c0d1e2, d4f8b2e6a1c9
Create Date: 2026-12-02
"""

from collections.abc import Sequence

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "b9e1f3a5c7d2"
down_revision: str | Sequence[str] | None = ("f7a8b9c0d1e2", "d4f8b2e6a1c9")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _pg_upgrade() -> None:
    pass


def _pg_downgrade() -> None:
    pass


def _oracle_upgrade() -> None:
    pass


def _oracle_downgrade() -> None:
    pass


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=_oracle_downgrade)
