"""Add Oracle memory_links covering indexes, graph composite indexes, and SQL/PGQ property graph.

Revision ID: o2b3c4d5e6f7
Revises: d4f8b2e6a1c9
Create Date: 2026-11-21

Optimizes Oracle 26ai link expansion and enables native SQL/PGQ graph pattern
matching over the Hindsight relational/vector schema:

1. Creates 4-column covering composite indexes on ``memory_links``
   (``idx_ml_from_type_weight`` and ``idx_ml_to_type_weight``) including the
   target unit ID (upgrading any 3-column index idempotently) so semantic and
   causal link expansion execute via index-only scans.
2. Adds covering composite indexes on ``unit_entities(entity_id, unit_id DESC)``,
   ``entity_cooccurrences(entity_id_2, entity_id_1)``, and
   ``memory_units(id, fact_type, updated_at)``.
3. Creates the zero-copy SQL/PGQ property graph ``hindsight_memory_graph`` over
   ``memory_units`` and ``entities`` (vertices) and ``memory_links``,
   ``unit_entities``, ``entity_cooccurrences``, and ``observation_sources``
   (edges) with ``TRUSTED MODE``.
4. Grants ``READ ON PROPERTY GRAPH hindsight_memory_graph`` automatically to
   every runtime user that holds ``SELECT`` on ``memory_units``.

Oracle-only: PostgreSQL skips all steps cleanly.
"""

from collections.abc import Sequence

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect
from hindsight_api.alembic._oracle_grants import GRANT_PROPERTY_GRAPH_PLSQL

revision: str = "o2b3c4d5e6f7"
down_revision: str | Sequence[str] | None = "d4f8b2e6a1c9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COVERING_LINK_INDEXES: tuple[tuple[str, int, str], ...] = (
    (
        "idx_ml_from_type_weight",
        4,
        "CREATE INDEX idx_ml_from_type_weight ON memory_links (from_unit_id, link_type, weight DESC, to_unit_id)",
    ),
    (
        "idx_ml_to_type_weight",
        4,
        "CREATE INDEX idx_ml_to_type_weight ON memory_links (to_unit_id, link_type, weight DESC, from_unit_id)",
    ),
)

_GRAPH_COVERING_INDEXES: tuple[tuple[str, str], ...] = (
    ("idx_ue_entity_unit", "CREATE INDEX idx_ue_entity_unit ON unit_entities (entity_id, unit_id DESC)"),
    (
        "idx_ec_entity2_entity1",
        "CREATE INDEX idx_ec_entity2_entity1 ON entity_cooccurrences (entity_id_2, entity_id_1)",
    ),
    ("idx_mu_id_ft_upd", "CREATE INDEX idx_mu_id_ft_upd ON memory_units (id, fact_type, updated_at)"),
)

_CREATE_PROPERTY_GRAPH_SQL = """
CREATE PROPERTY GRAPH hindsight_memory_graph
  VERTEX TABLES (
    memory_units
      KEY (id)
      LABEL memory_unit
      PROPERTIES (id, bank_id, fact_type, event_date, occurred_start, occurred_end, mentioned_at, updated_at, proof_count),
    entities
      KEY (id)
      LABEL entity
      PROPERTIES (id, bank_id, canonical_name, mention_count)
  )
  EDGE TABLES (
    memory_links
      KEY (from_unit_id, to_unit_id, link_type)
      SOURCE KEY (from_unit_id) REFERENCES memory_units (id)
      DESTINATION KEY (to_unit_id) REFERENCES memory_units (id)
      LABEL memory_link
      PROPERTIES (link_type, weight, bank_id, created_at),
    unit_entities
      KEY (unit_id, entity_id)
      SOURCE KEY (unit_id) REFERENCES memory_units (id)
      DESTINATION KEY (entity_id) REFERENCES entities (id)
      LABEL mentions
      NO PROPERTIES,
    entity_cooccurrences
      KEY (entity_id_1, entity_id_2)
      SOURCE KEY (entity_id_1) REFERENCES entities (id)
      DESTINATION KEY (entity_id_2) REFERENCES entities (id)
      LABEL cooccurs_with
      PROPERTIES (cooccurrence_count, last_cooccurred),
    observation_sources
      KEY (observation_id, source_id)
      SOURCE KEY (observation_id) REFERENCES memory_units (id)
      DESTINATION KEY (source_id) REFERENCES memory_units (id)
      LABEL derived_from
      NO PROPERTIES
  )
  OPTIONS (TRUSTED MODE)
"""

_GRANT_PROPERTY_GRAPH_PLSQL = GRANT_PROPERTY_GRAPH_PLSQL


def _oracle_exec_ignoring(sql: str, *codes: int) -> None:
    """Run one DDL statement, swallowing the given ORA- codes so a rerun is a no-op."""
    tolerated = " OR ".join(f"SQLCODE = {code}" for code in codes)
    block = (
        f"BEGIN EXECUTE IMMEDIATE :stmt; EXCEPTION WHEN OTHERS THEN IF {tolerated} THEN NULL; ELSE RAISE; END IF; END;"
    )
    op.get_bind().exec_driver_sql(block, {"stmt": sql})


def _oracle_replace_index_if_col_count_plsql(index_name: str, expected_col_count: int, create_ddl: str) -> str:
    idx_upper = index_name.upper()
    escaped_ddl = create_ddl.replace("'", "''")
    return f"""
DECLARE
    v_owner     VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA');
    v_col_count NUMBER := 0;
BEGIN
    SELECT COUNT(*)
    INTO v_col_count
    FROM all_ind_columns
    WHERE index_owner = v_owner
      AND index_name = '{idx_upper}';

    IF v_col_count != {expected_col_count} THEN
        IF v_col_count > 0 THEN
            BEGIN
                EXECUTE IMMEDIATE 'DROP INDEX {index_name}';
            EXCEPTION
                WHEN OTHERS THEN
                    IF SQLCODE != -1418 THEN RAISE; END IF;
            END;
        END IF;
        BEGIN
            EXECUTE IMMEDIATE '{escaped_ddl}';
        EXCEPTION
            WHEN OTHERS THEN
                IF SQLCODE NOT IN (-955, -1408) THEN RAISE; END IF;
        END;
    END IF;
END;
"""


def _oracle_upgrade() -> None:
    for index_name, col_count, create_ddl in _COVERING_LINK_INDEXES:
        op.execute(_oracle_replace_index_if_col_count_plsql(index_name, col_count, create_ddl))

    for _, create_ddl in _GRAPH_COVERING_INDEXES:
        _oracle_exec_ignoring(create_ddl, -955, -1408)

    _oracle_exec_ignoring(_CREATE_PROPERTY_GRAPH_SQL, -955, -42415, -1031, -905, -922, -4044)
    op.get_bind().exec_driver_sql(_GRANT_PROPERTY_GRAPH_PLSQL)


def _oracle_downgrade() -> None:
    _oracle_exec_ignoring("DROP PROPERTY GRAPH hindsight_memory_graph", -42404, -942, -905, -922, -4044)
    for index_name, _ in reversed(_GRAPH_COVERING_INDEXES):
        _oracle_exec_ignoring(f"DROP INDEX {index_name}", -1418)
    for index_name, _, _ in _COVERING_LINK_INDEXES:
        _oracle_exec_ignoring(f"DROP INDEX {index_name}", -1418)


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)  # PG slot intentionally absent, see module docstring


def downgrade() -> None:
    run_for_dialect(oracle=_oracle_downgrade)
