"""Add Oracle 26ai covering graph indexes and Oracle Text FILTER BY / SDATA indexes.

Revision ID: e9f0a1b2c3d4
Revises: d8e9f0a1b2c3
Create Date: 2026-12-12

Oracle AI Database 26ai Wave-2 retrieval optimizations (PostgreSQL no-op):

1. Upgrades ``idx_ml_from_type_weight`` and ``idx_ml_to_type_weight`` on
   ``memory_links`` to covering 4-column indexes including the target unit ID
   so semantic and causal link expansion execute via index-only scans.
2. Adds covering composite indexes on ``unit_entities(entity_id, unit_id DESC)``,
   ``entity_cooccurrences(entity_id_2, entity_id_1)``,
   ``memory_units(id, fact_type, updated_at)``, and
   ``kb_passage_vectors(bank_id, role, document_id, idx)``.
3. Rebuilds ``idx_mu_content_text`` with ``FILTER BY fact_type`` and a
   per-schema-isolated ``MULTI_COLUMN_DATASTORE`` ``SDATA`` section ``bank_key``
   over ``SUBSTRB(bank_id, 1, 200)`` (avoiding both the 249-byte Oracle Text
   SDATA limit for 255-byte bank IDs and cross-schema preference collisions when
   one migration login serves multiple ``CURRENT_SCHEMA`` tenants), and rebuilds
   ``idx_kb_passages_text`` with the same ``SDATA`` ``bank_key`` section.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import NamedTuple

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "e9f0a1b2c3d4"
down_revision: str | Sequence[str] | None = "d8e9f0a1b2c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Preference / section-group prefixes are <= 13 chars so ``<prefix>_<12-hex>``
# stays <= 26 chars (strictly within Oracle Text's 30-byte identifier cap) while
# keeping the ``HS_MU_BANK_SG`` / ``HS_KB_BANK_SG`` marker detectable in ALL_INDEXES.
_MU_DATASTORE_PREFIX = "hs_mu_bank_ds"
_MU_SECTION_GROUP_PREFIX = "hs_mu_bank_sg"
_KB_DATASTORE_PREFIX = "hs_kb_bank_ds"
_KB_SECTION_GROUP_PREFIX = "hs_kb_bank_sg"

_COVERING_NEW_INDEXES: tuple[tuple[str, str], ...] = (
    ("idx_ue_entity_unit", "CREATE INDEX idx_ue_entity_unit ON unit_entities (entity_id, unit_id DESC)"),
    (
        "idx_ec_entity2_entity1",
        "CREATE INDEX idx_ec_entity2_entity1 ON entity_cooccurrences (entity_id_2, entity_id_1)",
    ),
    ("idx_mu_id_ft_upd", "CREATE INDEX idx_mu_id_ft_upd ON memory_units (id, fact_type, updated_at)"),
)

_KB_PVEC_INDEX_NAME = "idx_kb_pvec_bank_role"
_KB_PVEC_INDEX_DDL = "CREATE INDEX idx_kb_pvec_bank_role ON kb_passage_vectors (bank_id, role, document_id, idx)"


class _TextIndexSpec(NamedTuple):
    table_name: str
    index_name: str
    datastore_prefix: str
    section_group_prefix: str
    filter_by_clause: str = ""


_MU_TEXT_SPEC = _TextIndexSpec(
    table_name="memory_units",
    index_name="idx_mu_content_text",
    datastore_prefix=_MU_DATASTORE_PREFIX,
    section_group_prefix=_MU_SECTION_GROUP_PREFIX,
    filter_by_clause="FILTER BY fact_type",
)

_KB_TEXT_SPEC = _TextIndexSpec(
    table_name="kb_passages",
    index_name="idx_kb_passages_text",
    datastore_prefix=_KB_DATASTORE_PREFIX,
    section_group_prefix=_KB_SECTION_GROUP_PREFIX,
)


def _oracle_create_index_if_missing_plsql(ddl: str, *, ignore_missing_table: bool = False) -> str:
    escaped = ddl.replace("'", "''")
    tolerated = "SQLCODE IN (-955, -1408, -942)" if ignore_missing_table else "SQLCODE IN (-955, -1408)"
    return f"""
BEGIN
    EXECUTE IMMEDIATE '{escaped}';
EXCEPTION
    WHEN OTHERS THEN
        IF {tolerated} THEN NULL; ELSE RAISE; END IF;
END;
"""


def _oracle_drop_index_if_exists_plsql(index_name: str) -> str:
    return f"""
BEGIN
    EXECUTE IMMEDIATE 'DROP INDEX {index_name}';
EXCEPTION
    WHEN OTHERS THEN
        IF SQLCODE != -1418 THEN RAISE; END IF;
END;
"""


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


def _schema_pref_tag(schema_name: str) -> str:
    """Return the exact case-sensitive 12-hex suffix matching Oracle's ``STANDARD_HASH(v_owner, 'SHA256')``."""
    return hashlib.sha256(schema_name.encode("utf-8")).hexdigest()[:12]


def _oracle_upgrade_text_sdata_index_plsql(spec: _TextIndexSpec) -> str:
    tbl_upper = spec.table_name.upper()
    idx_upper = spec.index_name.upper()
    filter_sql = f" {spec.filter_by_clause}" if spec.filter_by_clause else ""
    return f"""
DECLARE
    v_owner          VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA');
    v_pref_owner     VARCHAR2(128) := USER;
    v_tag            VARCHAR2(12);
    v_ds             VARCHAR2(30);
    v_sg             VARCHAR2(30);
    v_tbl_exists     NUMBER := 0;
    v_valid_upgraded NUMBER := 0;
BEGIN
    SELECT COUNT(*)
    INTO v_tbl_exists
    FROM all_tables
    WHERE owner = v_owner
      AND table_name = '{tbl_upper}';

    IF v_tbl_exists = 0 THEN
        RETURN;
    END IF;

    SELECT SUBSTR(LOWER(RAWTOHEX(STANDARD_HASH(v_owner, 'SHA256'))), 1, 12)
    INTO v_tag
    FROM DUAL;

    v_ds := '{spec.datastore_prefix}_' || v_tag;
    v_sg := '{spec.section_group_prefix}_' || v_tag;

    SELECT COUNT(*)
    INTO v_valid_upgraded
    FROM all_indexes
    WHERE owner = v_owner
      AND index_name = '{idx_upper}'
      AND status = 'VALID'
      AND domidx_status = 'VALID'
      AND domidx_opstatus = 'VALID'
      AND UPPER(parameters) LIKE '%' || UPPER(v_sg) || '%';

    IF v_valid_upgraded > 0 THEN
        RETURN;
    END IF;

    BEGIN
        EXECUTE IMMEDIATE 'DROP INDEX {spec.index_name} FORCE';
    EXCEPTION
        WHEN OTHERS THEN
            IF SQLCODE != -1418 THEN RAISE; END IF;
    END;

    BEGIN CTX_DDL.DROP_PREFERENCE(v_ds); EXCEPTION WHEN OTHERS THEN NULL; END;
    BEGIN CTX_DDL.DROP_SECTION_GROUP(v_sg); EXCEPTION WHEN OTHERS THEN NULL; END;

    CTX_DDL.CREATE_PREFERENCE(v_ds, 'MULTI_COLUMN_DATASTORE');
    CTX_DDL.SET_ATTRIBUTE(v_ds, 'COLUMNS', 'text, SUBSTRB(bank_id, 1, 200) bank_key');
    CTX_DDL.CREATE_SECTION_GROUP(v_sg, 'BASIC_SECTION_GROUP');
    CTX_DDL.ADD_SDATA_SECTION(v_sg, 'bank_key', 'bank_key', 'VARCHAR2');

    EXECUTE IMMEDIATE
        'CREATE INDEX {spec.index_name} ON {spec.table_name}(text) '
        || 'INDEXTYPE IS CTXSYS.CONTEXT{filter_sql} '
        || 'PARAMETERS (''DATASTORE ' || v_pref_owner || '.' || v_ds
        || ' SECTION GROUP ' || v_pref_owner || '.' || v_sg
        || ' SYNC (ON COMMIT)'')';
END;
"""


def _oracle_downgrade_text_sdata_index_plsql(spec: _TextIndexSpec) -> str:
    tbl_upper = spec.table_name.upper()
    idx_upper = spec.index_name.upper()
    sg_prefix_upper = spec.section_group_prefix.upper()
    restore_sql = (
        f"CREATE INDEX {spec.index_name} ON {spec.table_name}(text) "
        f"INDEXTYPE IS CTXSYS.CONTEXT "
        f"PARAMETERS (''SYNC (ON COMMIT)'')"
    )
    return f"""
DECLARE
    v_owner          VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA');
    v_tag            VARCHAR2(12);
    v_ds             VARCHAR2(30);
    v_sg             VARCHAR2(30);
    v_tbl_exists     NUMBER := 0;
    v_valid_baseline NUMBER := 0;
BEGIN
    SELECT COUNT(*)
    INTO v_tbl_exists
    FROM all_tables
    WHERE owner = v_owner
      AND table_name = '{tbl_upper}';

    IF v_tbl_exists = 0 THEN
        RETURN;
    END IF;

    SELECT SUBSTR(LOWER(RAWTOHEX(STANDARD_HASH(v_owner, 'SHA256'))), 1, 12)
    INTO v_tag
    FROM DUAL;

    v_ds := '{spec.datastore_prefix}_' || v_tag;
    v_sg := '{spec.section_group_prefix}_' || v_tag;

    SELECT COUNT(*)
    INTO v_valid_baseline
    FROM all_indexes
    WHERE owner = v_owner
      AND index_name = '{idx_upper}'
      AND status = 'VALID'
      AND domidx_status = 'VALID'
      AND domidx_opstatus = 'VALID'
      AND UPPER(COALESCE(parameters, '')) NOT LIKE '%{sg_prefix_upper}%';

    IF v_valid_baseline > 0 THEN
        BEGIN CTX_DDL.DROP_PREFERENCE(v_ds); EXCEPTION WHEN OTHERS THEN NULL; END;
        BEGIN CTX_DDL.DROP_SECTION_GROUP(v_sg); EXCEPTION WHEN OTHERS THEN NULL; END;
        RETURN;
    END IF;

    BEGIN
        EXECUTE IMMEDIATE 'DROP INDEX {spec.index_name} FORCE';
    EXCEPTION
        WHEN OTHERS THEN
            IF SQLCODE != -1418 THEN RAISE; END IF;
    END;

    BEGIN CTX_DDL.DROP_PREFERENCE(v_ds); EXCEPTION WHEN OTHERS THEN NULL; END;
    BEGIN CTX_DDL.DROP_SECTION_GROUP(v_sg); EXCEPTION WHEN OTHERS THEN NULL; END;

    EXECUTE IMMEDIATE '{restore_sql}';
END;
"""


def _oracle_upgrade() -> None:
    op.execute(
        _oracle_replace_index_if_col_count_plsql(
            "idx_ml_from_type_weight",
            4,
            "CREATE INDEX idx_ml_from_type_weight ON memory_links (from_unit_id, link_type, weight DESC, to_unit_id)",
        )
    )
    op.execute(
        _oracle_replace_index_if_col_count_plsql(
            "idx_ml_to_type_weight",
            4,
            "CREATE INDEX idx_ml_to_type_weight ON memory_links (to_unit_id, link_type, weight DESC, from_unit_id)",
        )
    )
    for _name, ddl in _COVERING_NEW_INDEXES:
        op.execute(_oracle_create_index_if_missing_plsql(ddl))
    op.execute(_oracle_create_index_if_missing_plsql(_KB_PVEC_INDEX_DDL, ignore_missing_table=True))

    op.execute(_oracle_upgrade_text_sdata_index_plsql(_MU_TEXT_SPEC))
    op.execute(_oracle_upgrade_text_sdata_index_plsql(_KB_TEXT_SPEC))


def _oracle_downgrade() -> None:
    op.execute(_oracle_downgrade_text_sdata_index_plsql(_KB_TEXT_SPEC))
    op.execute(_oracle_downgrade_text_sdata_index_plsql(_MU_TEXT_SPEC))
    op.execute(_oracle_drop_index_if_exists_plsql(_KB_PVEC_INDEX_NAME))
    for name, _ddl in reversed(_COVERING_NEW_INDEXES):
        op.execute(_oracle_drop_index_if_exists_plsql(name))
    op.execute(
        _oracle_replace_index_if_col_count_plsql(
            "idx_ml_to_type_weight",
            3,
            "CREATE INDEX idx_ml_to_type_weight ON memory_links (to_unit_id, link_type, weight DESC)",
        )
    )
    op.execute(
        _oracle_replace_index_if_col_count_plsql(
            "idx_ml_from_type_weight",
            3,
            "CREATE INDEX idx_ml_from_type_weight ON memory_links (from_unit_id, link_type, weight DESC)",
        )
    )


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(oracle=_oracle_downgrade)
