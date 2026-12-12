"""Index documents.tags (PG GIN + Oracle 26ai MULTIVALUE) and memory_units.tags (Oracle LOCAL MULTIVALUE).

Revision ID: d8e9f0a1b2c3
Revises: c4d5e6f7a8b9
Create Date: 2026-12-11

Upstream #7408 adds the missing GIN index on ``documents.tags`` for PostgreSQL.
On Oracle AI Database 26ai, converts ``documents.tags``, ``memory_units.tags``, and
``invalidated_memory_units.tags`` from ``CLOB`` to native ``JSON`` (OSON) and creates
``MULTIVALUE`` indexes on ``documents(tags.string())`` and ``LOCAL`` on
``memory_units(tags.string())`` (0.12 MB / 0.56 MB measured at 2k / 15k rows;
-85.9% to -98.6% tag filter latency with 100% result parity).
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import context, op
from sqlalchemy import text

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "d8e9f0a1b2c3"
down_revision: str | Sequence[str] | None = "c4d5e6f7a8b9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_PG_INDEX_NAME = "idx_documents_tags"
_ORACLE_TAG_TABLES: tuple[str, ...] = ("documents", "memory_units", "invalidated_memory_units")


def _get_schema_prefix() -> str:
    schema = context.config.get_main_option("target_schema")
    return f'"{schema}".' if schema else ""


def _oracle_convert_tags_to_json_plsql(table_name: str) -> str:
    upper = table_name.upper()
    return f"""
DECLARE
    v_owner       VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA');
    v_tags_type   VARCHAR2(128);
    v_tags_j_type VARCHAR2(128);
    v_tags_c_type VARCHAR2(128);
BEGIN
    SELECT MAX(CASE WHEN column_name = 'TAGS' THEN data_type END),
           MAX(CASE WHEN column_name = 'TAGS_J' THEN data_type END),
           MAX(CASE WHEN column_name = 'TAGS_C' THEN data_type END)
    INTO v_tags_type, v_tags_j_type, v_tags_c_type
    FROM all_tab_columns
    WHERE owner = v_owner
      AND table_name = '{upper}'
      AND column_name IN ('TAGS', 'TAGS_J', 'TAGS_C');

    -- Recover if an earlier run committed DROP COLUMN tags before RENAME COLUMN tags_j/tags_c.
    IF v_tags_type IS NULL THEN
        IF v_tags_j_type = 'JSON' THEN
            EXECUTE IMMEDIATE 'ALTER TABLE {table_name} RENAME COLUMN tags_j TO tags';
            RETURN;
        ELSIF v_tags_c_type IS NOT NULL THEN
            EXECUTE IMMEDIATE 'ALTER TABLE {table_name} RENAME COLUMN tags_c TO tags';
            v_tags_type := v_tags_c_type;
        ELSE
            RETURN;
        END IF;
    END IF;

    IF v_tags_type != 'JSON' THEN
        IF v_tags_j_type IS NULL THEN
            BEGIN
                EXECUTE IMMEDIATE 'ALTER TABLE {table_name} ADD (tags_j JSON DEFAULT JSON(''[]'') NOT NULL)';
            EXCEPTION
                WHEN OTHERS THEN
                    IF SQLCODE != -1430 THEN RAISE; END IF;
            END;
        END IF;
        EXECUTE IMMEDIATE 'UPDATE {table_name} SET tags_j = CASE WHEN tags IS NOT NULL AND DBMS_LOB.GETLENGTH(tags) > 0 AND tags IS JSON THEN JSON(tags) ELSE JSON(''[]'') END';
        EXECUTE IMMEDIATE 'ALTER TABLE {table_name} DROP COLUMN tags';
        EXECUTE IMMEDIATE 'ALTER TABLE {table_name} RENAME COLUMN tags_j TO tags';
    END IF;
END;
"""


def _oracle_convert_tags_to_clob_plsql(table_name: str) -> str:
    upper = table_name.upper()
    return f"""
DECLARE
    v_owner       VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA');
    v_tags_type   VARCHAR2(128);
    v_tags_j_type VARCHAR2(128);
    v_tags_c_type VARCHAR2(128);
BEGIN
    SELECT MAX(CASE WHEN column_name = 'TAGS' THEN data_type END),
           MAX(CASE WHEN column_name = 'TAGS_J' THEN data_type END),
           MAX(CASE WHEN column_name = 'TAGS_C' THEN data_type END)
    INTO v_tags_type, v_tags_j_type, v_tags_c_type
    FROM all_tab_columns
    WHERE owner = v_owner
      AND table_name = '{upper}'
      AND column_name IN ('TAGS', 'TAGS_J', 'TAGS_C');

    -- Recover if an earlier run committed DROP COLUMN tags before RENAME COLUMN tags_c/tags_j.
    IF v_tags_type IS NULL THEN
        IF v_tags_c_type IS NOT NULL THEN
            EXECUTE IMMEDIATE 'ALTER TABLE {table_name} RENAME COLUMN tags_c TO tags';
            RETURN;
        ELSIF v_tags_j_type = 'JSON' THEN
            EXECUTE IMMEDIATE 'ALTER TABLE {table_name} RENAME COLUMN tags_j TO tags';
            v_tags_type := v_tags_j_type;
        ELSE
            RETURN;
        END IF;
    END IF;

    IF v_tags_type = 'JSON' THEN
        IF v_tags_c_type IS NULL THEN
            BEGIN
                EXECUTE IMMEDIATE 'ALTER TABLE {table_name} ADD (tags_c CLOB DEFAULT ''[]'' NOT NULL)';
            EXCEPTION
                WHEN OTHERS THEN
                    IF SQLCODE != -1430 THEN RAISE; END IF;
            END;
        END IF;
        EXECUTE IMMEDIATE 'UPDATE {table_name} SET tags_c = COALESCE(JSON_SERIALIZE(tags RETURNING CLOB), TO_CLOB(''[]''))';
        EXECUTE IMMEDIATE 'ALTER TABLE {table_name} DROP COLUMN tags';
        EXECUTE IMMEDIATE 'ALTER TABLE {table_name} RENAME COLUMN tags_c TO tags';
    END IF;
END;
"""


def _oracle_create_index_if_missing_plsql(ddl: str) -> str:
    escaped = ddl.replace("'", "''")
    return f"""
BEGIN
    EXECUTE IMMEDIATE '{escaped}';
EXCEPTION
    WHEN OTHERS THEN
        IF SQLCODE != -955 THEN RAISE; END IF;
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


def _pg_upgrade() -> None:
    bind = op.get_bind()
    target_schema = context.config.get_main_option("target_schema") or None
    schema = _get_schema_prefix()
    with op.get_context().autocommit_block():
        leftover_invalid = bind.execute(
            text(
                "SELECT NOT i.indisvalid "
                "FROM pg_class c "
                "JOIN pg_index i ON c.oid = i.indexrelid "
                "JOIN pg_namespace n ON c.relnamespace = n.oid "
                "WHERE c.relname = :index_name "
                "  AND n.nspname = COALESCE(:target_schema, current_schema())"
            ),
            {"index_name": _PG_INDEX_NAME, "target_schema": target_schema},
        ).scalar()
        if leftover_invalid:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {schema}{_PG_INDEX_NAME}")
        op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_PG_INDEX_NAME} ON {schema}documents USING gin (tags)")


def _pg_downgrade() -> None:
    schema = _get_schema_prefix()
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {schema}{_PG_INDEX_NAME}")


def _oracle_upgrade() -> None:
    for table_name in _ORACLE_TAG_TABLES:
        op.execute(_oracle_convert_tags_to_json_plsql(table_name))
    op.execute(
        _oracle_create_index_if_missing_plsql(
            "CREATE MULTIVALUE INDEX idx_docs_tags_mv ON documents d (d.tags.string())"
        )
    )
    op.execute(
        _oracle_create_index_if_missing_plsql(
            "CREATE MULTIVALUE INDEX idx_mu_tags_mv ON memory_units m (m.tags.string()) LOCAL"
        )
    )


def _oracle_downgrade() -> None:
    op.execute(_oracle_drop_index_if_exists_plsql("idx_mu_tags_mv"))
    op.execute(_oracle_drop_index_if_exists_plsql("idx_docs_tags_mv"))
    for table_name in _ORACLE_TAG_TABLES:
        op.execute(_oracle_convert_tags_to_clob_plsql(table_name))


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=_oracle_downgrade)
