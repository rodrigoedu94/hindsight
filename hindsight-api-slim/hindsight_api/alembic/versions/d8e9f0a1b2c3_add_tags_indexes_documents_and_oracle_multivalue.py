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
_ORACLE_BATCH_SIZE = 5000

# Oracle's SQL/JSON constructor JSON(expr) parses CLOB/VARCHAR2 text natively into OSON;
# passing FORMAT JSON inside JSON(...) is invalid syntax (ORA-00907 on Oracle 26ai).
_ORACLE_CLOB_TO_JSON_EXPR = (
    "CASE WHEN tags IS NOT NULL AND DBMS_LOB.GETLENGTH(tags) > 0 AND tags IS JSON THEN JSON(tags) ELSE JSON('[]') END"
)
_ORACLE_JSON_TO_CLOB_EXPR = "COALESCE(JSON_SERIALIZE(tags RETURNING CLOB), TO_CLOB('[]'))"
_ORACLE_CLOB_TO_JSON_TRIGGER_EXPR = (
    "CASE WHEN :NEW.tags IS NOT NULL AND DBMS_LOB.GETLENGTH(:NEW.tags) > 0 AND :NEW.tags IS JSON "
    "THEN JSON(:NEW.tags) ELSE JSON('[]') END"
)
_ORACLE_JSON_TO_CLOB_TRIGGER_EXPR = "COALESCE(JSON_SERIALIZE(:NEW.tags RETURNING CLOB), TO_CLOB('[]'))"


def _get_schema_prefix() -> str:
    schema = context.config.get_main_option("target_schema")
    return f'"{schema}".' if schema else ""


def _oracle_drain_null_target_plsql(table_name: str, target_col: str, convert_expr: str) -> str:
    return f"""
DECLARE
    TYPE t_rid IS TABLE OF ROWID;
    v_rids t_rid;
BEGIN
    LOOP
        SELECT ROWID BULK COLLECT INTO v_rids
        FROM {table_name}
        WHERE {target_col} IS NULL
          AND ROWNUM <= {_ORACLE_BATCH_SIZE};
        EXIT WHEN v_rids.COUNT = 0;
        FORALL i IN 1 .. v_rids.COUNT
            UPDATE {table_name} SET {target_col} = {convert_expr} WHERE ROWID = v_rids(i) AND {target_col} IS NULL;
        COMMIT;
    END LOOP;
END;
""".strip()


def _oracle_keyset_batch_plsql(table_name: str, target_col: str, convert_expr: str) -> str:
    if table_name == "documents":
        key_decls = (
            "    TYPE t_id   IS TABLE OF VARCHAR2(512);\n"
            "    TYPE t_bank IS TABLE OF VARCHAR2(256);\n"
            "    v_ids       t_id;\n"
            "    v_banks     t_bank;\n"
            "    v_last_id   VARCHAR2(512);\n"
            "    v_last_bank VARCHAR2(256);"
        )
        key_cols = "id, bank_id"
        into_vars = "v_rids, v_ids, v_banks"
        after_pred = "(id > v_last_id OR (id = v_last_id AND bank_id > v_last_bank))"
        advance_cursor = "        v_last_id := v_ids(v_rids.COUNT);\n        v_last_bank := v_banks(v_rids.COUNT);"
    else:
        key_decls = "    TYPE t_id IS TABLE OF RAW(16);\n    v_ids     t_id;\n    v_last_id RAW(16);"
        key_cols = "id"
        into_vars = "v_rids, v_ids"
        after_pred = "id > v_last_id"
        advance_cursor = "        v_last_id := v_ids(v_rids.COUNT);"

    drain = _oracle_drain_null_target_plsql(table_name, target_col, convert_expr)
    return f"""
DECLARE
    TYPE t_rid IS TABLE OF ROWID;
    v_rids t_rid;
{key_decls}
    v_has BOOLEAN := FALSE;
BEGIN
    LOOP
        IF NOT v_has THEN
            SELECT rid, {key_cols} BULK COLLECT INTO {into_vars}
            FROM (
                SELECT ROWID AS rid, {key_cols}
                FROM {table_name}
                WHERE {target_col} IS NULL
                ORDER BY {key_cols}
            )
            WHERE ROWNUM <= {_ORACLE_BATCH_SIZE};
        ELSE
            SELECT rid, {key_cols} BULK COLLECT INTO {into_vars}
            FROM (
                SELECT ROWID AS rid, {key_cols}
                FROM {table_name}
                WHERE {target_col} IS NULL
                  AND {after_pred}
                ORDER BY {key_cols}
            )
            WHERE ROWNUM <= {_ORACLE_BATCH_SIZE};
        END IF;
        EXIT WHEN v_rids.COUNT = 0;
        FORALL i IN 1 .. v_rids.COUNT
            UPDATE {table_name} SET {target_col} = {convert_expr} WHERE ROWID = v_rids(i) AND {target_col} IS NULL;
        COMMIT;
{advance_cursor}
        v_has := TRUE;
        EXIT WHEN v_rids.COUNT < {_ORACLE_BATCH_SIZE};
    END LOOP;
    {drain}
END;
""".strip()


def _oracle_enforce_not_null_plsql(table_name: str, col_name: str, default_expr: str, fill_expr: str) -> str:
    drain = _oracle_drain_null_target_plsql(table_name, col_name, fill_expr)
    return f"""
        EXECUTE IMMEDIATE q'!ALTER TABLE {table_name} MODIFY ({col_name} DEFAULT {default_expr})!';
        FOR v_try IN 1 .. 3 LOOP
            BEGIN
                EXECUTE IMMEDIATE 'ALTER TABLE {table_name} MODIFY ({col_name} NOT NULL)';
                EXIT;
            EXCEPTION
                WHEN OTHERS THEN
                    IF SQLCODE = -1442 THEN
                        EXIT;
                    ELSIF SQLCODE = -2296 AND v_try < 3 THEN
                        EXECUTE IMMEDIATE q'!{drain}!';
                    ELSE
                        RAISE;
                    END IF;
            END;
        END LOOP;
""".strip("\n")


def _oracle_convert_tags_column_plsql(
    table_name: str,
    *,
    to_json: bool,
) -> str:
    upper = table_name.upper()
    if to_json:
        target_col, target_type, default_expr = "tags_j", "JSON", "JSON('[]')"
        other_col, convert_expr = "tags_c", _ORACLE_CLOB_TO_JSON_EXPR
        trigger_expr = _ORACLE_CLOB_TO_JSON_TRIGGER_EXPR
        needs_convert = "v_tags_type != 'JSON'"
        target_ready = "v_tags_j_type = 'JSON'"
        other_ready = "v_tags_c_type IS NOT NULL"
        target_type_var, other_type_var = "v_tags_j_type", "v_tags_c_type"
    else:
        target_col, target_type, default_expr = "tags_c", "CLOB", "'[]'"
        other_col, convert_expr = "tags_j", _ORACLE_JSON_TO_CLOB_EXPR
        trigger_expr = _ORACLE_JSON_TO_CLOB_TRIGGER_EXPR
        needs_convert = "v_tags_type = 'JSON'"
        target_ready = "v_tags_c_type IS NOT NULL"
        other_ready = "v_tags_j_type = 'JSON'"
        target_type_var, other_type_var = "v_tags_c_type", "v_tags_j_type"

    target_col_upper = target_col.upper()
    trg_name = f"trg_mv_tags_{table_name[:18]}"
    drop_trigger_block = (
        f"BEGIN\n"
        f"        EXECUTE IMMEDIATE 'DROP TRIGGER {trg_name}';\n"
        f"    EXCEPTION\n"
        f"        WHEN OTHERS THEN\n"
        f"            IF SQLCODE != -4080 THEN RAISE; END IF;\n"
        f"    END;"
    )
    # Oracle raises ORA-25006 if a CLOB column appears in `UPDATE OF col`; check UPDATING('TAGS') in body.
    trigger_ddl = (
        f"CREATE OR REPLACE TRIGGER {trg_name} "
        f"BEFORE INSERT OR UPDATE ON {table_name} "
        f"FOR EACH ROW BEGIN IF INSERTING OR UPDATING('TAGS') THEN :NEW.{target_col} := {trigger_expr}; END IF; END;"
    )
    batch_plsql = _oracle_keyset_batch_plsql(table_name, target_col, convert_expr)
    enforce_target = _oracle_enforce_not_null_plsql(table_name, target_col, default_expr, convert_expr)
    enforce_recovered_target = _oracle_enforce_not_null_plsql(table_name, target_col, default_expr, default_expr)
    enforce_recovered_tags = _oracle_enforce_not_null_plsql(table_name, "tags", default_expr, default_expr)

    return f"""
DECLARE
    v_owner           VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA');
    v_tags_type       VARCHAR2(128);
    v_tags_j_type     VARCHAR2(128);
    v_tags_c_type     VARCHAR2(128);
    v_tags_nullable   VARCHAR2(1);
    v_target_nullable VARCHAR2(1);
BEGIN
    SELECT MAX(CASE WHEN column_name = 'TAGS' THEN data_type END),
           MAX(CASE WHEN column_name = 'TAGS_J' THEN data_type END),
           MAX(CASE WHEN column_name = 'TAGS_C' THEN data_type END),
           MAX(CASE WHEN column_name = 'TAGS' THEN nullable END),
           MAX(CASE WHEN column_name = '{target_col_upper}' THEN nullable END)
    INTO v_tags_type, v_tags_j_type, v_tags_c_type, v_tags_nullable, v_target_nullable
    FROM all_tab_columns
    WHERE owner = v_owner
      AND table_name = '{upper}'
      AND column_name IN ('TAGS', 'TAGS_J', 'TAGS_C');

    -- Recover if an earlier run committed DROP COLUMN tags before RENAME COLUMN tags_j/tags_c.
    IF v_tags_type IS NULL THEN
        IF v_tags_j_type IS NOT NULL AND v_tags_c_type IS NOT NULL THEN
            RAISE_APPLICATION_ERROR(
                -20001,
                'Ambiguous tags recovery on {table_name}: both tags_j and tags_c exist while tags is missing'
            );
        ELSIF {target_ready} THEN
            IF v_target_nullable = 'Y' THEN
                {enforce_recovered_target}
            ELSE
                EXECUTE IMMEDIATE q'!ALTER TABLE {table_name} MODIFY ({target_col} DEFAULT {default_expr})!';
            END IF;
            EXECUTE IMMEDIATE 'ALTER TABLE {table_name} RENAME COLUMN {target_col} TO tags';
            v_tags_type := {target_type_var};
            v_tags_nullable := 'N';
        ELSIF {other_ready} THEN
            EXECUTE IMMEDIATE 'ALTER TABLE {table_name} RENAME COLUMN {other_col} TO tags';
            v_tags_type := {other_type_var};
            {other_type_var} := NULL;
        END IF;
    END IF;

    IF {needs_convert} THEN
        -- Always rebuild an existing shadow column so interrupted or out-of-sync retries cannot promote stale values.
        IF {target_type_var} IS NOT NULL THEN
            {drop_trigger_block}
            EXECUTE IMMEDIATE 'ALTER TABLE {table_name} DROP COLUMN {target_col}';
            {target_type_var} := NULL;
        END IF;
        BEGIN
            EXECUTE IMMEDIATE 'ALTER TABLE {table_name} ADD ({target_col} {target_type})';
        EXCEPTION
            WHEN OTHERS THEN
                IF SQLCODE != -1430 THEN RAISE; END IF;
        END;
        BEGIN
            EXECUTE IMMEDIATE q'!{trigger_ddl}!';
        EXCEPTION
            WHEN OTHERS THEN
                {drop_trigger_block}
                RAISE;
        END;
        EXECUTE IMMEDIATE q'!{batch_plsql}!';
        {enforce_target}
        -- Keep sync trigger in place until after DROP/RENAME so concurrent writes never silently lose tags.
        EXECUTE IMMEDIATE 'ALTER TABLE {table_name} DROP COLUMN tags';
        EXECUTE IMMEDIATE 'ALTER TABLE {table_name} RENAME COLUMN {target_col} TO tags';
        v_tags_nullable := 'N';
    ELSIF v_tags_type IS NOT NULL THEN
        IF NVL(v_tags_nullable, 'Y') = 'Y' THEN
            {enforce_recovered_tags}
        ELSE
            EXECUTE IMMEDIATE q'!ALTER TABLE {table_name} MODIFY (tags DEFAULT {default_expr})!';
        END IF;
    END IF;

    {drop_trigger_block}
    IF {other_ready} THEN
        BEGIN
            EXECUTE IMMEDIATE 'ALTER TABLE {table_name} DROP COLUMN {other_col}';
        EXCEPTION
            WHEN OTHERS THEN
                IF SQLCODE != -904 THEN RAISE; END IF;
        END;
    END IF;
END;
"""


def _oracle_convert_tags_to_json_plsql(table_name: str) -> str:
    return _oracle_convert_tags_column_plsql(table_name, to_json=True)


def _oracle_convert_tags_to_clob_plsql(table_name: str) -> str:
    return _oracle_convert_tags_column_plsql(table_name, to_json=False)


def _oracle_create_index_if_missing_plsql(ddl: str, *, fallback_ddl: str | None = None) -> str:
    escaped = ddl.replace("'", "''")
    if fallback_ddl is None:
        return f"""
BEGIN
    EXECUTE IMMEDIATE '{escaped}';
EXCEPTION
    WHEN OTHERS THEN
        IF SQLCODE != -955 THEN RAISE; END IF;
END;
"""
    escaped_fallback = fallback_ddl.replace("'", "''")
    return f"""
BEGIN
    EXECUTE IMMEDIATE '{escaped}';
EXCEPTION
    WHEN OTHERS THEN
        IF SQLCODE = -955 THEN
            NULL;
        ELSIF SQLCODE = -8108 THEN
            BEGIN
                EXECUTE IMMEDIATE '{escaped_fallback}';
            EXCEPTION
                WHEN OTHERS THEN
                    IF SQLCODE != -955 THEN RAISE; END IF;
            END;
        ELSE
            RAISE;
        END IF;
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


def _exec_oracle_sql(sql: str) -> None:
    ctx = op.get_context()
    if ctx.as_sql:
        sep = getattr(ctx.impl, "batch_separator", "/") or "/"
        ctx.impl.static_output(f"{sql.strip()}\n{sep}")
    else:
        op.get_bind().exec_driver_sql(sql)


def _oracle_upgrade() -> None:
    for table_name in _ORACLE_TAG_TABLES:
        _exec_oracle_sql(_oracle_convert_tags_to_json_plsql(table_name))
    _exec_oracle_sql(
        _oracle_create_index_if_missing_plsql(
            "CREATE MULTIVALUE INDEX idx_docs_tags_mv ON documents d (d.tags.string()) ONLINE",
            fallback_ddl="CREATE MULTIVALUE INDEX idx_docs_tags_mv ON documents d (d.tags.string())",
        )
    )
    _exec_oracle_sql(
        _oracle_create_index_if_missing_plsql(
            "CREATE MULTIVALUE INDEX idx_mu_tags_mv ON memory_units m (m.tags.string()) LOCAL ONLINE",
            fallback_ddl="CREATE MULTIVALUE INDEX idx_mu_tags_mv ON memory_units m (m.tags.string()) LOCAL",
        )
    )


def _oracle_downgrade() -> None:
    _exec_oracle_sql(_oracle_drop_index_if_exists_plsql("idx_mu_tags_mv"))
    _exec_oracle_sql(_oracle_drop_index_if_exists_plsql("idx_docs_tags_mv"))
    for table_name in _ORACLE_TAG_TABLES:
        _exec_oracle_sql(_oracle_convert_tags_to_clob_plsql(table_name))


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=_oracle_downgrade)
