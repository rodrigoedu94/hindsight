"""Regression tests for Oracle 26ai tags migration batching, ONLINE indexing, and JSON round-trip."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from unittest.mock import patch

import pytest
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine
from sqlalchemy.dialects import oracle

_MIGRATION_PATH = (
    Path(__file__).resolve().parent.parent
    / "hindsight_api"
    / "alembic"
    / "versions"
    / "d8e9f0a1b2c3_add_tags_indexes_documents_and_oracle_multivalue.py"
)


def _load_tags_migration():
    spec = importlib.util.spec_from_file_location("tags_multivalue_migration_regression", _MIGRATION_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _drop_tmp_table(cur, table_name: str) -> None:
    cur.execute(
        f"BEGIN EXECUTE IMMEDIATE 'DROP TABLE {table_name} PURGE'; "
        "EXCEPTION WHEN OTHERS THEN IF SQLCODE != -942 THEN RAISE; END IF; END;"
    )


def _setup_tmp_tables(conn) -> None:
    cur = conn.cursor()
    for tbl in ("tmp_lin508_docs", "tmp_lin508_mu"):
        _drop_tmp_table(cur, tbl)
    cur.execute(
        "CREATE TABLE tmp_lin508_docs ("
        "id VARCHAR2(512) NOT NULL, bank_id VARCHAR2(256) NOT NULL, "
        "tags CLOB DEFAULT '[]' NOT NULL, CONSTRAINT pk_tmp_lin508_docs PRIMARY KEY (id, bank_id))"
    )
    cur.execute(
        "CREATE TABLE tmp_lin508_mu ("
        "id RAW(16) DEFAULT SYS_GUID() NOT NULL, bank_id VARCHAR2(256) NOT NULL, "
        "tags CLOB DEFAULT '[]' NOT NULL, CONSTRAINT pk_tmp_lin508_mu PRIMARY KEY (id)) "
        "PARTITION BY LIST (bank_id) AUTOMATIC (PARTITION p_default VALUES ('__default__'))"
    )
    cur.execute("INSERT INTO tmp_lin508_docs (id, bank_id, tags) VALUES ('shared-doc', 'b1', '[\"alpha\",\"beta\"]')")
    cur.execute("INSERT INTO tmp_lin508_docs (id, bank_id, tags) VALUES ('shared-doc', 'b2', '[\"gamma\"]')")
    cur.execute("INSERT INTO tmp_lin508_docs (id, bank_id, tags) VALUES ('d2', 'b1', '[]')")
    cur.execute('INSERT INTO tmp_lin508_mu (bank_id, tags) VALUES (\'b1\', \'["alpha","beta","gamma"]\')')
    cur.execute("INSERT INTO tmp_lin508_mu (bank_id, tags) VALUES ('b2', '[\"delta\"]')")
    conn.commit()
    cur.close()


def _plsql_for_tmp_table(mod, table_name: str, *, to_json: bool) -> str:
    fn = mod._oracle_convert_tags_to_json_plsql if to_json else mod._oracle_convert_tags_to_clob_plsql
    if table_name == "tmp_lin508_docs":
        return fn("documents").replace("documents", table_name).replace("DOCUMENTS", table_name.upper())
    return fn(table_name)


def _verify_upgraded_state(cur) -> None:
    cur.execute(
        "SELECT JSON_VALUE(tags, '$.size()' RETURNING NUMBER) FROM tmp_lin508_docs WHERE id = 'shared-doc' AND bank_id = 'b1'"
    )
    assert cur.fetchone()[0] == 2
    cur.execute(
        "SELECT JSON_VALUE(tags, '$.size()' RETURNING NUMBER) FROM tmp_lin508_docs WHERE id = 'shared-doc' AND bank_id = 'b2'"
    )
    assert cur.fetchone()[0] == 1
    cur.execute("SELECT JSON_VALUE(tags, '$.size()' RETURNING NUMBER) FROM tmp_lin508_docs WHERE id = 'd2'")
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT JSON_VALUE(tags, '$.size()' RETURNING NUMBER) FROM tmp_lin508_mu WHERE bank_id = 'b1'")
    assert cur.fetchone()[0] == 3
    cur.execute("SELECT COUNT(*) FROM tmp_lin508_mu m WHERE JSON_EXISTS(m.tags, '$[*]?(@.string() == \"beta\")')")
    assert cur.fetchone()[0] == 1


def _verify_recovery_states(cur, mod) -> None:
    # 1. Partial nullable shadow (even with valid enabled trigger) rebuilds cleanly from authoritative tags
    cur.execute("ALTER TABLE tmp_lin508_docs ADD (tags_j JSON)")
    cur.execute(
        "CREATE OR REPLACE TRIGGER trg_mv_tags_tmp_lin508_docs BEFORE INSERT OR UPDATE ON tmp_lin508_docs "
        "FOR EACH ROW BEGIN IF INSERTING OR UPDATING('TAGS') THEN :NEW.tags_j := JSON(:NEW.tags); END IF; END;"
    )
    cur.execute("ALTER TRIGGER trg_mv_tags_tmp_lin508_docs DISABLE")
    cur.execute("UPDATE tmp_lin508_docs SET tags_j = JSON('[\"stale\"]') WHERE bank_id = 'b1' AND id = 'shared-doc'")
    cur.execute("ALTER TRIGGER trg_mv_tags_tmp_lin508_docs ENABLE")
    cur.connection.commit()
    cur.execute(_plsql_for_tmp_table(mod, "tmp_lin508_docs", to_json=True))
    cur.execute(
        "SELECT JSON_VALUE(tags, '$.size()' RETURNING NUMBER) FROM tmp_lin508_docs WHERE id = 'shared-doc' AND bank_id = 'b1'"
    )
    assert cur.fetchone()[0] == 2
    cur.execute(
        "SELECT JSON_VALUE(tags, '$.size()' RETURNING NUMBER) FROM tmp_lin508_docs WHERE id = 'shared-doc' AND bank_id = 'b2'"
    )
    assert cur.fetchone()[0] == 1

    # 2. Legacy DEFAULT '[]' NOT NULL shadow column crash recovery (non-empty source tags must not be lost)
    cur.execute("ALTER TABLE tmp_lin508_docs ADD (tags_c CLOB DEFAULT '[]' NOT NULL)")
    cur.connection.commit()
    cur.execute(_plsql_for_tmp_table(mod, "tmp_lin508_docs", to_json=False))
    cur.execute("SELECT DBMS_LOB.SUBSTR(tags, 4000, 1) FROM tmp_lin508_docs WHERE id = 'shared-doc' AND bank_id = 'b1'")
    assert cur.fetchone()[0] == '["alpha","beta"]'

    # 3. Post-DROP COLUMN shadow recovery restores expected DEFAULT even if NOT NULL had a wrong default
    cur.execute("ALTER TABLE tmp_lin508_mu ADD (tags_c CLOB)")
    cur.execute("ALTER TABLE tmp_lin508_mu DROP COLUMN tags")
    cur.execute("UPDATE tmp_lin508_mu SET tags_c = TO_CLOB('[\"recovered\"]') WHERE bank_id = 'b1'")
    cur.execute("UPDATE tmp_lin508_mu SET tags_c = TO_CLOB('[]') WHERE tags_c IS NULL")
    cur.execute("ALTER TABLE tmp_lin508_mu MODIFY (tags_c DEFAULT '[\"stale\"]' NOT NULL)")
    cur.connection.commit()
    cur.execute(_plsql_for_tmp_table(mod, "tmp_lin508_mu", to_json=False))
    cur.execute("INSERT INTO tmp_lin508_mu (bank_id) VALUES ('b3')")
    cur.connection.commit()
    cur.execute("SELECT DBMS_LOB.SUBSTR(tags, 4000, 1) FROM tmp_lin508_mu WHERE bank_id = 'b1'")
    assert cur.fetchone()[0] == '["recovered"]'
    cur.execute("SELECT DBMS_LOB.SUBSTR(tags, 4000, 1) FROM tmp_lin508_mu WHERE bank_id = 'b3'")
    assert cur.fetchone()[0] == "[]"
    cur.execute("SELECT nullable FROM user_tab_columns WHERE table_name = 'TMP_LIN508_MU' AND column_name = 'TAGS'")
    assert cur.fetchone()[0] == "N"

    cur.execute(
        "CREATE OR REPLACE TRIGGER trg_mv_tags_tmp_lin508_mu BEFORE INSERT ON tmp_lin508_mu FOR EACH ROW BEGIN NULL; END;"
    )
    cur.execute(_plsql_for_tmp_table(mod, "tmp_lin508_mu", to_json=False))
    cur.execute("SELECT COUNT(*) FROM user_triggers WHERE trigger_name = 'TRG_MV_TAGS_TMP_LIN508_MU'")
    assert cur.fetchone()[0] == 0

    # 4. Opposite-direction cleanup: interrupted downgrade leaves nullable tags_c; upgrade drops it so future downgrade reads updated tags
    cur.execute(_plsql_for_tmp_table(mod, "tmp_lin508_mu", to_json=True))
    cur.execute("ALTER TABLE tmp_lin508_mu ADD (tags_c CLOB)")
    cur.execute("UPDATE tmp_lin508_mu SET tags_c = TO_CLOB('[\"stale\"]') WHERE bank_id = 'b1'")
    cur.connection.commit()
    cur.execute(_plsql_for_tmp_table(mod, "tmp_lin508_mu", to_json=True))
    cur.execute("UPDATE tmp_lin508_mu SET tags = JSON('[\"fresh\"]') WHERE bank_id = 'b1'")
    cur.connection.commit()
    cur.execute(_plsql_for_tmp_table(mod, "tmp_lin508_mu", to_json=False))
    cur.execute("SELECT DBMS_LOB.SUBSTR(tags, 4000, 1) FROM tmp_lin508_mu WHERE bank_id = 'b1'")
    assert cur.fetchone()[0] == '["fresh"]'

    # 5. Ambiguous recovery: both shadows present while tags is missing must raise ORA-20001
    cur.execute(_plsql_for_tmp_table(mod, "tmp_lin508_mu", to_json=True))
    cur.execute("ALTER TABLE tmp_lin508_mu ADD (tags_j JSON, tags_c CLOB)")
    cur.execute("UPDATE tmp_lin508_mu SET tags_j = tags, tags_c = TO_CLOB('[\"stale\"]')")
    cur.execute("ALTER TABLE tmp_lin508_mu DROP COLUMN tags")
    cur.connection.commit()
    with pytest.raises(Exception, match="ORA-20001"):
        cur.execute(_plsql_for_tmp_table(mod, "tmp_lin508_mu", to_json=True))


def test_tags_migration_alembic_operations_dispatches_driver_sql_without_bind_error() -> None:
    mod = _load_tags_migration()
    executed: list[str] = []

    engine = create_engine("sqlite:///:memory:")
    with engine.connect() as conn:
        ctx = MigrationContext.configure(conn)
        ctx.dialect.name = "oracle"
        with Operations.context(ctx):
            with patch.object(conn, "exec_driver_sql", side_effect=executed.append):
                mod.upgrade()
                mod.downgrade()
    engine.dispose()

    assert len(executed) == 10
    assert any(":NEW.tags_j" in s for s in executed)
    assert any(":NEW.tags_c" in s for s in executed)


def test_tags_migration_alembic_offline_sql_mode_succeeds() -> None:
    mod = _load_tags_migration()
    buf = io.StringIO()
    ctx = MigrationContext.configure(
        dialect=oracle.dialect(),
        opts={"as_sql": True, "literal_binds": True, "output_buffer": buf},
    )
    with Operations.context(ctx):
        mod.upgrade()
        mod.downgrade()
    rendered = buf.getvalue()
    assert "CREATE MULTIVALUE INDEX idx_docs_tags_mv" in rendered
    assert "DROP INDEX idx_mu_tags_mv" in rendered
    assert ":NEW.tags_j" in rendered
    assert ":NEW.tags_c" in rendered
    assert "NULL.tags_j" not in rendered
    assert "NULL.tags_c" not in rendered


def test_tags_migration_batch_keyset_and_online_fallback_contract() -> None:
    mod = _load_tags_migration()
    docs_up = mod._oracle_convert_tags_to_json_plsql("documents")
    mu_up = mod._oracle_convert_tags_to_json_plsql("memory_units")
    assert "FORMAT JSON" not in docs_up
    assert "FORMAT JSON" not in mu_up
    assert "id > v_last_id OR (id = v_last_id AND bank_id > v_last_bank)" in docs_up
    assert "AND id > v_last_id" in mu_up
    assert "BEFORE INSERT OR UPDATE ON documents" in docs_up
    assert "UPDATE OF tags" not in docs_up
    assert "IF INSERTING OR UPDATING('TAGS') THEN" in docs_up
    assert "DROP TRIGGER trg_mv_tags_documents" in docs_up
    assert docs_up.count("DROP TRIGGER trg_mv_tags_documents") == 3
    assert "WHERE ROWID = v_rids(i) AND tags_j IS NULL;" in docs_up
    assert "IF v_tags_j_type IS NOT NULL THEN" in docs_up
    assert "IF SQLCODE != -1031" not in docs_up
    assert "DROP COLUMN tags_c" in docs_up
    assert "DROP COLUMN tags_j" in mod._oracle_convert_tags_to_clob_plsql("documents")
    assert "RAISE_APPLICATION_ERROR" in docs_up
    assert "ALTER TABLE documents MODIFY (tags_j DEFAULT" in docs_up
    assert "MODIFY (tags DEFAULT" in docs_up
    assert "NVL(v_tags_nullable, 'Y') = 'Y'" in docs_up
    assert "default_length" not in docs_up
    assert "RETURN;" not in docs_up

    idx_plsql = mod._oracle_create_index_if_missing_plsql(
        "CREATE MULTIVALUE INDEX idx_docs_tags_mv ON documents d (d.tags.string()) ONLINE",
        fallback_ddl="CREATE MULTIVALUE INDEX idx_docs_tags_mv ON documents d (d.tags.string())",
    )
    assert "ELSIF SQLCODE = -8108 THEN" in idx_plsql
    assert "ONLINE" in idx_plsql


@pytest.mark.oracle
def test_tags_migration_oracle_live_clob_to_json_size_and_downgrade(oracle_db_url: str) -> None:
    oracledb = pytest.importorskip("oracledb")
    from hindsight_api.engine.db.oracle import _oracle_connect_params

    mod = _load_tags_migration()
    with oracledb.connect(**_oracle_connect_params(oracle_db_url)) as conn:
        _setup_tmp_tables(conn)
        cur = conn.cursor()
        try:
            with patch.object(mod, "_ORACLE_BATCH_SIZE", 1):
                for tbl in ("tmp_lin508_docs", "tmp_lin508_mu"):
                    cur.execute(_plsql_for_tmp_table(mod, tbl, to_json=True))

                cur.execute(
                    mod._oracle_create_index_if_missing_plsql(
                        "CREATE MULTIVALUE INDEX idx_tmp_lin508_docs_mv ON tmp_lin508_docs d (d.tags.string()) ONLINE",
                        fallback_ddl="CREATE MULTIVALUE INDEX idx_tmp_lin508_docs_mv ON tmp_lin508_docs d (d.tags.string())",
                    )
                )
                cur.execute(
                    mod._oracle_create_index_if_missing_plsql(
                        "CREATE MULTIVALUE INDEX idx_tmp_lin508_mu_mv ON tmp_lin508_mu m (m.tags.string()) LOCAL ONLINE",
                        fallback_ddl="CREATE MULTIVALUE INDEX idx_tmp_lin508_mu_mv ON tmp_lin508_mu m (m.tags.string()) LOCAL",
                    )
                )
                _verify_upgraded_state(cur)

                cur.execute(mod._oracle_drop_index_if_exists_plsql("idx_tmp_lin508_mu_mv"))
                cur.execute(mod._oracle_drop_index_if_exists_plsql("idx_tmp_lin508_docs_mv"))
                for tbl in ("tmp_lin508_docs", "tmp_lin508_mu"):
                    cur.execute(_plsql_for_tmp_table(mod, tbl, to_json=False))

                cur.execute(
                    "SELECT DBMS_LOB.SUBSTR(tags, 4000, 1) FROM tmp_lin508_docs WHERE id = 'shared-doc' AND bank_id = 'b1'"
                )
                assert cur.fetchone()[0] == '["alpha","beta"]'
                cur.execute("SELECT DBMS_LOB.SUBSTR(tags, 4000, 1) FROM tmp_lin508_mu WHERE bank_id = 'b1'")
                assert cur.fetchone()[0] == '["alpha","beta","gamma"]'

                _verify_recovery_states(cur, mod)
        finally:
            for tbl in ("tmp_lin508_docs", "tmp_lin508_mu"):
                _drop_tmp_table(cur, tbl)
            cur.close()
