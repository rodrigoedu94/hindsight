"""Add Oracle Knowledge Banks tables, covering/SDATA indexes, and runtime grants.

Revision ID: e3c4d5e6f7a8
Revises: 987888d4c7fa
Create Date: 2026-11-22

Adds the 5 Knowledge Bank tables (``kb_documents``, ``kb_passages``,
``kb_passage_vectors``, ``kb_staged_passages``, ``kb_staged_passage_vectors``),
``banks.kind``, supporting B-tree/covering indexes (``idx_kb_docs_source``,
``idx_kb_docs_updated``, ``idx_kb_passages_bank``, ``idx_kb_pvec_bank_role``),
an Oracle Text ``CTXSYS.CONTEXT`` index on ``kb_passages(text)`` with
schema-isolated ``SDATA(bank_key)`` pushdown over ``SUBSTRB(bank_id, 1, 200)``,
and runtime privileges.

Oracle-only: PostgreSQL skips cleanly.
"""

from collections.abc import Sequence

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect
from hindsight_api.alembic._oracle_grants import GRANT_KB_TABLES_PLSQL

revision: str = "e3c4d5e6f7a8"
down_revision: str | Sequence[str] | None = "987888d4c7fa"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_KB_DATASTORE_PREFIX = "hs_kb_bank_ds"
_KB_SECTION_GROUP_PREFIX = "hs_kb_bank_sg"

_TABLES: tuple[str, ...] = (
    """
    CREATE TABLE kb_documents (
        bank_id VARCHAR2(256) NOT NULL,
        document_id VARCHAR2(512) NOT NULL,
        filename VARCHAR2(1024),
        content_type VARCHAR2(256),
        media_type VARCHAR2(64),
        size_bytes NUMBER(19) DEFAULT 0 NOT NULL,
        storage_key VARCHAR2(2048),
        content_hash VARCHAR2(256) NOT NULL,
        status VARCHAR2(32) DEFAULT 'pending' NOT NULL,
        error CLOB,
        passage_count NUMBER(10) DEFAULT 0 NOT NULL,
        tags CLOB DEFAULT '[]' NOT NULL,
        source_document_id VARCHAR2(512),
        content_tokens NUMBER(19) DEFAULT 0 NOT NULL,
        created_at TIMESTAMP WITH TIME ZONE DEFAULT SYSTIMESTAMP NOT NULL,
        updated_at TIMESTAMP WITH TIME ZONE DEFAULT SYSTIMESTAMP NOT NULL,
        PRIMARY KEY (bank_id, document_id),
        CONSTRAINT fk_kb_docs_bank FOREIGN KEY (bank_id) REFERENCES banks(bank_id) ON DELETE CASCADE
    )
    """.strip(),
    """
    CREATE TABLE kb_passages (
        bank_id VARCHAR2(256) NOT NULL,
        document_id VARCHAR2(512) NOT NULL,
        idx NUMBER(10) NOT NULL,
        modality VARCHAR2(64) NOT NULL,
        text CLOB,
        page NUMBER(10),
        start_ms NUMBER(10),
        end_ms NUMBER(10),
        media_key VARCHAR2(2048),
        view_of VARCHAR2(4000),
        embedding VECTOR NOT NULL,
        PRIMARY KEY (bank_id, document_id, idx),
        CONSTRAINT fk_kb_passages_doc FOREIGN KEY (bank_id, document_id)
            REFERENCES kb_documents(bank_id, document_id) ON DELETE CASCADE
    )
    """.strip(),
    """
    CREATE TABLE kb_passage_vectors (
        bank_id VARCHAR2(256) NOT NULL,
        document_id VARCHAR2(512) NOT NULL,
        idx NUMBER(10) NOT NULL,
        role VARCHAR2(64) NOT NULL,
        n NUMBER(10) NOT NULL,
        embedding VECTOR NOT NULL,
        PRIMARY KEY (bank_id, document_id, idx, role, n),
        CONSTRAINT fk_kb_pvec_passage FOREIGN KEY (bank_id, document_id, idx)
            REFERENCES kb_passages(bank_id, document_id, idx) ON DELETE CASCADE
    )
    """.strip(),
    """
    CREATE TABLE kb_staged_passages (
        bank_id VARCHAR2(256) NOT NULL,
        document_id VARCHAR2(512) NOT NULL,
        idx NUMBER(10) NOT NULL,
        modality VARCHAR2(64) NOT NULL,
        text CLOB,
        page NUMBER(10),
        start_ms NUMBER(10),
        end_ms NUMBER(10),
        media_key VARCHAR2(2048),
        view_of VARCHAR2(4000),
        embedding VECTOR NOT NULL,
        PRIMARY KEY (bank_id, document_id, idx),
        CONSTRAINT fk_kb_staged_doc FOREIGN KEY (bank_id, document_id)
            REFERENCES kb_documents(bank_id, document_id) ON DELETE CASCADE
    )
    """.strip(),
    """
    CREATE TABLE kb_staged_passage_vectors (
        bank_id VARCHAR2(256) NOT NULL,
        document_id VARCHAR2(512) NOT NULL,
        idx NUMBER(10) NOT NULL,
        role VARCHAR2(64) NOT NULL,
        n NUMBER(10) NOT NULL,
        embedding VECTOR NOT NULL,
        PRIMARY KEY (bank_id, document_id, idx, role, n),
        CONSTRAINT fk_kb_spvec_staged FOREIGN KEY (bank_id, document_id, idx)
            REFERENCES kb_staged_passages(bank_id, document_id, idx) ON DELETE CASCADE
    )
    """.strip(),
)

_INDEXES: tuple[str, ...] = (
    "CREATE INDEX idx_kb_docs_source ON kb_documents (bank_id, source_document_id)",
    "CREATE INDEX idx_kb_docs_updated ON kb_documents (bank_id, updated_at DESC)",
    "CREATE INDEX idx_kb_passages_bank ON kb_passages (bank_id)",
    "CREATE INDEX idx_kb_pvec_bank_role ON kb_passage_vectors (bank_id, role, document_id, idx)",
)

_CREATE_KB_SDATA_TEXT_INDEX_PLSQL = f"""
DECLARE
    v_owner          VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA');
    v_pref_owner     VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_USER');
    v_tag            VARCHAR2(12);
    v_ds             VARCHAR2(30);
    v_sg             VARCHAR2(30);
    v_valid_upgraded NUMBER := 0;
BEGIN
    SELECT SUBSTR(LOWER(RAWTOHEX(STANDARD_HASH(v_owner, 'SHA256'))), 1, 12)
    INTO v_tag
    FROM DUAL;

    v_ds := '{_KB_DATASTORE_PREFIX}_' || v_tag;
    v_sg := '{_KB_SECTION_GROUP_PREFIX}_' || v_tag;

    SELECT COUNT(*)
    INTO v_valid_upgraded
    FROM all_indexes
    WHERE owner = v_owner
      AND index_name = 'IDX_KB_PASSAGES_TEXT'
      AND status = 'VALID'
      AND domidx_status = 'VALID'
      AND domidx_opstatus = 'VALID'
      AND UPPER(parameters) LIKE '%' || UPPER(v_sg) || '%';

    IF v_valid_upgraded > 0 THEN
        RETURN;
    END IF;

    BEGIN
        EXECUTE IMMEDIATE 'DROP INDEX idx_kb_passages_text FORCE';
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
        'CREATE INDEX idx_kb_passages_text ON kb_passages(text) '
        || 'INDEXTYPE IS CTXSYS.CONTEXT '
        || 'PARAMETERS (''DATASTORE ' || v_pref_owner || '.' || v_ds
        || ' SECTION GROUP ' || v_pref_owner || '.' || v_sg
        || ' SYNC (ON COMMIT)'')';
END;
"""

_DROP_KB_SDATA_PREFS_PLSQL = f"""
DECLARE
    v_owner VARCHAR2(128) := SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA');
    v_tag   VARCHAR2(12);
BEGIN
    SELECT SUBSTR(LOWER(RAWTOHEX(STANDARD_HASH(v_owner, 'SHA256'))), 1, 12)
    INTO v_tag
    FROM DUAL;

    BEGIN CTX_DDL.DROP_PREFERENCE('{_KB_DATASTORE_PREFIX}_' || v_tag); EXCEPTION WHEN OTHERS THEN NULL; END;
    BEGIN CTX_DDL.DROP_SECTION_GROUP('{_KB_SECTION_GROUP_PREFIX}_' || v_tag); EXCEPTION WHEN OTHERS THEN NULL; END;
END;
"""

_GRANT_KB_TABLES_PLSQL = GRANT_KB_TABLES_PLSQL


def _oracle_exec_ignoring(sql: str, *codes: int) -> None:
    """Run one DDL statement, swallowing the given ORA- codes so a rerun is a no-op."""
    tolerated = " OR ".join(f"SQLCODE = {code}" for code in codes)
    block = (
        f"BEGIN EXECUTE IMMEDIATE :stmt; EXCEPTION WHEN OTHERS THEN IF {tolerated} THEN NULL; ELSE RAISE; END IF; END;"
    )
    op.get_bind().exec_driver_sql(block, {"stmt": sql})


def _oracle_upgrade() -> None:
    _oracle_exec_ignoring("ALTER TABLE banks ADD (kind VARCHAR2(32) DEFAULT 'memory' NOT NULL)", -1430)
    for ddl in _TABLES:
        _oracle_exec_ignoring(ddl, -955)
    for idx_sql in _INDEXES:
        _oracle_exec_ignoring(idx_sql, -955, -1408)
    op.execute(_CREATE_KB_SDATA_TEXT_INDEX_PLSQL)
    op.get_bind().exec_driver_sql(_GRANT_KB_TABLES_PLSQL)


def _oracle_downgrade() -> None:
    for tbl in (
        "kb_staged_passage_vectors",
        "kb_staged_passages",
        "kb_passage_vectors",
        "kb_passages",
        "kb_documents",
    ):
        _oracle_exec_ignoring(f"DROP TABLE {tbl} CASCADE CONSTRAINTS PURGE", -942)
    op.execute(_DROP_KB_SDATA_PREFS_PLSQL)


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)  # PG slot intentionally absent


def downgrade() -> None:
    run_for_dialect(oracle=_oracle_downgrade)
