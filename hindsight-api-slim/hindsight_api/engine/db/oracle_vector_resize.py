"""Change the dimension of empty Oracle VECTOR columns, including after interrupted DDL."""

import logging
import re
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

# The baseline's historical name says HNSW, but its organization is an IVF.
_BASELINE_INDEX = ("memory_units", "IDX_MU_EMBEDDING_HNSW", "NEIGHBOR_PARTITIONS_IVF", "NO", "VALID")
_GUARD_NAMES = {
    "memory_units": re.compile(r"MEMORY_UNITS_EMBEDDING_RESIZE|HS_(?:RESIZE|REIDX)_[0-9A-F]{20}"),
    "mental_models": re.compile(r"MENTAL_MODELS_EMBEDDING_RESIZE|HS_RESIZE_[0-9A-F]{20}"),
}


def is_resize_guard(table_name: str, name: str, condition: str | None) -> bool:
    """Recognize both generations of our check without trusting a constraint name alone."""
    if (condition or "").strip() not in {"embedding IS NULL", "EMBEDDING IS NULL", '"EMBEDDING" IS NULL'}:
        return False
    return _GUARD_NAMES[table_name].fullmatch(name) is not None


def _resize_guards(cursor: Any, table_name: str) -> list[str]:
    cursor.execute(
        "SELECT constraint_name, search_condition FROM all_constraints "
        "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND table_name = UPPER(:1) "
        "AND constraint_type = 'C' AND (constraint_name = :2 OR constraint_name LIKE 'HS_RESIZE_%' "
        "OR constraint_name LIKE 'HS_REIDX_%')",
        [table_name, f"{table_name.upper()}_EMBEDDING_RESIZE"],
    )
    return [name for name, condition in cursor.fetchall() if is_resize_guard(table_name, name, condition)]


def _require_free_index_name(cursor: Any) -> None:
    name = _BASELINE_INDEX[1]
    cursor.execute(
        "SELECT table_name FROM all_indexes WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND index_name = :1",
        [name],
    )
    conflict = cursor.fetchone()
    if conflict:
        raise RuntimeError(f"Index name {name} is in use on {conflict[0]}. Resolve the conflict before resizing.")


def _finish_guard(cursor: Any, table_name: str, name: str) -> None:
    if name.startswith("HS_REIDX_") and not _has_baseline_index(cursor, table_name):
        from ...alembic.versions.o1a2b3c4d5e6_oracle_baseline import _VECTOR_INDEX

        _require_free_index_name(cursor)
        cursor.execute(_VECTOR_INDEX)
    cursor.execute(f"ALTER TABLE {table_name} DROP CONSTRAINT {name}")


def _has_baseline_index(cursor: Any, table_name: str) -> bool:
    """Refuse to drop an embedding index that the baseline DDL cannot recreate."""
    cursor.execute(
        "SELECT i.index_name, i.owner, i.table_owner, i.index_subtype, i.partitioned, i.status "
        "FROM all_indexes i JOIN all_ind_columns c "
        "ON c.index_owner = i.owner AND c.index_name = i.index_name "
        "WHERE i.table_owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND i.table_name = UPPER(:1) "
        "AND i.index_type = 'VECTOR' AND c.column_name = 'EMBEDDING'",
        [table_name],
    )
    indexes = cursor.fetchall()
    for name, owner, table_owner, subtype, partitioned, status in indexes:
        definition = (table_name, name, subtype, partitioned, status)
        if owner != table_owner or definition != _BASELINE_INDEX:
            raise RuntimeError(f"Cannot automatically rebuild vector index {owner}.{name}. Review it before resizing.")
    return bool(indexes)


def _drop_empty_oracle_embedding_column(cursor: Any, table_name: str) -> None:
    """Drop the embedding column (and its index) unless a row holds an embedding."""
    # A replica still on the old model can write up to the DROP. This
    # constraint fails if one did (ORA-02293) and refuses the rest; it goes with the column.
    # A name collision cannot prove that a previous constraint guards this column.
    guard = f"hs_resize_{uuid4().hex[:20]}"
    cursor.execute(f"ALTER TABLE {table_name} ADD CONSTRAINT {guard} CHECK (embedding IS NULL)")
    try:
        cursor.execute(f"ALTER TABLE {table_name} DROP COLUMN embedding")
    except Exception:
        try:
            cursor.execute(f"ALTER TABLE {table_name} DROP CONSTRAINT {guard}")
        except Exception:
            logger.exception("Resize guard %s remains on %s. Retry the migration.", guard, table_name)
        raise


def _declared_dimension(table_name: str, vector_info: str | None) -> str:
    declared = re.match(r"VECTOR\(\s*(\*|\d+)\s*[,)]", vector_info or "")
    if not declared:
        raise RuntimeError(f"Unrecognized VECTOR_INFO for {table_name}.embedding, refusing to replace it")
    return declared[1]


def _matches_model(cursor: Any, table_name: str, vector_info: str | None, required_dimension: int) -> bool:
    declared = _declared_dimension(table_name, vector_info)
    if declared == str(required_dimension):
        return True

    cursor.execute(
        f"SELECT VECTOR_DIMENSION_COUNT(embedding) FROM {table_name} WHERE embedding IS NOT NULL "
        "AND VECTOR_DIMENSION_COUNT(embedding) <> :1 FETCH FIRST 1 ROWS ONLY",
        [required_dimension],
    )
    stored = cursor.fetchone()
    if stored:
        raise RuntimeError(
            f"Cannot change embedding dimension from {stored[0]} to {required_dimension}: "
            f"{table_name} table contains rows with embeddings. "
            f"Use a model with {stored[0]}-dimensional embeddings or re-embed the existing data before switching."
        )
    return declared == "*"


def _migrate_oracle_embedding_dimension(cursor: Any, table_name: str, required_dimension: int) -> None:
    """Oracle counterpart of ``_migrate_table_embedding_dimension``.

    Oracle cannot MODIFY a VECTOR column (ORA-51859), so an empty one is replaced.
    """
    cursor.execute(
        "SELECT column_name, vector_info FROM all_tab_columns "
        "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND table_name = UPPER(:1)",
        [table_name],
    )
    columns = dict(cursor.fetchall())
    if not columns:
        logger.debug(f"{table_name} does not exist, skipping dimension check")
        return

    present = "EMBEDDING" in columns
    if present and _matches_model(cursor, table_name, columns["EMBEDDING"], required_dimension):
        for name in _resize_guards(cursor, table_name):
            _finish_guard(cursor, table_name, name)
        return

    rebuild_index = _prepare_replacement(cursor, table_name, column_present=present)
    _add_embedding_column(cursor, table_name, required_dimension, rebuild_index=rebuild_index)
    logger.info(f"Changed {table_name}.embedding dimension to {required_dimension}")


def _prepare_replacement(cursor: Any, table_name: str, *, column_present: bool) -> bool:
    """Leave the column absent and report whether the replacement needs the baseline index."""
    if not column_present:
        # The previous process stopped between DROP and ADD.
        if table_name == "memory_units":
            _require_free_index_name(cursor)
        return table_name == "memory_units"

    # A new model supersedes the interrupted ADD. Carry the index obligation forward
    # without unlocking or rebuilding the column that is about to be dropped.
    indexed = _has_baseline_index(cursor, table_name)
    pending = any(name.startswith("HS_REIDX_") for name in _resize_guards(cursor, table_name))
    if pending and not indexed:
        _require_free_index_name(cursor)
    _drop_empty_oracle_embedding_column(cursor, table_name)
    return indexed or pending


def _add_embedding_column(cursor: Any, table_name: str, dimension: int, *, rebuild_index: bool) -> None:
    # Commit the write guard with the new column. It records the outstanding index even
    # if the next statement never runs. A deliberately absent index has no such guard.
    guard = f"HS_REIDX_{uuid4().hex[:20].upper()}" if rebuild_index else None
    check = f" CONSTRAINT {guard} CHECK (embedding IS NULL)" if guard else ""
    cursor.execute(f"ALTER TABLE {table_name} ADD (embedding VECTOR({dimension}, FLOAT32){check})")
    if guard:
        _finish_guard(cursor, table_name, guard)


def _lock_schema(lock_cursor: Any, cursor: Any, schema: str | None) -> None:
    cursor.execute("ALTER SESSION SET DDL_LOCK_TIMEOUT = 30")
    if schema:
        safe_schema = schema.replace('"', '""')
        lock_cursor.execute(f'ALTER SESSION SET CURRENT_SCHEMA = "{safe_schema}"')
        cursor.execute(f'ALTER SESSION SET CURRENT_SCHEMA = "{safe_schema}"')
    # DDL commits, so a separate connection holds the row lock until both tables are done.
    lock_cursor.execute("SELECT version_num FROM alembic_version FOR UPDATE WAIT 30")
    if lock_cursor.fetchone() is None:
        raise RuntimeError("Cannot lock an empty alembic_version. Finish the Oracle migrations before resizing.")


def _validate_dimension(dimension: int) -> None:
    if type(dimension) is not int or not 1 <= dimension <= 65535:
        raise ValueError("Oracle FLOAT32 vectors require an integer dimension from 1 to 65535")


def ensure_oracle_embedding_dimension(
    database_url: str, required_dimension: int, schema: str | None, tables: tuple[str, ...]
) -> None:
    from .oracle import _import_oracledb, _oracle_connect_params

    _validate_dimension(required_dimension)
    oracledb, params = _import_oracledb(), _oracle_connect_params(database_url)
    with oracledb.connect(**params) as lock_conn, oracledb.connect(**params) as conn:
        cursor = conn.cursor()
        _lock_schema(lock_conn.cursor(), cursor, schema)
        for table_name in tables:
            _migrate_oracle_embedding_dimension(cursor, table_name, required_dimension)
