"""Oracle AI Database 26ai migration and vector-dimension reconciliation plugin.

Isolated from :mod:`hindsight_api.migrations` so upstream PostgreSQL migration
changes merge cleanly without touching Oracle-specific DDL or catalog logic.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


_ORACLE_VECTOR_INFO_RE = re.compile(r"VECTOR\(\s*(\*|\d+)", re.IGNORECASE)
_ORACLE_VECTOR_INDEX_TARGET_ACCURACY = 95
_ORACLE_VECTOR_INDEX_LOCAL_IVF_NEIGHBOR_PARTITIONS = 4
_ORACLE_VECTOR_INDEX_ORGANIZATIONS = {
    "NEIGHBOR_PARTITIONS_IVF": "NEIGHBOR PARTITIONS",
    "INMEMORY_NEIGHBOR_GRAPH_HNSW": "INMEMORY NEIGHBOR GRAPH",
}
_ORACLE_VECTOR_INDEX_DISTANCES = {
    "EUCLIDEAN",
    "EUCLIDEAN_SQUARED",
    "L2_SQUARED",
    "COSINE",
    "DOT",
    "MANHATTAN",
    "HAMMING",
}
_ORACLE_PENDING_INDEXES_MARKER = "hindsight:pending-vector-indexes:"
_ORACLE_RECONCILE_ATTEMPTS = 3
_ORACLE_COLUMN_COMMENT_MAX_BYTES = 4000

_VECTOR_INDEX_CATALOG_QUERIES: tuple[tuple[str, bool], ...] = (
    (
        "SELECT distance_metric, accuracy FROM all_vector_indexes "
        "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
        "AND index_name = :index_name AND target_table = :table_name",
        True,
    ),
    (
        "SELECT distance_type, default_accuracy FROM v$vector_index "
        "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND index_name = :index_name",
        False,
    ),
    (
        "SELECT JSON_VALUE(idx_params, '$.distance'), JSON_VALUE(idx_params, '$.accuracy' RETURNING NUMBER) "
        "FROM vecsys.vector$index WHERE idx_name = :index_name AND idx_base_table_objn = "
        "(SELECT object_id FROM all_objects WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
        "AND object_name = :table_name AND object_type = 'TABLE')",
        True,
    ),
)


@dataclass(frozen=True, slots=True)
class OracleSchemaMigrationSpec:
    """Callbacks and options for running multi-schema Oracle migrations."""

    run_migrations_fn: Callable[..., None]
    ensure_embedding_dimension_fn: Callable[..., None]
    embedding_dimension: int | None = None
    migration_database_url: str | None = None
    store_owned_memories: bool = False


@dataclass
class _OraclePendingIndexesPayload:
    ddl: list[str]
    comment: str = ""

    def to_json(self) -> str:
        return json.dumps({"ddl": self.ddl, **({"comment": self.comment} if self.comment else {})})

    @classmethod
    def from_json(cls, raw: str) -> _OraclePendingIndexesPayload:
        """Parse a marker back; markers written before the comment field existed are a bare DDL list."""
        payload = json.loads(raw)
        if isinstance(payload, dict):
            return cls(ddl=list(payload["ddl"]), comment=payload.get("comment") or "")
        return cls(ddl=list(payload))


@dataclass(frozen=True)
class _OracleEmbeddingColumns:
    vector_info: str | None
    has_legacy: bool
    pending_index_ddl: list[str]
    prior_comment: str


@dataclass(frozen=True)
class _OracleVectorIndexParams:
    distance: str
    accuracy: int


def _normalize_oracle_user(raw: str) -> str:
    if len(raw) < 2:
        return raw.upper()
    if raw[0] == '"' and raw[-1] == '"':
        return raw[1:-1]
    return raw.upper()


def validate_oracle_migration_schema(
    dsn: str, effective_schema: str | None, migration_database_url: str | None
) -> None:
    """Require explicit schema when ``migration_database_url`` connects as a different user."""
    if effective_schema is not None:
        return
    if not migration_database_url:
        return
    from .oracle import _oracle_connect_params

    dsn_user = _normalize_oracle_user(_oracle_connect_params(dsn).get("user", ""))
    mig_user = _normalize_oracle_user(_oracle_connect_params(migration_database_url).get("user", ""))
    if not dsn_user or not mig_user:
        return
    if dsn_user != mig_user:
        raise ValueError(
            "HINDSIGHT_API_DATABASE_SCHEMA must be set explicitly on Oracle when "
            "HINDSIGHT_API_MIGRATION_DATABASE_URL uses a different user than HINDSIGHT_API_DATABASE_URL"
        )


def _parse_pending_marker(cursor: Any, table_name: str) -> tuple[list[str], str]:
    for (comment,) in cursor.fetchall():
        if not comment or not comment.startswith(_ORACLE_PENDING_INDEXES_MARKER):
            continue
        try:
            payload = _OraclePendingIndexesPayload.from_json(comment[len(_ORACLE_PENDING_INDEXES_MARKER) :])
            return payload.ddl, payload.comment
        except (ValueError, KeyError, TypeError) as exc:
            logger.warning(f"Ignoring unparseable pending-index marker on {table_name}: {exc}")
    return [], ""


def _oracle_embedding_columns(cursor: Any, table_name: str) -> _OracleEmbeddingColumns:
    cursor.execute(
        "SELECT column_name, vector_info FROM all_tab_columns "
        "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
        "AND table_name = :table_name AND column_name IN ('EMBEDDING', 'EMBEDDING_LEGACY')",
        {"table_name": table_name},
    )
    rows = cursor.fetchall()
    cursor.execute(
        "SELECT comments FROM all_col_comments "
        "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
        "AND table_name = :table_name AND column_name IN ('EMBEDDING', 'EMBEDDING_LEGACY')",
        {"table_name": table_name},
    )
    pending_index_ddl, prior_comment = _parse_pending_marker(cursor, table_name)
    return _OracleEmbeddingColumns(
        vector_info=next((info for name, info in rows if name == "EMBEDDING"), None),
        has_legacy=any(name == "EMBEDDING_LEGACY" for name, _ in rows),
        pending_index_ddl=pending_index_ddl,
        prior_comment=prior_comment,
    )


def _set_oracle_column_comment(cursor: Any, table_name: str, column: str, comment: str) -> None:
    cursor.execute(f"COMMENT ON COLUMN {table_name}.{column} IS '{comment.replace(chr(39), chr(39) * 2)}'")


def _build_pending_marker_comment(table_name: str, index_ddl: list[str], prior_comment: str) -> str:
    if not index_ddl:
        return ""
    comment = _ORACLE_PENDING_INDEXES_MARKER + _OraclePendingIndexesPayload(index_ddl).to_json()
    if len(comment.encode()) > _ORACLE_COLUMN_COMMENT_MAX_BYTES:
        raise RuntimeError(
            f"Too many vector indexes on {table_name}.embedding to record in the pending-index marker "
            f"({len(comment.encode())} bytes > {_ORACLE_COLUMN_COMMENT_MAX_BYTES})"
        )
    if not prior_comment:
        return comment
    with_comment = _ORACLE_PENDING_INDEXES_MARKER + _OraclePendingIndexesPayload(index_ddl, prior_comment).to_json()
    if len(with_comment.encode()) <= _ORACLE_COLUMN_COMMENT_MAX_BYTES:
        return with_comment
    logger.warning(
        f"Column comment on {table_name}.embedding is too long to ride inside the pending-index "
        "marker; an interrupted resize will not restore it"
    )
    return comment


def _set_oracle_pending_indexes(cursor: Any, table_name: str, index_ddl: list[str], prior_comment: str = "") -> None:
    """Record (or, with an empty list, clear) the vector-index DDL still owed on ``table_name``.

    The marker replaces the column's own comment, so the prior one rides inside the payload;
    a run resumed after an interruption puts it back once the indexes are rebuilt.
    """
    comment = _build_pending_marker_comment(table_name, index_ddl, prior_comment)
    _set_oracle_column_comment(cursor, table_name, "embedding", comment)


def _oracle_column_comment(cursor: Any, table_name: str, column: str) -> str:
    """The comment currently recorded on ``table_name.column`` ("" when unset)."""
    cursor.execute(
        "SELECT comments FROM all_col_comments "
        "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
        "AND table_name = :table_name AND column_name = :column_name",
        {"table_name": table_name, "column_name": column.upper()},
    )
    row = cursor.fetchone()
    return str(row[0]) if row and row[0] else ""


def _restore_legacy_column_comment(cursor: Any, table_name: str) -> None:
    legacy_comment = _oracle_column_comment(cursor, table_name, "embedding_legacy")
    if not legacy_comment or legacy_comment.startswith(_ORACLE_PENDING_INDEXES_MARKER):
        return
    if _oracle_column_comment(cursor, table_name, "embedding"):
        return
    _set_oracle_column_comment(cursor, table_name, "embedding", legacy_comment)


def _drop_oracle_embedding_legacy(cursor: Any, table_name: str) -> None:
    """Drop ``embedding_legacy`` once it provably holds no row."""
    cursor.execute(f"SELECT 1 FROM {table_name} WHERE embedding_legacy IS NOT NULL FETCH FIRST 1 ROWS ONLY")
    if cursor.fetchone() is not None:
        raise RuntimeError(
            f"Cannot drop {table_name}.embedding_legacy: it holds a row written while the resize "
            "was in flight. Delete the row (or re-embed it into embedding with the configured "
            "model), then restart to finish the resize."
        )
    _restore_legacy_column_comment(cursor, table_name)
    cursor.execute(f"ALTER TABLE {table_name} DROP COLUMN embedding_legacy")


def _create_oracle_vector_index(cursor: Any, ddl: str) -> None:
    try:
        cursor.execute(ddl)
    except Exception as e:
        # ORA-00955: a concurrent worker (or the interrupted run) already created it.
        if "ORA-00955" not in str(e):
            raise


def _rebuild_pending_oracle_indexes(
    cursor: Any, table_name: str, index_ddl: list[str], prior_comment: str = ""
) -> None:
    for ddl in index_ddl:
        _create_oracle_vector_index(cursor, ddl)
    _set_oracle_column_comment(cursor, table_name, "embedding", prior_comment)
    logger.warning(f"Rebuilt {len(index_ddl)} vector index(es) an interrupted resize left on {table_name}")


def _query_catalog_row(cursor: Any, sql: str, binds: dict[str, str]) -> Any | None:
    try:
        cursor.execute(sql, binds)
        return cursor.fetchone()
    except Exception:
        return None


def _parse_vector_index_row(row: Any) -> tuple[_OracleVectorIndexParams | None, str | None]:
    distance = str(row[0]).upper() if row[0] is not None else None
    if distance not in _ORACLE_VECTOR_INDEX_DISTANCES:
        return None, distance or str(row[0])
    try:
        accuracy = int(row[1])
    except (TypeError, ValueError):
        accuracy = 0
    bounded = accuracy if 1 <= accuracy <= 100 else _ORACLE_VECTOR_INDEX_TARGET_ACCURACY
    return _OracleVectorIndexParams(distance, bounded), None


def _log_vector_index_fallback(table_name: str, index_name: str, unrecognized_distance: str | None) -> None:
    if unrecognized_distance is None:
        logger.warning(
            f"No vector-index catalog could read {index_name} on {table_name}; "
            "the resize will rebuild it with the baseline defaults (COSINE, TARGET ACCURACY 95). "
            "If it was created with a custom DISTANCE or TARGET ACCURACY, grant the migration "
            "user read access to ALL_VECTOR_INDEXES / V$VECTOR_INDEX and restart."
        )
        return
    logger.warning(
        f"{index_name} on {table_name} reports distance metric {unrecognized_distance!r}, "
        "which this migration does not recognize; the resize will rebuild it with the "
        "baseline defaults (COSINE, TARGET ACCURACY 95). If it was created with a custom "
        "DISTANCE or TARGET ACCURACY, restore them after the resize."
    )


def _oracle_vector_index_params(cursor: Any, table_name: str, index_name: str) -> _OracleVectorIndexParams:
    """The DISTANCE and TARGET ACCURACY ``index_name`` was created with."""
    unrecognized_distance: str | None = None
    for sql, include_table in _VECTOR_INDEX_CATALOG_QUERIES:
        binds = {"index_name": index_name, "table_name": table_name} if include_table else {"index_name": index_name}
        row = _query_catalog_row(cursor, sql, binds)
        if row is None:
            continue
        parsed, bad_dist = _parse_vector_index_row(row)
        if parsed is not None:
            return parsed
        unrecognized_distance = bad_dist
    _log_vector_index_fallback(table_name, index_name, unrecognized_distance)
    return _OracleVectorIndexParams("COSINE", _ORACLE_VECTOR_INDEX_TARGET_ACCURACY)


def _local_index_suffix(partitioned: str, organization: str) -> str:
    if partitioned != "YES":
        return ""
    if organization == "NEIGHBOR PARTITIONS":
        return f" PARAMETERS (TYPE IVF, NEIGHBOR PARTITIONS {_ORACLE_VECTOR_INDEX_LOCAL_IVF_NEIGHBOR_PARTITIONS}) LOCAL"
    return " LOCAL"


def _collect_oracle_vector_indexes(cursor: Any, table_name: str) -> tuple[list[str], list[str]]:
    """Read EMBEDDING vector indexes on ``table_name`` and build their rebuild DDL."""
    cursor.execute(
        "SELECT i.index_name, i.index_subtype, i.partitioned FROM all_indexes i "
        "WHERE i.owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND i.table_name = :table_name "
        "AND i.index_type = 'VECTOR' "
        "AND EXISTS ("
        "SELECT 1 FROM all_ind_columns ic "
        "WHERE ic.index_owner = i.owner AND ic.index_name = i.index_name "
        "AND ic.table_name = i.table_name AND ic.column_name = 'EMBEDDING'"
        ")",
        {"table_name": table_name},
    )
    index_names: list[str] = []
    index_ddl: list[str] = []
    for name, subtype, partitioned in cursor.fetchall():
        organization = _ORACLE_VECTOR_INDEX_ORGANIZATIONS.get(subtype)
        if organization is None:
            raise RuntimeError(f"Cannot rebuild vector index {name} of unknown subtype {subtype!r} on {table_name}")
        params = _oracle_vector_index_params(cursor, table_name, name)
        local_suffix = _local_index_suffix(partitioned, organization)
        ddl = (
            f'CREATE VECTOR INDEX "{name}" ON {table_name} (embedding) ORGANIZATION {organization} '
            f"DISTANCE {params.distance} WITH TARGET ACCURACY {params.accuracy}{local_suffix}"
        )
        index_names.append(name)
        index_ddl.append(ddl)
    return index_names, index_ddl


def _resume_interrupted_oracle_resize(
    cursor: Any, table_name: str, required_dimension: int, columns: _OracleEmbeddingColumns
) -> _OracleEmbeddingColumns:
    if not columns.has_legacy:
        return columns
    if columns.vector_info is None:
        cursor.execute(f"ALTER TABLE {table_name} ADD (embedding VECTOR({required_dimension}, FLOAT32))")
    if columns.pending_index_ddl:
        _set_oracle_pending_indexes(cursor, table_name, columns.pending_index_ddl, columns.prior_comment)
    _drop_oracle_embedding_legacy(cursor, table_name)
    logger.warning(f"Finished an interrupted resize of {table_name}.embedding")
    return _oracle_embedding_columns(cursor, table_name)


def _verify_flexible_vector_column(cursor: Any, table_name: str, required_dimension: int) -> None:
    cursor.execute(
        f"SELECT VECTOR_DIMENSION_COUNT(embedding) FROM {table_name} "
        "WHERE embedding IS NOT NULL AND VECTOR_DIMENSION_COUNT(embedding) <> :dim FETCH FIRST 1 ROWS ONLY",
        {"dim": required_dimension},
    )
    other = cursor.fetchone()
    if other is not None:
        raise RuntimeError(
            f"{table_name}.embedding is a flexible VECTOR column holding {other[0]}-dimensional embeddings, "
            f"but the embeddings model produces {required_dimension} dimensions. Re-embed the stored rows "
            f"with the configured model, or configure a model with {other[0]}-dimensional embeddings."
        )
    logger.info(f"{table_name}.embedding is a flexible VECTOR column; stored embeddings match {required_dimension}")


def _assert_empty_for_resize(cursor: Any, table_name: str, declared: int, required_dimension: int) -> None:
    cursor.execute(f"LOCK TABLE {table_name} IN EXCLUSIVE MODE WAIT 30")
    cursor.execute(
        f"SELECT VECTOR_DIMENSION_COUNT(embedding) FROM {table_name} WHERE embedding IS NOT NULL FETCH FIRST 1 ROWS ONLY"
    )
    if cursor.fetchone() is not None:
        raise RuntimeError(
            f"Cannot change embedding dimension from {declared} to {required_dimension}: "
            f"{table_name} contains rows with embeddings. To change dimensions, you must either:\n"
            f"  1. Re-embed all data: DELETE FROM {table_name}; then restart\n"
            f"  2. Use a model with {declared}-dimensional embeddings"
        )


def _replace_oracle_embedding_column(cursor: Any, table_name: str, required_dimension: int) -> None:
    index_names, index_ddl = _collect_oracle_vector_indexes(cursor, table_name)
    prior_comment = _oracle_column_comment(cursor, table_name, "embedding")
    if index_ddl:
        _set_oracle_pending_indexes(cursor, table_name, index_ddl, prior_comment)
    for name in index_names:
        cursor.execute(f'DROP INDEX "{name}"')
    cursor.execute(f"ALTER TABLE {table_name} RENAME COLUMN embedding TO embedding_legacy")
    cursor.execute(f"ALTER TABLE {table_name} ADD (embedding VECTOR({required_dimension}, FLOAT32))")
    if index_ddl:
        _set_oracle_pending_indexes(cursor, table_name, index_ddl, prior_comment)
    _drop_oracle_embedding_legacy(cursor, table_name)
    for ddl in index_ddl:
        _create_oracle_vector_index(cursor, ddl)
    if index_ddl or prior_comment:
        _set_oracle_column_comment(cursor, table_name, "embedding", prior_comment)
    logger.info(
        f"Changed {table_name}.embedding dimension to {required_dimension} ({len(index_ddl)} vector index(es) rebuilt)"
    )


def _ensure_oracle_table_embedding_dimension(cursor: Any, table_name: str, required_dimension: int) -> None:
    """Reconcile one Oracle table's ``embedding`` column with the model's dimension."""
    columns = _resume_interrupted_oracle_resize(
        cursor, table_name, required_dimension, _oracle_embedding_columns(cursor, table_name)
    )
    if columns.vector_info is None:
        logger.debug(f"No embedding column found on {table_name}, skipping")
        return
    if columns.pending_index_ddl:
        _rebuild_pending_oracle_indexes(cursor, table_name, columns.pending_index_ddl, columns.prior_comment)

    match = _ORACLE_VECTOR_INFO_RE.match(columns.vector_info)
    if match is None:
        raise RuntimeError(f"Unrecognised VECTOR_INFO {columns.vector_info!r} on {table_name}.embedding")
    declared = None if match.group(1) == "*" else int(match.group(1))
    if declared == required_dimension:
        logger.debug(f"Embedding dimension OK for {table_name}: {declared}")
        return
    if declared is None:
        _verify_flexible_vector_column(cursor, table_name, required_dimension)
        return

    logger.info(
        f"Embedding dimension mismatch on {table_name}: database has {declared}, model requires {required_dimension}"
    )
    _assert_empty_for_resize(cursor, table_name, declared, required_dimension)
    _replace_oracle_embedding_column(cursor, table_name, required_dimension)


def _reconcile_table_with_retry(
    cursor: Any, table_name: str, required_dimension: int, db_error: type[Exception]
) -> None:
    for attempt in range(1, _ORACLE_RECONCILE_ATTEMPTS + 1):
        try:
            _ensure_oracle_table_embedding_dimension(cursor, table_name, required_dimension)
            return
        except db_error as e:
            if attempt == _ORACLE_RECONCILE_ATTEMPTS:
                raise
            logger.warning(f"Reconciling {table_name}.embedding raced another DDL ({e}); re-checking")


def _ensure_embedding_dimension_oracle(
    database_url: str, required_dimension: int, schema: str | None, *, store_owned_memories: bool
) -> None:
    """Oracle counterpart of the PostgreSQL dimension reconcile (see ensure_embedding_dimension)."""
    from .oracle import _import_oracledb, _oracle_connect_params

    oracledb = _import_oracledb()
    tables = ["MENTAL_MODELS"] if store_owned_memories else ["MEMORY_UNITS", "MENTAL_MODELS"]
    with oracledb.connect(**_oracle_connect_params(database_url)) as conn:
        cursor = conn.cursor()
        cursor.execute("ALTER SESSION SET DDL_LOCK_TIMEOUT = 30")
        if schema:
            cursor.execute(f'ALTER SESSION SET CURRENT_SCHEMA = "{schema.replace(chr(34), chr(34) * 2)}"')
        for table_name in tables:
            _reconcile_table_with_retry(cursor, table_name, required_dimension, oracledb.DatabaseError)


def _migrate_single_oracle_schema(database_url: str, schema: str, spec: OracleSchemaMigrationSpec) -> None:
    oracle_schema = None if schema == "public" else schema
    spec.run_migrations_fn(database_url, schema=oracle_schema, migration_database_url=spec.migration_database_url)
    if spec.embedding_dimension is not None:
        spec.ensure_embedding_dimension_fn(
            spec.migration_database_url or database_url,
            spec.embedding_dimension,
            schema=oracle_schema,
            store_owned_memories=spec.store_owned_memories,
        )


def run_oracle_migrations_for_schemas(
    database_url: str,
    schemas: list[str],
    spec: OracleSchemaMigrationSpec,
) -> None:
    """Run Alembic migrations sequentially across Oracle schemas."""
    oracle_errors: dict[str, BaseException] = {}
    for schema in schemas:
        try:
            _migrate_single_oracle_schema(database_url, schema, spec)
        except Exception as exc:  # noqa: BLE001 — aggregate per-schema when migrating multiple tenants
            if len(schemas) == 1:
                raise
            oracle_errors[schema] = exc
            logger.error("Migration failed for schema '%s': %s", schema, exc)
    if oracle_errors:
        failed = ", ".join(sorted(oracle_errors))
        raise RuntimeError(
            f"Database migrations failed for {len(oracle_errors)} of {len(schemas)} schema(s): {failed}"
        ) from next(iter(oracle_errors.values()))
