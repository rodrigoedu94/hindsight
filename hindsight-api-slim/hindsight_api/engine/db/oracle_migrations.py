"""Oracle AI Database 26ai migration and vector-dimension reconciliation plugin.

Isolated from :mod:`hindsight_api.migrations` so upstream PostgreSQL migration
changes merge cleanly without touching Oracle-specific DDL or catalog logic.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from weakref import WeakValueDictionary

from ...schema_context import get_current_schema
from .base import DatabaseBackend, DatabaseConnection

logger = logging.getLogger(__name__)


#: ``USER_TAB_COLUMNS.VECTOR_INFO`` reads ``VECTOR(384,FLOAT32,DENSE)`` for a fixed column and
#: ``VECTOR(*,*,DENSE)`` for a flexible one.
_ORACLE_VECTOR_INFO_RE = re.compile(r"VECTOR\(\s*(\*|\d+)", re.IGNORECASE)

#: Target accuracy of a rebuilt vector index — the value the Oracle baseline index uses.
_ORACLE_VECTOR_INDEX_TARGET_ACCURACY = 95

#: Bounded NEIGHBOR PARTITIONS count used whenever a LOCAL IVF index is rebuilt.
#: Unbounded default `IVF LOCAL` on LIST-partitioned tables allocates ~24 MB per
#: centroid subpartition on Autonomous Database 26ai (> 2 GB at 1.5k rows,
#: > 6 GB / ORA-51908 at 15.5k rows), whereas `NEIGHBOR PARTITIONS 4` stays at
#: 265 MB across 15.5k 1536d vectors / 3 banks with 100% top-20 recall (LIN-493).
_ORACLE_VECTOR_INDEX_LOCAL_IVF_NEIGHBOR_PARTITIONS = 4

#: ``USER_INDEXES.INDEX_SUBTYPE`` of a vector index -> its ORGANIZATION clause.
_ORACLE_VECTOR_INDEX_ORGANIZATIONS = {
    "NEIGHBOR_PARTITIONS_IVF": "NEIGHBOR PARTITIONS",
    "INMEMORY_NEIGHBOR_GRAPH_HNSW": "INMEMORY NEIGHBOR GRAPH",
}

#: Distance metric names the vector-index catalogs may report (see _oracle_vector_index_params).
#: L2_SQUARED is the documented alias for EUCLIDEAN_SQUARED that the catalogs may report.
_ORACLE_VECTOR_INDEX_DISTANCES = {
    "EUCLIDEAN",
    "EUCLIDEAN_SQUARED",
    "L2_SQUARED",
    "COSINE",
    "DOT",
    "MANHATTAN",
    "HAMMING",
}

#: Prefix of the column comment that carries the vector-index DDL a resize still has to replay.
#: Oracle DDL is not transactional, so the definitions of the indexes a resize drops are written
#: to the catalog first; a run interrupted anywhere before the rebuild finds them there.
_ORACLE_PENDING_INDEXES_MARKER = "hindsight:pending-vector-indexes:"

#: Attempts at reconciling one table. Workers booting together race on the same DDL; a loser
#: re-reads the catalog, which by then describes the winner's progress, and carries on from there.
_ORACLE_RECONCILE_ATTEMPTS = 3


@dataclass
class _OraclePendingIndexesPayload:
    ddl: list[str]  # the CREATE VECTOR INDEX statements still owed
    comment: str = ""  # the column comment the marker overwrote ("" = not carried)

    def to_json(self) -> str:
        # "comment" is left out when empty, so the marker stays byte-identical to the older ones.
        return json.dumps({"ddl": self.ddl, **({"comment": self.comment} if self.comment else {})})

    @classmethod
    def from_json(cls, raw: str) -> "_OraclePendingIndexesPayload":
        """Parse a marker back; markers written before the comment field existed are a bare DDL list."""
        payload = json.loads(raw)
        if isinstance(payload, dict):
            return cls(ddl=list(payload["ddl"]), comment=payload.get("comment") or "")
        return cls(ddl=list(payload))


#: Oracle caps a column comment at 4000 bytes; a marker that would not fit omits the carried
#: comment rather than fail the COMMENT ON COLUMN (the uninterrupted run still restores it).
_ORACLE_COLUMN_COMMENT_MAX_BYTES = 4000


@dataclass(frozen=True)
class _OracleEmbeddingColumns:
    vector_info: str | None  # VECTOR_INFO of EMBEDDING; None when the column (or table) is missing
    has_legacy: bool  # EMBEDDING_LEGACY left behind by an interrupted resize
    pending_index_ddl: list[str]  # vector indexes an interrupted resize dropped and has not rebuilt
    prior_comment: str  # the column comment the pending marker overwrote ("" when none)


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
    pending_index_ddl: list[str] = []
    prior_comment = ""
    for (c,) in cursor.fetchall():
        if c and c.startswith(_ORACLE_PENDING_INDEXES_MARKER):
            try:
                payload = _OraclePendingIndexesPayload.from_json(c[len(_ORACLE_PENDING_INDEXES_MARKER) :])
            except (ValueError, KeyError, TypeError) as exc:
                logger.warning(f"Ignoring unparseable pending-index marker on {table_name}: {exc}")
                continue
            pending_index_ddl = payload.ddl
            prior_comment = payload.comment
            break
    return _OracleEmbeddingColumns(
        vector_info=next((info for name, info in rows if name == "EMBEDDING"), None),
        has_legacy=any(name == "EMBEDDING_LEGACY" for name, _ in rows),
        pending_index_ddl=pending_index_ddl,
        prior_comment=prior_comment,
    )


def _set_oracle_column_comment(cursor: Any, table_name: str, column: str, comment: str) -> None:
    cursor.execute(f"COMMENT ON COLUMN {table_name}.{column} IS '{comment.replace(chr(39), chr(39) * 2)}'")


def _set_oracle_pending_indexes(
    cursor: Any, table_name: str, column: str, index_ddl: list[str], prior_comment: str = ""
) -> None:
    """Record (or, with an empty list, clear) the vector-index DDL still owed on ``table_name``.

    The marker replaces the column's own comment, so the prior one rides inside the payload;
    a run resumed after an interruption puts it back once the indexes are rebuilt.
    """
    comment = ""
    if index_ddl:
        comment = _ORACLE_PENDING_INDEXES_MARKER + _OraclePendingIndexesPayload(index_ddl).to_json()
        if len(comment.encode()) > _ORACLE_COLUMN_COMMENT_MAX_BYTES:
            raise RuntimeError(
                f"Too many vector indexes on {table_name}.{column} to record in the pending-index marker "
                f"({len(comment.encode())} bytes > {_ORACLE_COLUMN_COMMENT_MAX_BYTES})"
            )
        if prior_comment:
            with_comment = (
                _ORACLE_PENDING_INDEXES_MARKER + _OraclePendingIndexesPayload(index_ddl, prior_comment).to_json()
            )
            if len(with_comment.encode()) <= _ORACLE_COLUMN_COMMENT_MAX_BYTES:
                comment = with_comment
            else:
                logger.warning(
                    f"Column comment on {table_name}.{column} is too long to ride inside the pending-index "
                    "marker; an interrupted resize will not restore it"
                )
    _set_oracle_column_comment(cursor, table_name, column, comment)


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


def _drop_oracle_embedding_legacy(cursor: Any, table_name: str) -> None:
    """Drop ``embedding_legacy`` once it provably holds no row.

    Oracle DDL commits at every statement, so no lock spans a resize: a write that slips in
    between the emptiness check and the rename lands in ``embedding`` and moves into
    ``embedding_legacy`` with it. Dropping the column then would delete that row silently,
    so the run aborts instead — the pending-index marker still on the table lets the next
    attempt finish once the row is handled.
    """
    cursor.execute(f"SELECT 1 FROM {table_name} WHERE embedding_legacy IS NOT NULL FETCH FIRST 1 ROWS ONLY")
    if cursor.fetchone() is not None:
        raise RuntimeError(
            f"Cannot drop {table_name}.embedding_legacy: it holds a row written while the resize "
            "was in flight. Delete the row (or re-embed it into embedding with the configured "
            "model), then restart to finish the resize."
        )
    # The rename carried embedding's comment here; hand it back to the new column unless the
    # marker (or an already-restored comment) occupies it — never overwrite the pending DDL.
    # Done before the drop: a crash between the two must not lose the comment with the column.
    legacy_comment = _oracle_column_comment(cursor, table_name, "embedding_legacy")
    if (
        legacy_comment
        and not legacy_comment.startswith(_ORACLE_PENDING_INDEXES_MARKER)
        and not _oracle_column_comment(cursor, table_name, "embedding")
    ):
        _set_oracle_column_comment(cursor, table_name, "embedding", legacy_comment)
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
    # One DDL lands the restore directly on the marker ("" clears it when it carried no
    # comment): clearing the marker first and restoring after would leave a crash window
    # where the column has neither — the marker's copy of the comment already gone.
    _set_oracle_column_comment(cursor, table_name, "embedding", prior_comment)
    logger.warning(f"Rebuilt {len(index_ddl)} vector index(es) an interrupted resize left on {table_name}")


@dataclass(frozen=True)
class _OracleVectorIndexParams:
    distance: str
    accuracy: int


def _oracle_vector_index_params(cursor: Any, table_name: str, index_name: str) -> _OracleVectorIndexParams:
    """The DISTANCE and TARGET ACCURACY ``index_name`` was created with.

    ``ALL_VECTOR_INDEXES`` reports them where the migration user can read the
    catalog (on Oracle Free none of the three is readable); the fallbacks cover
    where it may be empty — ``V$VECTOR_INDEX`` on Autonomous AI Database,
    ``VECSYS.VECTOR$INDEX`` elsewhere (each is documented as unavailable on the
    other). An index created without the clauses reports COSINE and 95 —
    also the fallback when the migration user cannot read any of the catalogs —
    while other tuning parameters (neighbors, centroids, DOP) reset to defaults.
    A catalog row proves the index exists; when none answers at all the rebuild
    still assumes the defaults, but loudly — a custom-metric index rebuilt as
    COSINE/95 changes retrieval semantics and must not pass unnoticed.
    """
    saw_index = False
    unrecognized_distance = None
    for sql, binds in (
        (
            "SELECT distance_metric, accuracy FROM all_vector_indexes "
            "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
            "AND index_name = :index_name AND target_table = :table_name",
            {"index_name": index_name, "table_name": table_name},
        ),
        (
            "SELECT distance_type, default_accuracy FROM v$vector_index "
            "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND index_name = :index_name",
            {"index_name": index_name},
        ),
        (
            "SELECT JSON_VALUE(idx_params, '$.distance'), JSON_VALUE(idx_params, '$.accuracy' RETURNING NUMBER) "
            "FROM vecsys.vector$index WHERE idx_name = :index_name AND idx_base_table_objn = "
            "(SELECT object_id FROM all_objects WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
            "AND object_name = :table_name AND object_type = 'TABLE')",
            {"index_name": index_name, "table_name": table_name},
        ),
    ):
        try:
            cursor.execute(sql, binds)
            row = cursor.fetchone()
        except Exception:
            continue
        if row is None:
            continue
        saw_index = True
        distance = str(row[0]).upper() if row[0] is not None else None
        if distance in _ORACLE_VECTOR_INDEX_DISTANCES:
            try:
                accuracy = int(row[1])
            except (TypeError, ValueError):
                accuracy = 0
            return _OracleVectorIndexParams(
                distance, accuracy if 1 <= accuracy <= 100 else _ORACLE_VECTOR_INDEX_TARGET_ACCURACY
            )
        unrecognized_distance = distance or str(row[0])
    if not saw_index:
        logger.warning(
            f"No vector-index catalog could read {index_name} on {table_name}; "
            "the resize will rebuild it with the baseline defaults (COSINE, TARGET ACCURACY 95). "
            "If it was created with a custom DISTANCE or TARGET ACCURACY, grant the migration "
            "user read access to ALL_VECTOR_INDEXES / V$VECTOR_INDEX and restart."
        )
    else:
        logger.warning(
            f"{index_name} on {table_name} reports distance metric {unrecognized_distance!r}, "
            "which this migration does not recognize; the resize will rebuild it with the "
            "baseline defaults (COSINE, TARGET ACCURACY 95). If it was created with a custom "
            "DISTANCE or TARGET ACCURACY, restore them after the resize."
        )
    return _OracleVectorIndexParams("COSINE", _ORACLE_VECTOR_INDEX_TARGET_ACCURACY)


def _collect_oracle_vector_indexes(cursor: Any, table_name: str) -> tuple[list[str], list[str]]:
    """Read EMBEDDING vector indexes on ``table_name`` and build their rebuild DDL.

    Never emits an unbounded default ``IVF LOCAL`` index: local ``NEIGHBOR PARTITIONS``
    indexes explicitly bind ``NEIGHBOR PARTITIONS`` so Autonomous Database 26ai does
    not explode storage across default subpartitions.
    """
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
        local_suffix = ""
        if partitioned == "YES" and organization == "NEIGHBOR PARTITIONS":
            local_suffix = f" PARAMETERS (TYPE IVF, NEIGHBOR PARTITIONS {_ORACLE_VECTOR_INDEX_LOCAL_IVF_NEIGHBOR_PARTITIONS}) LOCAL"
        elif partitioned == "YES":
            local_suffix = " LOCAL"
        ddl = (
            f'CREATE VECTOR INDEX "{name}" ON {table_name} (embedding) ORGANIZATION {organization} '
            f"DISTANCE {params.distance} WITH TARGET ACCURACY {params.accuracy}{local_suffix}"
        )
        index_names.append(name)
        index_ddl.append(ddl)
    return index_names, index_ddl


def _ensure_oracle_table_embedding_dimension(cursor: Any, table_name: str, required_dimension: int) -> None:
    """Reconcile one Oracle table's ``embedding`` column with the model's dimension.

    Mirrors the PostgreSQL rules: a matching column is left alone, an empty table is resized,
    and a table holding embeddings of another dimension fails with guidance instead of
    silently mixing vector spaces. A flexible ``VECTOR(*, *)`` column (not created by the
    baseline, but found on deployments resized by hand) is accepted as long as every stored
    embedding has the model's dimension; it is never altered, since that would rewrite a
    populated column.

    ``cursor`` is a python-oracledb cursor whose session CURRENT_SCHEMA is the target schema.
    """
    columns = _oracle_embedding_columns(cursor, table_name)
    if columns.has_legacy:
        # A previous resize stopped between its DDL steps (Oracle DDL is not transactional).
        # It only ever runs on an empty table, so finishing it cannot lose data — unless a
        # write raced the interrupted run's check; _drop_oracle_embedding_legacy refuses that.
        if columns.vector_info is None:
            cursor.execute(f"ALTER TABLE {table_name} ADD (embedding VECTOR({required_dimension}, FLOAT32))")
        if columns.pending_index_ddl:
            # The marker may still sit on the legacy column; move it before that column goes.
            _set_oracle_pending_indexes(
                cursor, table_name, "embedding", columns.pending_index_ddl, columns.prior_comment
            )
        _drop_oracle_embedding_legacy(cursor, table_name)
        logger.warning(f"Finished an interrupted resize of {table_name}.embedding")
        columns = _oracle_embedding_columns(cursor, table_name)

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
        # Stops at the first mismatching row, so a consistent table costs one scan per boot.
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
        return

    logger.info(
        f"Embedding dimension mismatch on {table_name}: database has {declared}, model requires {required_dimension}"
    )
    # Hold off writers while the emptiness check decides whether the column can be replaced:
    # an insert landing between the check and the rename below would move into embedding_legacy
    # and be dropped with it. DDL releases the lock at its first commit, so the guarded drop in
    # _drop_oracle_embedding_legacy is the hard stop for anything the lock still misses.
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

    # Oracle cannot change a VECTOR column's dimension in place: ALTER TABLE ... MODIFY fails
    # with ORA-51859 even on an empty table (verified on 23.26.3), so the column is replaced.
    # The steps are ordered so that an interruption leaves EMBEDDING_LEGACY behind, which the
    # next run finishes (see above). Vector indexes are dropped first and rebuilt with the same
    # organization, locality, distance metric, and target accuracy; their DDL is recorded in a
    # column comment before the drop and cleared after the rebuild, so a run interrupted in
    # between rebuilds them (see above). Oracle keeps a column's comment across RENAME COLUMN,
    # and the recovery moves it off the legacy column before dropping it. They cannot be
    # replayed from DBMS_METADATA.GET_DDL, which on 23.26.3 returns a plain CREATE INDEX
    # without the VECTOR clauses (ORA-02327 on replay), so the clauses are rebuilt from the
    # catalog instead; tuning parameters beyond distance/accuracy reset to defaults, which is
    # harmless on the empty table this runs on.
    index_names, index_ddl = _collect_oracle_vector_indexes(cursor, table_name)
    # The column comment rides the rename onto embedding_legacy and dies with it, and the
    # pending marker would overwrite it first — capture it for the restore at the end either way.
    prior_comment = _oracle_column_comment(cursor, table_name, "embedding")
    if index_ddl:
        _set_oracle_pending_indexes(cursor, table_name, "embedding", index_ddl, prior_comment)
    for name in index_names:
        cursor.execute(f'DROP INDEX "{name}"')
    cursor.execute(f"ALTER TABLE {table_name} RENAME COLUMN embedding TO embedding_legacy")
    cursor.execute(f"ALTER TABLE {table_name} ADD (embedding VECTOR({required_dimension}, FLOAT32))")
    if index_ddl:
        _set_oracle_pending_indexes(cursor, table_name, "embedding", index_ddl, prior_comment)
    _drop_oracle_embedding_legacy(cursor, table_name)
    for ddl in index_ddl:
        _create_oracle_vector_index(cursor, ddl)
    # Same single-DDL restore as the resume path above: no clear-then-restore window.
    if index_ddl or prior_comment:
        _set_oracle_column_comment(cursor, table_name, "embedding", prior_comment)
    logger.info(
        f"Changed {table_name}.embedding dimension to {required_dimension} ({len(index_ddl)} vector index(es) rebuilt)"
    )


def _oracle_embedding_tables(store_owned_memories: bool) -> list[str]:
    return ["MENTAL_MODELS"] if store_owned_memories else ["MEMORY_UNITS", "MENTAL_MODELS"]


async def _check_runtime_table_dimension(conn: DatabaseConnection, table_name: str, required_dimension: int) -> None:
    """Use the column declaration when it proves every row matches, otherwise check the stored vectors."""
    info = await conn.fetchval(
        "SELECT vector_info FROM all_tab_columns "
        "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND table_name = $1 AND column_name = 'EMBEDDING'",
        table_name,
    )
    declared = _ORACLE_VECTOR_INFO_RE.match(info or "")
    if declared and declared.group(1) == str(required_dimension):
        return

    other = await conn.fetchval(
        f"SELECT VECTOR_DIMENSION_COUNT(embedding) FROM {table_name} "
        "WHERE embedding IS NOT NULL AND VECTOR_DIMENSION_COUNT(embedding) <> $1 FETCH FIRST 1 ROWS ONLY",
        required_dimension,
    )
    if other is not None:
        raise RuntimeError(
            f"{table_name.lower()}.embedding contains {other}-dimensional vectors, "
            f"but the embeddings model produces {required_dimension} dimensions. "
            "Use the matching model or re-embed the stored data before starting."
        )
    if declared and declared.group(1) != "*":
        logger.warning(
            "%s.embedding has no stored vectors but is fixed at %s dimensions. Run migrations before writing %s dimensions.",
            table_name,
            declared.group(1),
            required_dimension,
        )


async def check_oracle_runtime_dimensions(
    conn: DatabaseConnection, required_dimension: int, *, store_owned_memories: bool
) -> None:
    for table_name in _oracle_embedding_tables(store_owned_memories):
        await _check_runtime_table_dimension(conn, table_name, required_dimension)


class OracleRuntimeDimensions:
    """Share successful checks between startup and routes added to a running engine."""

    def __init__(self, backend: DatabaseBackend, dimension: int, *, store_owned_memories: bool):
        self._backend = backend
        self._dimension = dimension
        self._store_owned_memories = store_owned_memories
        self._checked: set[str] = set()
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    async def check_current_schema(self) -> None:
        schema = get_current_schema()
        if schema in self._checked:
            return
        # Coalesce first requests for this schema only. Drop the lock when the last waiter leaves.
        async with self._locks.setdefault(schema, asyncio.Lock()):
            if schema in self._checked:
                return
            async with self._backend.acquire() as conn:
                await check_oracle_runtime_dimensions(
                    conn, self._dimension, store_owned_memories=self._store_owned_memories
                )
            self._checked.add(schema)


def _ensure_embedding_dimension_oracle(
    database_url: str, required_dimension: int, schema: str | None, *, store_owned_memories: bool
) -> None:
    """Oracle counterpart of the PostgreSQL dimension reconcile (see ensure_embedding_dimension)."""
    from .oracle import _import_oracledb, _oracle_connect_params

    oracledb = _import_oracledb()
    tables = _oracle_embedding_tables(store_owned_memories)
    with oracledb.connect(**_oracle_connect_params(database_url)) as conn:
        cursor = conn.cursor()
        # Wait for DDL locks instead of failing immediately (ORA-00054), like the migrations.
        cursor.execute("ALTER SESSION SET DDL_LOCK_TIMEOUT = 30")
        if schema:
            cursor.execute(f'ALTER SESSION SET CURRENT_SCHEMA = "{schema.replace(chr(34), chr(34) * 2)}"')
        for table_name in tables:
            for attempt in range(1, _ORACLE_RECONCILE_ATTEMPTS + 1):
                try:
                    _ensure_oracle_table_embedding_dimension(cursor, table_name, required_dimension)
                    break
                except oracledb.DatabaseError as e:
                    # Every step is re-derived from the catalog, so a retry resumes where the
                    # concurrent worker left the table. RuntimeError (data mismatch) is not retried.
                    if attempt == _ORACLE_RECONCILE_ATTEMPTS:
                        raise
                    logger.warning(f"Reconciling {table_name}.embedding raced another DDL ({e}); re-checking")


def run_oracle_migrations_for_schemas(
    database_url: str,
    schemas: list[str],
    *,
    run_migrations_fn: Callable[..., None],
    ensure_embedding_dimension_fn: Callable[..., None],
    embedding_dimension: int | None = None,
    migration_database_url: str | None = None,
    store_owned_memories: bool = False,
) -> None:
    """Run Alembic migrations sequentially across Oracle schemas."""
    oracle_errors: dict[str, BaseException] = {}
    for schema in schemas:
        oracle_schema = None if schema == "public" else schema
        try:
            run_migrations_fn(database_url, schema=oracle_schema, migration_database_url=migration_database_url)
            if embedding_dimension is not None:
                ensure_embedding_dimension_fn(
                    migration_database_url or database_url,
                    embedding_dimension,
                    schema=oracle_schema,
                    store_owned_memories=store_owned_memories,
                )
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
