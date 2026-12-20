"""Oracle 26ai B-tree physics: Sparse FBI idx_mu_unconsolidated and non-DESC idx_mu_bank_updated_at.

1. ``idx_mu_unconsolidated``: Oracle B-trees omit entries whose entire key is NULL.
   Indexing ``CASE WHEN consolidated_at IS NULL AND consolidation_failed_at IS NULL
   AND fact_type IN ('experience', 'world') THEN bank_id END`` gives an Oracle-native
   equivalent to PostgreSQL's partial index: 0 leaf blocks when the consolidation
   backlog is drained, and sub-millisecond ``INDEX RANGE SCAN`` / ``INDEX FULL SCAN``
   on pending probes and all-bank backlog gauges (replacing full table / index+rowid
   scans on ``memory_units``).

2. ``idx_mu_bank_updated_at``: Recreating the index as
   ``(bank_id, SYS_EXTRACT_UTC(updated_at))`` without ``DESC`` removes Oracle's
   hidden ``SYS_OP_DESCEND`` virtual column, unlocking ``INDEX RANGE SCAN (MIN/MAX)``
   for ``MAX(SYS_EXTRACT_UTC(updated_at))`` watermarks (~2-4 buffer gets vs 28k+).

PostgreSQL already has partial ``idx_memory_units_unconsolidated`` and does not wrap
``DESC`` index columns in ``SYS_OP_DESCEND``, so the PG slot is intentionally absent.

Revision ID: a9c3e5f7b1d2
Revises: 46fd60b4fa66
Create Date: 2026-12-14
"""

import re
from collections.abc import Callable, Sequence

from alembic import op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "a9c3e5f7b1d2"
down_revision: str | Sequence[str] | None = "46fd60b4fa66"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ORACLE_UNCONSOLIDATED_INDEX = "idx_mu_unconsolidated"
_ORACLE_UPDATED_AT_INDEX = "idx_mu_bank_updated_at"

_NONDESC_UPDATED_AT_DDL = (
    f"CREATE INDEX {_ORACLE_UPDATED_AT_INDEX} ON memory_units (bank_id, SYS_EXTRACT_UTC(updated_at))"
)
_DESC_UPDATED_AT_DDL = f"CREATE INDEX {_ORACLE_UPDATED_AT_INDEX} ON memory_units (bank_id, updated_at DESC)"
_SPARSE_FBI_DDL = (
    f"CREATE INDEX {_ORACLE_UNCONSOLIDATED_INDEX} ON memory_units ("
    "CASE WHEN consolidated_at IS NULL AND consolidation_failed_at IS NULL "
    "AND fact_type IN ('experience', 'world') THEN bank_id END)"
)

_IndexEntry = tuple[str, str, str, str, str, str]
_IndexDef = tuple[_IndexEntry, ...]


_SQL_QUOTED_SPLIT_RE = re.compile(r"('(?:''|[^'])*'|\"(?:[^\"]|\"\")*\")")
_ORACLE_SIMPLE_UPPER_IDENT_RE = re.compile(r"[A-Z][A-Z0-9_$#]*")


def _canon_chunk(chunk: str) -> str:
    if chunk.startswith("'"):
        return chunk
    if chunk.startswith('"'):
        inner = chunk[1:-1]
        return inner if _ORACLE_SIMPLE_UPPER_IDENT_RE.fullmatch(inner) else chunk
    collapsed = re.sub(r"\s+", " ", chunk.upper())
    return re.sub(r"\s*([(),=])\s*", r"\1", collapsed)


def _canon_expr(expr: str) -> str:
    return "".join(_canon_chunk(part) for part in _SQL_QUOTED_SPLIT_RE.split(expr.strip())).strip()


_CANON_DESC_UPDATED_AT_EXPRS = frozenset(_canon_expr(e) for e in ("UPDATED_AT", "SYS_EXTRACT_UTC(UPDATED_AT)"))
_CANON_NONDESC_UPDATED_AT_EXPR = _canon_expr("SYS_EXTRACT_UTC(UPDATED_AT)")
_CANON_SPARSE_FBI_EXPRS = frozenset(
    _canon_expr(e)
    for e in (
        "CASE WHEN (CONSOLIDATED_AT IS NULL AND CONSOLIDATION_FAILED_AT IS NULL AND (FACT_TYPE='experience' OR FACT_TYPE='world')) THEN BANK_ID END",
        "CASE WHEN (CONSOLIDATED_AT IS NULL AND CONSOLIDATION_FAILED_AT IS NULL AND (FACT_TYPE='world' OR FACT_TYPE='experience')) THEN BANK_ID END",
        "CASE WHEN CONSOLIDATED_AT IS NULL AND CONSOLIDATION_FAILED_AT IS NULL AND FACT_TYPE IN ('experience','world') THEN BANK_ID END",
        "CASE WHEN (CONSOLIDATED_AT IS NULL AND CONSOLIDATION_FAILED_AT IS NULL AND FACT_TYPE IN ('experience','world')) THEN BANK_ID END",
    )
)


def _oracle_exec_ignoring(sql: str, *codes: int) -> None:
    """Run one DDL statement, swallowing the given ORA- codes so retries are idempotent."""
    tolerated = " OR ".join(f"SQLCODE = {code}" for code in codes)
    escaped = sql.replace("'", "''")
    op.get_bind().exec_driver_sql(
        f"BEGIN EXECUTE IMMEDIATE '{escaped}'; EXCEPTION WHEN OTHERS THEN IF {tolerated} THEN NULL; ELSE RAISE; END IF; END;"
    )


def _oracle_index_def(index_name: str) -> _IndexDef:
    """Return canonical column entries for ``index_name`` owned by CURRENT_SCHEMA across all tables."""
    rows = (
        op.get_bind()
        .exec_driver_sql(
            "SELECT c.index_owner, c.table_owner, c.table_name, c.column_name, c.descend, e.column_expression "
            "FROM all_ind_columns c "
            "LEFT JOIN all_ind_expressions e "
            "ON e.index_owner = c.index_owner "
            "AND e.index_name = c.index_name "
            "AND e.column_position = c.column_position "
            "WHERE c.index_owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
            "AND c.index_name = UPPER(:1) "
            "ORDER BY c.column_position",
            (index_name,),
        )
        .fetchall()
    )
    return tuple(
        (
            str(idx_owner or ""),
            str(tbl_owner or ""),
            str(tbl_name or ""),
            str(col or ""),
            str(desc or ""),
            _canon_expr(str(expr or "")),
        )
        for idx_owner, tbl_owner, tbl_name, col, desc, expr in rows
    )


def _is_owned_memory_units_index(entries: _IndexDef, expected_len: int) -> bool:
    return len(entries) == expected_len and entries[0][0] == entries[0][1] and entries[0][2] == "MEMORY_UNITS"


def _is_desc_updated_at_index(entries: _IndexDef) -> bool:
    if not _is_owned_memory_units_index(entries, 2):
        return False
    first_ok = (entries[0][3], entries[0][4], entries[0][5]) == ("BANK_ID", "ASC", "")
    second_expr = entries[1][5] or entries[1][3]
    return first_ok and entries[1][4] == "DESC" and second_expr in _CANON_DESC_UPDATED_AT_EXPRS


def _is_nondesc_utc_updated_at_index(entries: _IndexDef) -> bool:
    if not _is_owned_memory_units_index(entries, 2):
        return False
    first_ok = (entries[0][3], entries[0][4], entries[0][5]) == ("BANK_ID", "ASC", "")
    return first_ok and entries[1][4] == "ASC" and entries[1][5] == _CANON_NONDESC_UPDATED_AT_EXPR


def _is_unconsolidated_sparse_fbi(entries: _IndexDef) -> bool:
    if not _is_owned_memory_units_index(entries, 1):
        return False
    return entries[0][4] == "ASC" and entries[0][5] in _CANON_SPARSE_FBI_EXPRS


def _ensure_index(
    index_name: str,
    create_sql: str,
    matches: Callable[[_IndexDef], bool],
    *,
    drop_if: Callable[[_IndexDef], bool] | None = None,
) -> None:
    current = _oracle_index_def(index_name)
    if drop_if is not None and drop_if(current):
        _oracle_exec_ignoring(f"DROP INDEX {index_name}", -1418)
        current = ()
    if not current:
        _oracle_exec_ignoring(create_sql, -955, -1408)
        current = _oracle_index_def(index_name)
    if not matches(current):
        raise RuntimeError(f"Unexpected definition for {index_name}: {current!r}")


def _oracle_upgrade() -> None:
    _ensure_index(
        _ORACLE_UPDATED_AT_INDEX,
        _NONDESC_UPDATED_AT_DDL,
        _is_nondesc_utc_updated_at_index,
        drop_if=_is_desc_updated_at_index,
    )
    _ensure_index(_ORACLE_UNCONSOLIDATED_INDEX, _SPARSE_FBI_DDL, _is_unconsolidated_sparse_fbi)


def _oracle_downgrade() -> None:
    if _is_unconsolidated_sparse_fbi(_oracle_index_def(_ORACLE_UNCONSOLIDATED_INDEX)):
        _oracle_exec_ignoring(f"DROP INDEX {_ORACLE_UNCONSOLIDATED_INDEX}", -1418)
    _ensure_index(
        _ORACLE_UPDATED_AT_INDEX,
        _DESC_UPDATED_AT_DDL,
        _is_desc_updated_at_index,
        drop_if=_is_nondesc_utc_updated_at_index,
    )


def upgrade() -> None:
    run_for_dialect(oracle=_oracle_upgrade)  # PG slot intentionally absent, see module docstring


def downgrade() -> None:
    run_for_dialect(oracle=_oracle_downgrade)
