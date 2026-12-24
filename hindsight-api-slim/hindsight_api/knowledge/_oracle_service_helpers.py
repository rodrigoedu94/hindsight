"""Oracle-specific SQL helpers for :class:`~hindsight_api.knowledge.service.KnowledgeService`."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..engine.db.oracle import OracleLiteralStr
from ..engine.db_utils import acquire_with_retry
from ..engine.retain import bank_utils
from ..engine.schema import fq_table
from . import bank_config
from .bank_config import KnowledgeBankOverrides


@dataclass(frozen=True, slots=True)
class OracleBankListQuery:
    """Parameters for querying Oracle knowledge banks in :func:`oracle_list_banks`."""

    backend: Any
    kind: str
    q: str | None
    allowed: list[str] | None
    scope: Any
    validator: Any
    request_context: Any
    limit: int
    offset: int


async def oracle_create_bank_row(conn: Any, bank_id: str, kind: str) -> None:
    """Insert a knowledge bank row into Oracle via idempotent ``MERGE``."""
    try:
        await conn.execute(
            f"""
            MERGE INTO {fq_table("banks")} target
            USING (SELECT $1 AS bank_id, $2 AS name, $3 AS disposition, NULL AS mission,
                          $4 AS internal_id, $5 AS kind FROM DUAL) src
            ON (target.bank_id = src.bank_id)
            WHEN NOT MATCHED THEN
                INSERT (bank_id, name, disposition, mission, internal_id, kind)
                VALUES (src.bank_id, src.name, src.disposition, src.mission, src.internal_id, src.kind)
            """,
            OracleLiteralStr(bank_id),
            OracleLiteralStr(bank_id),
            json.dumps(bank_utils.DEFAULT_DISPOSITION),
            uuid.uuid4(),
            kind,
        )
    except Exception as exc:
        if "ORA-00001" not in str(exc):
            raise


def _oracle_in_groups(allowed: list[str], params: list[Any]) -> str:
    or_groups: list[str] = []
    for start in range(0, len(allowed), 900):
        chunk = allowed[start : start + 900]
        phs = []
        for item in chunk:
            params.append(OracleLiteralStr(item))
            phs.append(f"${len(params)}")
        or_groups.append(f"bank_id IN ({', '.join(phs)})")
    return "(" + " OR ".join(or_groups) + ")"


def _oracle_list_where(kind: str, q: str | None, allowed: list[str] | None) -> tuple[str, list[Any]]:
    where_parts = ["kind = $1"]
    params: list[Any] = [kind]
    if q:
        params.append(OracleLiteralStr(q))
        where_parts.append(f"INSTR(LOWER(bank_id), LOWER(${len(params)})) > 0")
    if allowed is not None:
        where_parts.append(_oracle_in_groups(allowed, params))
    return "WHERE " + " AND ".join(where_parts), params


async def _filter_unscoped_rows(rows: list[Any], query: OracleBankListQuery) -> tuple[list[tuple[str, datetime]], int]:
    from ..extensions.operation_validator import KnowledgeBankListContext

    assert query.validator is not None
    kept = await query.validator.filter_knowledge_bank_list(
        KnowledgeBankListContext(
            banks=[{"bank_id": r["bank_id"], "created_at": r["created_at"]} for r in rows],
            request_context=query.request_context,
        )
    )
    page_rows = [(b["bank_id"], b["created_at"]) for b in kept.banks[query.offset : query.offset + query.limit]]
    return page_rows, len(kept.banks)


async def _oracle_list_scoped_rows(
    conn: Any, where_oracle: str, params: list[Any], query: OracleBankListQuery
) -> tuple[list[tuple[str, datetime]], int]:
    rows = await conn.fetch(
        f"SELECT bank_id, created_at, COUNT(*) OVER () AS total "
        f"FROM {fq_table('banks')} {where_oracle} "
        f"ORDER BY created_at DESC, bank_id "
        f"OFFSET ${len(params) + 1} ROWS FETCH NEXT ${len(params) + 2} ROWS ONLY",
        *params,
        query.offset,
        query.limit,
    )
    page_rows = [(r["bank_id"], r["created_at"]) for r in rows]
    if rows:
        return page_rows, int(rows[0]["total"])
    total = int(await conn.fetchval(f"SELECT COUNT(*) FROM {fq_table('banks')} {where_oracle}", *params) or 0)
    return page_rows, total


async def oracle_list_banks(query: OracleBankListQuery) -> tuple[list[tuple[str, datetime]], int]:
    """List knowledge banks on Oracle, applying ``q`` / ``allowed`` / validator filtering."""
    where_oracle, params = _oracle_list_where(query.kind, query.q, query.allowed)
    async with acquire_with_retry(query.backend) as conn:
        if query.scope is None:
            rows = await conn.fetch(
                f"SELECT bank_id, created_at FROM {fq_table('banks')} {where_oracle} ORDER BY created_at DESC, bank_id",
                *params,
            )
            return await _filter_unscoped_rows(rows, query)
        return await _oracle_list_scoped_rows(conn, where_oracle, params, query)


async def _pg_list_scoped_rows(
    conn: Any, where: str, query: OracleBankListQuery
) -> tuple[list[tuple[str, datetime]], int]:
    rows = await conn.fetch(
        f"SELECT bank_id, created_at, count(*) OVER () AS total FROM {fq_table('banks')} {where} "
        "ORDER BY created_at DESC, bank_id LIMIT $4 OFFSET $5",
        query.kind,
        query.q or None,
        query.allowed,
        query.limit,
        query.offset,
    )
    page_rows = [(r["bank_id"], r["created_at"]) for r in rows]
    if rows:
        return page_rows, int(rows[0]["total"])
    total = int(
        await conn.fetchval(
            f"SELECT count(*) FROM {fq_table('banks')} {where}", query.kind, query.q or None, query.allowed
        )
        or 0
    )
    return page_rows, total


async def pg_list_banks(query: OracleBankListQuery) -> tuple[list[tuple[str, datetime]], int]:
    """List knowledge banks on PostgreSQL, applying ``q`` / ``allowed`` / validator filtering."""
    where = (
        "WHERE kind = $1 AND ($2::text IS NULL OR strpos(lower(bank_id), lower($2)) > 0) "
        "AND ($3::text[] IS NULL OR bank_id = ANY($3))"
    )
    async with acquire_with_retry(query.backend) as conn:
        if query.scope is None:
            rows = await conn.fetch(
                f"SELECT bank_id, created_at FROM {fq_table('banks')} {where} ORDER BY created_at DESC, bank_id",
                query.kind,
                query.q or None,
                None,
            )
            return await _filter_unscoped_rows(rows, query)
        return await _pg_list_scoped_rows(conn, where, query)


async def list_banks_for_backend(query: OracleBankListQuery) -> tuple[list[tuple[str, datetime]], int]:
    """Dispatch knowledge-bank listing to the Oracle or PostgreSQL query helper."""
    if getattr(query.backend, "backend_type", None) == "oracle":
        return await oracle_list_banks(query)
    return await pg_list_banks(query)


def _decode_json_object(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        parsed = json.loads(raw)
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


async def oracle_write_overrides(conn: Any, bank_id: str, overrides: KnowledgeBankOverrides, kind: str) -> None:
    """Replace only the knowledge-bank override keys on Oracle without jsonb operators."""
    raw = await conn.fetchval(
        f"SELECT config FROM {fq_table('banks')} WHERE bank_id = $1 AND kind = $2 FOR UPDATE",
        OracleLiteralStr(bank_id),
        kind,
    )
    current = _decode_json_object(raw)
    for field in bank_config.OVERRIDABLE_FIELDS:
        current.pop(bank_config.STORED_PREFIX + field, None)
    current.update(bank_config.to_stored(overrides))
    await conn.execute(
        f"UPDATE {fq_table('banks')} SET config = $1, updated_at = SYSTIMESTAMP WHERE bank_id = $2 AND kind = $3",
        json.dumps(current),
        OracleLiteralStr(bank_id),
        kind,
    )
