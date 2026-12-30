"""SQL dialect helpers and persistence queries for sessions and session_moments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from pydantic import BaseModel

from ..db.oracle import OracleClobStr
from ..db_utils import escape_like
from ..schema import fq_table
from ._messages import NOTE_SEARCH_RE, VERDICTS
from .models import MomentRecord, ThoughtCount, ThoughtLog
from .saving import is_oracle, lit, lit_opt, lit_pair, session_update_binds
from .turns import EPOCH, epoch_bucket_sql


@dataclass(frozen=True)
class SessionKey:
    """Bank and session identifier pair."""

    bank_id: str
    session_id: str


@dataclass(frozen=True)
class SessionInsert:
    """Initial row values for inserting a session on first sight."""

    document_id: str
    settings_json: str
    metadata_json: str


@dataclass(frozen=True)
class AppendRowUpdate:
    """Session row fields written at the end of an append transaction."""

    state_json: str
    settings_json: str
    metadata_json: str
    last_seq: int
    state_changed: bool
    file_changed: bool
    fresh_count: int
    acked: int
    verdicts_json: str
    turns_since_save: int
    last_turn_end: str | None
    has_pending: bool
    request_file: str | None


@dataclass(frozen=True, kw_only=True)
class TurnRange:
    """Inclusive sequence bounds and page size for reading session turns."""

    from_seq: int = 1
    to_seq: int | None = None
    limit: int = 100


@dataclass(frozen=True)
class SessionListQuery:
    """Filters and pagination applied to a bank's sessions."""

    limit: int = 50
    offset: int = 0

    q: str | None = None
    start: datetime | None = None
    end: datetime | None = None


def _oracle(conn: Any) -> bool:
    return is_oracle(conn)


def _json_part(conn: Any, column: str, key: str) -> str:
    """SQL for one key of a JSON column as JSON (PG ``col->'key'``, Oracle ``JSON_QUERY``)."""
    if _oracle(conn):
        return f"JSON_QUERY({column}, '$.{key}' RETURNING CLOB)"
    return f"{column}->'{key}'"


def _json_text(conn: Any, column: str, key: str) -> str:
    """SQL for one key of a JSON column as text (PG ``col->>'key'``, Oracle CLOB ``JSON_VALUE``)."""
    if _oracle(conn):
        return f"JSON_VALUE({column}, '$.{key}' RETURNING CLOB)"
    return f"{column}->>'{key}'"


def _json_of(item: BaseModel) -> str:
    return item.model_dump_json(exclude_none=True)


def summary_columns(conn: Any) -> str:
    return (
        "session_id, document_id, settings, metadata, "
        f"{_json_part(conn, 'watch_state', 'pending')} AS pending, message_count, "
        "outcomes, thought_count, verdicts, last_seq, saved_seq, "
        "acked_thought, checking_since, created_at, last_event_at"
    )


def poll_select_sql(conn: Any) -> str:
    return f"""
        SELECT acked_thought, settings, {_json_part(conn, "watch_state", "pending")} AS pending,
               checking_since
        FROM {fq_table("sessions")} WHERE bank_id = $1 AND session_id = $2"""


def verdict_sum_sql(conn: Any, verdict: str) -> str:
    if _oracle(conn):
        return f"COALESCE(SUM(JSON_VALUE(verdicts, '$.{verdict}' RETURNING NUMBER)), 0)"
    return f"COALESCE(SUM((verdicts->>'{verdict}')::int), 0)"


async def add_moments(conn: Any, key: SessionKey, records: list[MomentRecord], note: ThoughtLog | None = None) -> None:
    """Insert moment rows numbered from the session's last seq; ``note`` attaches to the last row."""
    if not records:
        return
    lit_bank_id, lit_session_id = lit_pair(conn, key.bank_id, key.session_id)
    last = await conn.fetchval(
        f"SELECT MAX(seq) FROM {fq_table('session_moments')} WHERE bank_id = $1 AND session_id = $2",
        lit_bank_id,
        lit_session_id,
    )
    for idx, record in enumerate(records):
        attached = note if idx == len(records) - 1 else None
        await conn.execute(
            f"""
            INSERT INTO {fq_table("session_moments")}
                (bank_id, session_id, seq, at, thought_seq, thought_number, record, thought)
            VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb)
            """,
            lit_bank_id,
            lit_session_id,
            int(last or 0) + idx + 1,
            record.at,
            attached.seq if attached else None,
            attached.number if attached else None,
            _json_of(record),
            _json_of(attached) if attached else None,
        )


async def record_moments(
    conn: Any, key: SessionKey, records: list[MomentRecord], note: ThoughtLog | None = None
) -> None:
    """Update outcome counts on the locked session row and insert corresponding moment rows."""
    lit_bank_id, lit_session_id = lit_pair(conn, key.bank_id, key.session_id)
    raw = await conn.fetchval(
        f"SELECT outcomes FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2",
        lit_bank_id,
        lit_session_id,
    )
    outcomes: dict[str, int] = conn.parse_json(raw) or {}
    for record in records:
        outcomes[record.outcome] = outcomes.get(record.outcome, 0) + 1
    await conn.execute(
        f"UPDATE {fq_table('sessions')} SET outcomes = $3::jsonb WHERE bank_id = $1 AND session_id = $2",
        lit_bank_id,
        lit_session_id,
        json.dumps(outcomes),
    )
    await add_moments(conn, key, records, note)


async def load_thoughts(conn: Any, key: SessionKey, *, after: int = 0, lock: bool = False) -> list[ThoughtLog]:
    """Load a session's thoughts after ``after``, oldest first, optionally locking rows FOR UPDATE."""
    rows = await conn.fetch(
        f"""
        SELECT thought FROM {fq_table("session_moments")}
        WHERE bank_id = $1 AND session_id = $2 AND thought_seq > $3 ORDER BY thought_seq{" FOR UPDATE" if lock else ""}
        """,
        *lit_pair(conn, key.bank_id, key.session_id),
        after,
    )
    return [ThoughtLog.model_validate(conn.parse_json(r["thought"])) for r in rows]


async def load_recent_thoughts(conn: Any, key: SessionKey, since: datetime) -> list[ThoughtLog]:
    rows = await conn.fetch(
        f"""
        SELECT thought FROM {fq_table("session_moments")}
        WHERE bank_id = $1 AND session_id = $2 AND thought_seq IS NOT NULL AND at >= $3 ORDER BY thought_seq
        """,
        *lit_pair(conn, key.bank_id, key.session_id),
        since,
    )
    return [ThoughtLog.model_validate(conn.parse_json(r["thought"])) for r in rows]


async def load_thoughts_numbered(conn: Any, bank_id: str, numbers: list[int], session_id: str) -> list[ThoughtLog]:
    """The session's thoughts by their bank-wide number. Never another session's: sessions are independent."""
    if not numbers:
        return []
    marks = ", ".join(f"${i + 3}" for i in range(len(numbers)))
    rows = await conn.fetch(
        f"SELECT thought FROM {fq_table('session_moments')}"
        f" WHERE bank_id = $1 AND session_id = $2 AND thought_number IN ({marks})",
        *lit_pair(conn, bank_id, session_id),
        *numbers,
    )
    return [ThoughtLog.model_validate(conn.parse_json(r["thought"])) for r in rows]


async def fetch_thought_counts(
    conn: Any,
    bank_id: str,
    session_id: str | None,
    *,
    start: datetime | None,
    end: datetime | None,
    bucket_minutes: int,
) -> list[ThoughtCount]:
    verdict = "JSON_VALUE(thought, '$.feedback.verdict')" if _oracle(conn) else "thought->'feedback'->>'verdict'"
    bucket = epoch_bucket_sql(conn, "at", bucket_minutes * 60)
    where = "bank_id = $1 AND thought_seq IS NOT NULL"
    args: list[Any] = [lit(conn, bank_id)]
    session = None if session_id is None else lit(conn, session_id)
    for column, op, value in (("session_id", "=", session), ("at", ">=", start), ("at", "<", end)):
        if value is not None:
            args.append(value)
            where += f" AND {column} {op} ${len(args)}"
    rows = await conn.fetch(
        f"""
        SELECT {bucket} AS bucket, {verdict} AS verdict, COUNT(*) AS n FROM {fq_table("session_moments")}
        WHERE {where} GROUP BY {bucket}, {verdict} ORDER BY {bucket}
        """,
        *args,
    )
    return [
        ThoughtCount(
            at=EPOCH + timedelta(minutes=bucket_minutes) * int(r["bucket"]),
            verdict=r["verdict"] if r["verdict"] in VERDICTS else None,
            count=int(r["n"]),
        )
        for r in rows
    ]


async def save_thoughts(conn: Any, key: SessionKey, notes: list[ThoughtLog]) -> None:
    lit_bank_id, lit_session_id = lit_pair(conn, key.bank_id, key.session_id)
    for note in notes:
        await conn.execute(
            f"""
            UPDATE {fq_table("session_moments")} SET thought = $4::jsonb
            WHERE bank_id = $1 AND session_id = $2 AND thought_seq = $3
            """,
            lit_bank_id,
            lit_session_id,
            note.seq,
            _json_of(note),
        )


async def load_recent_moments(conn: Any, key: SessionKey, limit: int) -> list[MomentRecord]:
    rows = await conn.fetch(
        f"""
        SELECT record FROM {fq_table("session_moments")}
        WHERE bank_id = $1 AND session_id = $2 ORDER BY seq DESC LIMIT {limit}
        """,
        *lit_pair(conn, key.bank_id, key.session_id),
    )
    return [MomentRecord.model_validate(conn.parse_json(r["record"])) for r in reversed(rows)]


async def insert_session_row(conn: Any, lit_ids: tuple[str, str, str], payload: SessionInsert) -> None:
    lit_bank_id, lit_session_id, lit_document_id = lit_ids
    await conn.execute(
        f"""
        INSERT INTO {fq_table("sessions")}
            (bank_id, session_id, document_id, settings, metadata)
        VALUES ($1, $2, $3, $4::jsonb, $5::jsonb)
        ON CONFLICT DO NOTHING
        """,
        lit_bank_id,
        lit_session_id,
        lit_document_id,
        payload.settings_json,
        payload.metadata_json,
    )


async def lock_session_for_append(conn: Any, lit_bank_id: str, lit_session_id: str) -> Any:
    return await conn.fetchrow(
        f"""
        SELECT settings, metadata, watch_state, request_file, verdicts, acked_thought, checking_since,
               last_turn_end, turns_since_save, last_seq, saved_seq
        FROM {fq_table("sessions")}
        WHERE bank_id = $1 AND session_id = $2
        FOR UPDATE
        """,
        lit_bank_id,
        lit_session_id,
    )


async def update_session_after_append(
    conn: Any, lit_bank_id: str, lit_session_id: str, update: AppendRowUpdate
) -> None:
    watch_bind, file_bind = session_update_binds(conn)
    await conn.execute(
        f"""
        UPDATE {fq_table("sessions")}
        SET watch_state = CASE WHEN $7 = 1 THEN {watch_bind} ELSE watch_state END,
            settings = $4::jsonb, metadata = $5::jsonb, last_seq = $6,
            request_file = CASE WHEN $8 = 1 THEN {file_bind} ELSE request_file END,
            message_count = message_count + $9, acked_thought = $10,
            verdicts = $11::jsonb, turns_since_save = $12, last_turn_end = $13,
            last_event_at = CASE WHEN $9 > 0 THEN now() ELSE last_event_at END,
            pending_since = CASE WHEN $14 = 1 THEN COALESCE(pending_since, now()) ELSE NULL END,
            updated_at = now()
        WHERE bank_id = $1 AND session_id = $2
        """,
        lit_bank_id,
        lit_session_id,
        update.state_json,
        update.settings_json,
        update.metadata_json,
        update.last_seq,
        1 if update.state_changed else 0,
        1 if update.file_changed else 0,
        update.fresh_count,
        update.acked,
        update.verdicts_json,
        update.turns_since_save,
        lit_opt(conn, update.last_turn_end),
        1 if update.has_pending else 0,
        lit_opt(conn, update.request_file),
    )


async def update_acked_thought(conn: Any, key: SessionKey, acked: int) -> None:
    await conn.execute(
        f"""
        UPDATE {fq_table("sessions")} SET acked_thought = GREATEST(acked_thought, $3)
        WHERE bank_id = $1 AND session_id = $2
        """,
        *lit_pair(conn, key.bank_id, key.session_id),
        acked,
    )


async def lock_session_for_check(conn: Any, key: SessionKey) -> Any:
    return await conn.fetchrow(
        f"""
        SELECT watch_state, request_file, pending_since, last_event_at, now() AS db_now
        FROM {fq_table("sessions")}
        WHERE bank_id = $1 AND session_id = $2 FOR UPDATE
        """,
        *lit_pair(conn, key.bank_id, key.session_id),
    )


async def update_session_after_take(
    conn: Any, key: SessionKey, state_json: str, checking_since: datetime | None
) -> None:
    await conn.execute(
        f"""
        UPDATE {fq_table("sessions")}
        SET watch_state = $3::jsonb, checking_since = $4, pending_since = NULL
        WHERE bank_id = $1 AND session_id = $2
        """,
        *lit_pair(conn, key.bank_id, key.session_id),
        state_json,
        checking_since,
    )


async def lock_session_for_commit(conn: Any, key: SessionKey) -> Any:
    return await conn.fetchrow(
        f"""
        SELECT watch_state, thought_count FROM {fq_table("sessions")}
        WHERE bank_id = $1 AND session_id = $2 FOR UPDATE
        """,
        *lit_pair(conn, key.bank_id, key.session_id),
    )


async def update_session_after_check(conn: Any, key: SessionKey, state_json: str, thought_number: int) -> None:
    await conn.execute(
        f"""
        UPDATE {fq_table("sessions")}
        SET watch_state = $3::jsonb, checking_since = NULL,
            thought_count = thought_count + $4, last_thought_number = GREATEST(last_thought_number, $5),
            updated_at = now()
        WHERE bank_id = $1 AND session_id = $2
        """,
        *lit_pair(conn, key.bank_id, key.session_id),
        state_json,
        1 if thought_number else 0,
        thought_number,
    )


async def load_session_document_id(conn: Any, key: SessionKey) -> str | None:
    return await conn.fetchval(
        f"SELECT document_id FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2",
        *lit_pair(conn, key.bank_id, key.session_id),
    )


def _searched_thought_number(q: str, *, oracle: bool) -> int | None:
    match = NOTE_SEARCH_RE.fullmatch(q.strip())
    if not match:
        return None
    # Oracle stores NUMBER(10), PostgreSQL stores INTEGER. Leading zeros can exceed Python's int-string limit.
    maximum = 9_999_999_999 if oracle else 2_147_483_647
    number = 0
    for digit in match[1]:
        number = number * 10 + int(digit)
        if number > maximum:
            return None
    return number


def _append_query_filter(where: str, args: list[Any], q: str, *, oracle: bool) -> str:
    pattern = f"%{escape_like(q.lower())}%"
    size = len(pattern.encode()) if oracle else 0
    if size > 32_767:
        # Oracle rejects longer LIKE patterns (ORA-22828). They cannot match a 256-character ID.
        where += " AND (1 = 0"
    else:
        # With a VARCHAR2 left operand Oracle converts a CLOB pattern back to CHAR (ORA-22835).
        column = "TO_CLOB(LOWER(session_id))" if size > 4_000 else "LOWER(session_id)"
        args.append(OracleClobStr(pattern) if size > 4_000 else pattern)
        where += f" AND ({column} LIKE ${len(args)} ESCAPE '!'"
    if (number := _searched_thought_number(q, oracle=oracle)) is not None:
        args.append(number)
        where += (
            f" OR EXISTS (SELECT 1 FROM {fq_table('session_moments')} c WHERE c.bank_id = $1"
            f" AND c.session_id = {fq_table('sessions')}.session_id AND c.thought_number = ${len(args)})"
        )
    return where + ")"


def build_list_where(bank_id: str, flt: SessionListQuery, *, oracle: bool = False) -> tuple[str, list[Any]]:
    where = "bank_id = $1"
    args: list[Any] = [bank_id]
    if flt.q:
        where = _append_query_filter(where, args, flt.q, oracle=oracle)
    if flt.start is not None:
        args.append(flt.start)
        where += f" AND updated_at >= ${len(args)}"
    if flt.end is not None:
        args.append(flt.end)
        where += f" AND updated_at < ${len(args)}"
    return where, args


async def fetch_session_list(conn: Any, bank_id: str, flt: SessionListQuery) -> tuple[Any, list[Any]]:
    where, args = build_list_where(bank_id, flt, oracle=_oracle(conn))
    bind_args = [lit(conn, bank_id), *args[1:]]
    verdict_cols = ", ".join(f"{verdict_sum_sql(conn, v)} AS {v}" for v in VERDICTS)
    agg = await conn.fetchrow(
        f"SELECT COUNT(*) AS n, COALESCE(SUM(thought_count), 0) AS thoughts, {verdict_cols}"
        f" FROM {fq_table('sessions')} WHERE {where}",
        *bind_args,
    )
    rows = await conn.fetch(
        f"""
        SELECT {summary_columns(conn)} FROM {fq_table("sessions")} WHERE {where}
        ORDER BY updated_at DESC LIMIT ${len(bind_args) + 1} OFFSET ${len(bind_args) + 2}
        """,
        *bind_args,
        flt.limit,
        flt.offset,
    )
    return agg, rows
