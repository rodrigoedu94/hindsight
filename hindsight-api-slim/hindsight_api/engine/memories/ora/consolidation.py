"""Oracle-compatible consolidation fold operations."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from ...db._oracle_helpers import lock_rows_in_id_order

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...consolidation.consolidator import _TemporalBounds


@dataclass(frozen=True)
class _MergedSources:
    """Result of folding incoming source UUIDs onto an observation's existing sources."""

    merged: list[uuid.UUID]
    new_only: list[uuid.UUID]


@dataclass(frozen=True)
class _FoldDates:
    """The dates a fold widens its target observation toward (naive Oracle values read as UTC)."""

    event_date: datetime | None
    occurred_start: datetime | None
    occurred_end: datetime | None
    mentioned_at: datetime | None

    @classmethod
    def from_bounds(cls, bounds: _TemporalBounds) -> _FoldDates:
        return cls(
            event_date=_utc_dt(bounds.event_date),
            occurred_start=_utc_dt(bounds.occurred_start),
            occurred_end=_utc_dt(bounds.occurred_end),
            mentioned_at=_utc_dt(bounds.mentioned_at),
        )

    @classmethod
    def from_row(cls, row: Any) -> _FoldDates:
        return cls(
            event_date=_utc_dt(row["event_date"]),
            occurred_start=_utc_dt(row["occurred_start"]),
            occurred_end=_utc_dt(row["occurred_end"]),
            mentioned_at=_utc_dt(row["mentioned_at"]),
        )


@dataclass(frozen=True)
class _FoldWrite:
    """One fold into ``target_id``: its new text, merged sources and widened dates."""

    target_id: uuid.UUID
    bank_id: str
    merged_text: str
    sources: _MergedSources
    dates: _FoldDates


@dataclass(frozen=True)
class _BankRows:
    """``memory_units`` rows of one bank, read and locked on the caller's connection."""

    conn: Any
    table: str
    bank_id: str


@dataclass(frozen=True)
class _LockedPair:
    """An observation and its twin, both locked ``FOR UPDATE`` on the caller's transaction."""

    obs: Any
    twin: Any


def _decoded_list(value: Any) -> list[Any]:
    """Decode an Oracle JSON CLOB, or pass a decoded sequence through, as a list; [] otherwise."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return []
    return list(value) if isinstance(value, (list, tuple, set)) else []


def _as_uuid(item: Any) -> uuid.UUID | None:
    if isinstance(item, uuid.UUID):
        return item
    try:
        return uuid.UUID(str(item))
    except (ValueError, AttributeError, TypeError):
        return None


def _uuid_list(value: Any) -> list[uuid.UUID]:
    """Normalize an Oracle JSON CLOB or decoded list into UUIDs, dropping unparsable items."""
    parsed = (_as_uuid(item) for item in _decoded_list(value))
    return [uid for uid in parsed if uid is not None]


def _merge_source_uuids(existing: Any, additions: list[uuid.UUID]) -> _MergedSources:
    """Merge ``additions`` onto ``existing`` preserving order."""
    existing_uuids = _uuid_list(existing)
    existing_set = set(existing_uuids)
    merged = list(dict.fromkeys([*existing_uuids, *additions]))
    new_only = [sid for sid in merged if sid not in existing_set]
    return _MergedSources(merged=merged, new_only=new_only)


def _tag_set(value: Any) -> set[str]:
    """Normalize an Oracle JSON CLOB or decoded tag list into a set of strings."""
    return {str(item) for item in _decoded_list(value) if item is not None}


def _row_tags_or_unset(row: Any) -> tuple[bool, set[str]]:
    try:
        return True, _tag_set(row["tags"])
    except (AttributeError, KeyError, TypeError):
        return False, set()


def _tags_match_locked_pair(pair: _LockedPair, expected_tags: list[str] | None) -> bool:
    has_obs_tags, obs_tags = _row_tags_or_unset(pair.obs)
    has_twin_tags, twin_tags = _row_tags_or_unset(pair.twin)
    if expected_tags is None:
        return not (has_obs_tags and has_twin_tags) or obs_tags == twin_tags
    if not has_obs_tags or not has_twin_tags:
        return False
    expected_set = set(expected_tags)
    return obs_tags == expected_set and twin_tags == expected_set


def _locked_pair_matches(
    pair: _LockedPair, observation_text: str, twin_text: str, expected_tags: list[str] | None
) -> bool:
    if pair.obs["text"] != observation_text or pair.twin["text"] != twin_text:
        return False
    return _tags_match_locked_pair(pair, expected_tags)


def _row_matches(row: Any, expected_text: str, expected_tags: list[str] | None) -> bool:
    """The locked target still holds ``expected_text`` (and ``expected_tags`` when supplied)."""
    if row is None or row["text"] != expected_text:
        return False
    return expected_tags is None or _tag_set(row["tags"]) == set(expected_tags)


def _utc_dt(value: datetime | None) -> datetime | None:
    """Attach explicit UTC tzinfo to naive datetimes returned by Oracle."""
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


async def _sync_observation_sources(
    *,
    conn,
    fq_table: Callable[[str], str],
    observation_id: uuid.UUID,
    source_ids: list[uuid.UUID],
) -> None:
    if not source_ids:
        return
    await conn.executemany(
        f"""
        INSERT INTO {fq_table("observation_sources")} (observation_id, source_id)
        VALUES ($1, $2)
        ON CONFLICT (observation_id, source_id) DO NOTHING
        """,
        [(observation_id, sid) for sid in source_ids],
    )


async def _apply_fold(conn, fq_table: Callable[[str], str], write: _FoldWrite) -> bool:
    """Write ``write`` into its target and append the new postings; False when the row is gone.

    Dates widen via Oracle-safe ``COALESCE(LEAST/GREATEST(...))``.
    """
    updated_rows = await conn.execute_rows_affected(
        f"""
        UPDATE {fq_table("memory_units")}
        SET text = $1,
            source_memory_ids = $2,
            proof_count = $3,
            event_date = COALESCE(LEAST(event_date, COALESCE($6, event_date)), $6),
            occurred_start = COALESCE(LEAST(occurred_start, COALESCE($7, occurred_start)), $7),
            occurred_end = COALESCE(GREATEST(occurred_end, COALESCE($8, occurred_end)), $8),
            mentioned_at = COALESCE(GREATEST(mentioned_at, COALESCE($9, mentioned_at)), $9),
            updated_at = now()
        WHERE id = $4 AND bank_id = $5
        """,
        write.merged_text,
        write.sources.merged,
        len(write.sources.merged),
        write.target_id,
        write.bank_id,
        write.dates.event_date,
        write.dates.occurred_start,
        write.dates.occurred_end,
        write.dates.mentioned_at,
    )
    if updated_rows == 0:
        return False
    await _sync_observation_sources(
        conn=conn, fq_table=fq_table, observation_id=write.target_id, source_ids=write.sources.new_only
    )
    return True


async def fold_sources_into_observation(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    observation_id: str,
    expected_text: str,
    merged_text: str,
    source_memory_ids: list[uuid.UUID],
    bounds: _TemporalBounds,
    expected_tags: list[str] | None = None,
) -> bool:
    """Oracle-safe fold of ``source_memory_ids``, ``merged_text`` and ``bounds`` into an observation.

    Locks the target row ``FOR UPDATE`` and checks ``expected_text`` (and ``expected_tags`` when
    supplied) in Python rather than in SQL ``WHERE text = :bind`` (which raises ORA-00932 on CLOB
    columns), merges ``source_memory_ids`` in Python instead of PG ``unnest``/``array_agg``, widens
    dates via Oracle-safe ``COALESCE(LEAST/GREATEST(...))``, and appends new postings to
    ``observation_sources``.
    """
    obs_uuid = uuid.UUID(observation_id)
    row = await conn.fetchrow(
        f"SELECT text, source_memory_ids, tags FROM {fq_table('memory_units')} "
        "WHERE id = $1 AND bank_id = $2 FOR UPDATE",
        obs_uuid,
        bank_id,
    )
    if not _row_matches(row, expected_text, expected_tags):
        return False
    write = _FoldWrite(
        target_id=obs_uuid,
        bank_id=bank_id,
        merged_text=merged_text,
        sources=_merge_source_uuids(row["source_memory_ids"], source_memory_ids),
        dates=_FoldDates.from_bounds(bounds),
    )
    return await _apply_fold(conn, fq_table, write)


async def _observation_sources(rows: _BankRows, obs_uuid: uuid.UUID, observation_text: str) -> list[uuid.UUID]:
    """The observation's source ids, or [] when it is gone or its text changed."""
    row = await rows.conn.fetchrow(
        f"SELECT text, source_memory_ids FROM {rows.table} WHERE id = $1 AND bank_id = $2", obs_uuid, rows.bank_id
    )
    if row is None or row["text"] != observation_text:
        return []
    return _uuid_list(row["source_memory_ids"])


async def _lock_live_sources(rows: _BankRows, sources: list[uuid.UUID]) -> set[str]:
    """Lock ``sources`` one-by-one in ascending id order via PL/SQL (#7388); the ids still present."""
    ordered_sources = sorted(set(sources), key=lambda uid: uid.bytes)
    await lock_rows_in_id_order(rows.conn, rows.table, [str(uid) for uid in ordered_sources])
    live_rows = await rows.conn.fetch(
        f"SELECT id FROM {rows.table} WHERE id = ANY($1::uuid[]) AND bank_id = $2", ordered_sources, rows.bank_id
    )
    return {str(r["id"]) for r in live_rows}


async def _lock_pair(rows: _BankRows, obs_uuid: uuid.UUID, twin_uuid: uuid.UUID) -> _LockedPair | None:
    """Lock the observation and its twin in ``ORDER BY id`` order; None when either is gone."""
    await lock_rows_in_id_order(rows.conn, rows.table, sorted({str(obs_uuid), str(twin_uuid)}))
    locked_rows = await rows.conn.fetch(
        f"SELECT id, text, source_memory_ids, tags, event_date, occurred_start, occurred_end, mentioned_at "
        f"FROM {rows.table} WHERE bank_id = $1 AND id IN ($2, $3) ORDER BY id",
        rows.bank_id,
        obs_uuid,
        twin_uuid,
    )
    rows_by_id = {str(r["id"]): r for r in locked_rows}
    obs_locked = rows_by_id.get(str(obs_uuid))
    twin_locked = rows_by_id.get(str(twin_uuid))
    if obs_locked is None or twin_locked is None:
        return None
    return _LockedPair(obs=obs_locked, twin=twin_locked)


async def fold_observation_into_twin(
    *,
    conn,
    fq_table: Callable[[str], str],
    bank_id: str,
    observation_id: str,
    observation_text: str,
    twin_id: str,
    twin_text: str,
    merged_text: str,
    expected_tags: list[str] | None = None,
) -> bool:
    """Oracle-safe fold of an observation's live sources and dates into its twin.

    Keeps the sources-before-observations lock order, locks both observation rows in ``ORDER BY id``
    order, compares CLOB ``text`` values in Python, merges sources without ``unnest``/``UPDATE FROM``,
    and appends new postings to ``observation_sources``.
    """
    rows = _BankRows(conn=conn, table=fq_table("memory_units"), bank_id=bank_id)
    obs_uuid = uuid.UUID(observation_id)
    twin_uuid = uuid.UUID(twin_id)

    sources = await _observation_sources(rows, obs_uuid, observation_text)
    if not sources:
        return False
    live = await _lock_live_sources(rows, sources)
    if not any(str(mid) in live for mid in sources):
        return False

    pair = await _lock_pair(rows, obs_uuid, twin_uuid)
    if pair is None or not _locked_pair_matches(pair, observation_text, twin_text, expected_tags):
        return False
    live_u_sources = [mid for mid in _uuid_list(pair.obs["source_memory_ids"]) if str(mid) in live]
    if not live_u_sources:
        return False

    write = _FoldWrite(
        target_id=twin_uuid,
        bank_id=bank_id,
        merged_text=merged_text,
        sources=_merge_source_uuids(pair.twin["source_memory_ids"], live_u_sources),
        dates=_FoldDates.from_row(pair.obs),
    )
    return await _apply_fold(conn, fq_table, write)
