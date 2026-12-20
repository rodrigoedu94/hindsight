"""Behavioral regression tests for Oracle UTC datetime normalization at the DB adapter boundary (LIN-536)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from hindsight_api.engine.db.oracle import OracleBackend, OracleConnection, _convert_row_from_oracle
from hindsight_api.engine.db.result import DictResultRow
from hindsight_api.engine.memories.ora import banks as ora_banks
from hindsight_api.engine.memories.ora import reads as ora_reads
from hindsight_api.engine.memories.pg import banks as pg_banks
from hindsight_api.engine.memories.pg import reads as pg_reads
from hindsight_api.engine.memory_engine import MemoryEngine, RefreshTagFiltering


class _FakeOracleCursor:
    """Minimal python-oracledb AsyncCursor stub returning naive datetimes like thin mode."""

    def __init__(
        self,
        *,
        fetchone_results: list[tuple[Any, ...] | None] | None = None,
        fetchall_results: list[list[tuple[Any, ...]]] | None = None,
        description: list[tuple[str]] | None = None,
    ) -> None:
        self._fetchone_results = list(fetchone_results or [])
        self._fetchall_results = list(fetchall_results or [])
        self.description = description or []
        self.arraysize = 500
        self.prefetchrows = 500
        self.executed: list[tuple[str, Any]] = []

    def setinputsizes(self, **_kwargs: Any) -> None:
        return None

    async def execute(self, query: str, params: Any = None) -> None:
        self.executed.append((query, params))

    async def fetchone(self) -> tuple[Any, ...] | None:
        if not self._fetchone_results:
            return None
        return self._fetchone_results.pop(0)

    async def fetchall(self) -> list[tuple[Any, ...]]:
        if not self._fetchall_results:
            return []
        return self._fetchall_results.pop(0)

    def close(self) -> None:
        return None


class _FakeRawOracleConn:
    """Raw connection stub handing out pre-scripted cursors in execution order."""

    def __init__(self, cursors: list[_FakeOracleCursor]) -> None:
        self.version = "23.26.4.1.0"
        self._cursors = list(cursors)

    def cursor(self) -> _FakeOracleCursor:
        return self._cursors.pop(0)


class _SingleConnBackend(OracleBackend):
    """OracleBackend stub yielding one real OracleConnection."""

    def __init__(self, conn: OracleConnection) -> None:
        super().__init__()
        self._conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self._conn


def _make_engine_for_conn(conn: OracleConnection) -> MemoryEngine:
    engine = object.__new__(MemoryEngine)
    backend = _SingleConnBackend(conn)
    engine._get_backend = AsyncMock(return_value=backend)  # type: ignore[method-assign]
    return engine


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("current_seen_naive", "newest_scope_naive", "expected_watermark"),
    [
        # newest_in_scope > current_memory_seen_at: watermark advances to newest_in_scope.
        (
            datetime(2026, 12, 12, 18, 27, 12, 558104),
            datetime(2026, 12, 14, 18, 0, 55, 731767),
            datetime(2026, 12, 14, 18, 0, 55, 731767, tzinfo=timezone.utc),
        ),
        # newest_in_scope <= current_memory_seen_at: watermark clamps at current_memory_seen_at.
        (
            datetime(2026, 12, 14, 18, 0, 55, 731767),
            datetime(2026, 12, 12, 18, 27, 12, 558104),
            datetime(2026, 12, 14, 18, 0, 55, 731767, tzinfo=timezone.utc),
        ),
        # Equal instants stay monotonic and UTC-aware.
        (
            datetime(2026, 12, 14, 12, 0, 0),
            datetime(2026, 12, 14, 12, 0, 0),
            datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc),
        ),
    ],
)
async def test_mental_model_scope_watermark_handles_oracle_naive_timestamps(
    current_seen_naive: datetime,
    newest_scope_naive: datetime,
    expected_watermark: datetime,
) -> None:
    """Reproduce LIN-536: OracleConnection returns naive datetimes for both TIMESTAMPTZ and SYS_EXTRACT_UTC."""
    raw_conn = _FakeRawOracleConn(
        [
            _FakeOracleCursor(fetchone_results=[(current_seen_naive,)]),
            _FakeOracleCursor(fetchone_results=[(newest_scope_naive,)]),
        ]
    )
    engine = _make_engine_for_conn(OracleConnection(raw_conn))

    result = await engine._mental_model_scope_watermark(
        bank_id="ecossistema-ia",
        mental_model_id="mm-1",
        tag_filtering=RefreshTagFiltering(tags=None, tags_match="any", tag_groups=None),
        fact_types=None,
        refresh_cutoff=datetime(2026, 12, 14, 19, 0, 0, tzinfo=timezone.utc),
        created_after=None,
    )

    expected_newest = newest_scope_naive.replace(tzinfo=timezone.utc)
    assert result.newest_in_scope == expected_newest
    assert result.newest_in_scope is not None and result.newest_in_scope.tzinfo == timezone.utc
    assert result.watermark == expected_watermark
    assert result.watermark is not None and result.watermark.tzinfo == timezone.utc


@pytest.mark.asyncio
async def test_mental_model_scope_watermark_handles_empty_scope_and_null_current_seen() -> None:
    """Empty scope yields (None, None); unset last_memory_seen_at adopts newest_in_scope in UTC."""
    empty_raw = _FakeRawOracleConn(
        [
            _FakeOracleCursor(fetchone_results=[(datetime(2026, 12, 12, 18, 0, 0),)]),
            _FakeOracleCursor(fetchone_results=[(None,)]),
        ]
    )
    empty_res = await _make_engine_for_conn(OracleConnection(empty_raw))._mental_model_scope_watermark(
        bank_id="ecossistema-ia",
        mental_model_id="mm-empty",
        tag_filtering=RefreshTagFiltering(tags=None, tags_match="any", tag_groups=None),
        fact_types=None,
        refresh_cutoff=datetime(2026, 12, 14, 19, 0, 0, tzinfo=timezone.utc),
        created_after=None,
    )
    assert empty_res.newest_in_scope is None
    assert empty_res.watermark is None

    newest_naive = datetime(2026, 12, 14, 18, 0, 0)
    first_raw = _FakeRawOracleConn(
        [
            _FakeOracleCursor(fetchone_results=[(None,)]),
            _FakeOracleCursor(fetchone_results=[(newest_naive,)]),
        ]
    )
    first_res = await _make_engine_for_conn(OracleConnection(first_raw))._mental_model_scope_watermark(
        bank_id="ecossistema-ia",
        mental_model_id="mm-first",
        tag_filtering=RefreshTagFiltering(tags=None, tags_match="any", tag_groups=None),
        fact_types=None,
        refresh_cutoff=datetime(2026, 12, 14, 19, 0, 0, tzinfo=timezone.utc),
        created_after=None,
    )
    expected = datetime(2026, 12, 14, 18, 0, 0, tzinfo=timezone.utc)
    assert first_res.newest_in_scope == expected
    assert first_res.watermark == expected


@pytest.mark.asyncio
async def test_oracle_connection_normalizes_naive_datetimes_across_fetch_methods() -> None:
    """fetch, fetchrow, fetchval, and RETURNING all attach UTC to naive datetimes without altering aware/date/None."""
    naive_dt = datetime(2026, 12, 14, 10, 30, 0)
    aware_utc = datetime(2026, 12, 14, 11, 0, 0, tzinfo=timezone.utc)
    aware_offset = datetime(2026, 12, 14, 13, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    plain_date = date(2026, 12, 14)

    cols = [("NAIVE_TS",), ("AWARE_UTC",), ("AWARE_OFF",), ("PLAIN_DATE",), ("EMPTY_TS",)]
    row = (naive_dt, aware_utc, aware_offset, plain_date, None)

    raw_conn = _FakeRawOracleConn(
        [
            _FakeOracleCursor(fetchall_results=[[row]], description=cols),
            _FakeOracleCursor(fetchone_results=[row], description=cols),
            _FakeOracleCursor(fetchone_results=[(naive_dt,)]),
            _FakeOracleCursor(fetchone_results=[(aware_utc,)]),
            _FakeOracleCursor(fetchone_results=[(None,)]),
            _FakeOracleCursor(fetchone_results=[(plain_date,)]),
        ]
    )
    conn = OracleConnection(raw_conn)

    fetched = await conn.fetch("SELECT 1 FROM DUAL")
    assert fetched[0]["naive_ts"] == datetime(2026, 12, 14, 10, 30, 0, tzinfo=timezone.utc)
    assert fetched[0]["aware_utc"] is aware_utc
    assert fetched[0]["aware_off"] is aware_offset
    assert fetched[0]["plain_date"] == plain_date
    assert type(fetched[0]["plain_date"]) is date
    assert fetched[0]["empty_ts"] is None

    fetched_row = await conn.fetchrow("SELECT 1 FROM DUAL")
    assert fetched_row is not None
    assert fetched_row["naive_ts"] == datetime(2026, 12, 14, 10, 30, 0, tzinfo=timezone.utc)
    assert fetched_row["aware_off"] is aware_offset

    assert await conn.fetchval("SELECT SYSTIMESTAMP FROM DUAL") == datetime(
        2026, 12, 14, 10, 30, 0, tzinfo=timezone.utc
    )
    assert await conn.fetchval("SELECT SYSTIMESTAMP FROM DUAL") is aware_utc
    assert await conn.fetchval("SELECT NULL FROM DUAL") is None
    scalar_date = await conn.fetchval("SELECT DATE '2026-12-14' FROM DUAL")
    assert scalar_date == plain_date
    assert type(scalar_date) is date

    converted = _convert_row_from_oracle(["updated_at", "event_date"], (naive_dt, aware_offset))
    assert converted[0] == datetime(2026, 12, 14, 10, 30, 0, tzinfo=timezone.utc)
    assert converted[1] is aware_offset

    ret_naive = await OracleConnection._convert_returning_value("updated_at", naive_dt)
    assert ret_naive == datetime(2026, 12, 14, 10, 30, 0, tzinfo=timezone.utc)
    ret_aware = await OracleConnection._convert_returning_value("updated_at", aware_offset)
    assert ret_aware is aware_offset


@pytest.mark.asyncio
async def test_all_oracle_sys_extract_utc_watermark_queries_normalize_naive_results() -> None:
    """Every audited SYS_EXTRACT_UTC watermark helper (ora and pg Oracle paths) yields UTC-aware datetimes."""
    naive = datetime(2026, 12, 14, 6, 15, 0)
    expected = datetime(2026, 12, 14, 6, 15, 0, tzinfo=timezone.utc)
    aware_until = datetime(2026, 12, 15, tzinfo=timezone.utc)

    conn = MagicMock()
    conn.backend_type = "oracle"
    conn.fetchval = AsyncMock(return_value=naive)
    conn.fetch = AsyncMock(return_value=[DictResultRow({"bank_id": "b1", "last_fact_at": naive})])

    assert (
        await ora_reads.newest_memory_updated_at(conn=conn, fq_table=lambda t: t, bank_id="b1", until=aware_until)
        == expected
    )
    assert await ora_reads.latest_memory_write_at(conn=conn, fq_table=lambda t: t, bank_id="b1") == expected
    assert (
        await pg_reads.newest_memory_updated_at(conn=conn, fq_table=lambda t: t, bank_id="b1", until=aware_until)
        == expected
    )
    assert await pg_reads.latest_memory_write_at(conn=conn, fq_table=lambda t: t, bank_id="b1") == expected

    ora_listed = await ora_banks.list_bank_rows(conn=conn, fq_table=lambda t: t, where_clause="", params=[])
    ora_paged = await ora_banks.bank_page_rows(conn=conn, fq_table=lambda t: t, bank_ids=["b1"], sql_owned=["b1"])
    pg_listed = await pg_banks.list_bank_rows(conn=conn, fq_table=lambda t: t, where_clause="", params=[])
    pg_paged = await pg_banks.bank_page_rows(conn=conn, fq_table=lambda t: t, bank_ids=["b1"], sql_owned=["b1"])

    for rows in (ora_listed, ora_paged, pg_listed, pg_paged):
        assert rows[0]["last_fact_at"] == expected
        assert rows[0]["last_fact_at"].tzinfo == timezone.utc

    # Edge case: None and already-aware values pass through safely.
    conn.fetchval = AsyncMock(return_value=None)
    assert (
        await ora_reads.newest_memory_updated_at(conn=conn, fq_table=lambda t: t, bank_id="b1", until=aware_until)
        is None
    )
    assert await ora_reads.latest_memory_write_at(conn=conn, fq_table=lambda t: t, bank_id="b1") is None
    assert (
        await pg_reads.newest_memory_updated_at(conn=conn, fq_table=lambda t: t, bank_id="b1", until=aware_until)
        is None
    )
    assert await pg_reads.latest_memory_write_at(conn=conn, fq_table=lambda t: t, bank_id="b1") is None

    aware = datetime(2026, 12, 14, 9, 0, 0, tzinfo=timezone.utc)
    conn.fetchval = AsyncMock(return_value=aware)
    assert (
        await ora_reads.newest_memory_updated_at(conn=conn, fq_table=lambda t: t, bank_id="b1", until=aware_until)
        is aware
    )
    assert (
        await pg_reads.newest_memory_updated_at(conn=conn, fq_table=lambda t: t, bank_id="b1", until=aware_until)
        is aware
    )
