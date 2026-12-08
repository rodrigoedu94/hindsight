"""Oracle pipelining for recall's independent read-only arms (python-oracledb ``run_pipeline``).

The dense (semantic + Oracle Text) arm and the temporal arm keep their own SQL and
post-processing. Each one receives a lane that looks like a connection; the statements the
lanes ask for at the same time are sent as one pipeline on the single held connection.

Only for read-only statements: a statement that fails in the pipeline, or a pipeline that
fails as a whole, is run again through ``OracleConnection.fetch``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from ...db.oracle import (
    OracleConnection,
    _convert_row_from_oracle,
    _import_oracledb,
    _oracle_fetch_tuning,
    _rewrite_pg_to_oracle,
)
from ...db.result import DictResultRow as ResultRow
from ..base import SemanticBm25Result

logger = logging.getLogger(__name__)

# A pipeline operation has no cursor to call ``setinputsizes`` on, so text that
# ``fetch`` would bind as a CLOB because of its length stays on the sequential path.
_VARCHAR_BIND_LIMIT = 4000

Arm = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class DenseArms:
    """Results of the arms that run on recall's held connection."""

    semantic_bm25: dict[str, SemanticBm25Result]
    temporal: dict[str, list]


@dataclass(frozen=True)
class _Fetch:
    query: str
    args: tuple[Any, ...]
    done: asyncio.Future


@dataclass(frozen=True)
class _Statement:
    sql: str
    params: dict[str, Any] | None


def supports_pipeline(conn: Any) -> bool:
    """Whether ``conn`` is an Oracle connection whose driver can run a pipeline."""
    if not isinstance(conn, OracleConnection):
        return False
    has_runner = callable(getattr(conn._conn, "run_pipeline", None))
    return has_runner and callable(getattr(_import_oracledb(), "create_pipeline", None))


def _stage(conn: OracleConnection, fetch: _Fetch) -> _Statement | None:
    """Rewrite and bind one read-only statement as ``fetch`` would, or None if it cannot be piped."""
    sql = _rewrite_pg_to_oracle(fetch.query, supports_for_update_row_limit=conn._supports_for_update_row_limit)[0]
    params = conn._make_bind_params(None, fetch.args, None)
    sql, params = conn._expand_any_lists(sql, params)
    conn._bind_vectors_natively(sql, params)
    texts = (value for value in (params or {}).values() if isinstance(value, str))
    if any(len(text.encode()) > _VARCHAR_BIND_LIMIT for text in texts):
        return None
    return _Statement(sql, params)


def _rows_from_result(result: Any) -> list[ResultRow] | None:
    if result.error is not None:
        logger.warning("Oracle pipeline operation failed, running it again alone: %s", result.error)
        return None
    columns = [column.name.lower() for column in result.columns or []]
    return [ResultRow(dict(zip(columns, _convert_row_from_oracle(columns, row)))) for row in result.rows or []]


async def _send_pipeline(conn: OracleConnection, statements: list[_Statement]) -> list[Any]:
    pipeline = _import_oracledb().create_pipeline()
    arraysize = _oracle_fetch_tuning()[0]
    for statement in statements:
        pipeline.add_fetchall(statement.sql, statement.params, arraysize=arraysize, fetch_lobs=False)
    async with conn._call_scope():
        return await conn._conn.run_pipeline(pipeline, continue_on_error=True)


async def _run_pipeline(conn: OracleConnection, fetches: list[_Fetch]) -> list[list[ResultRow] | None]:
    """Rows per statement; None where the statement has to run through ``conn.fetch``."""
    unpiped: list[list[ResultRow] | None] = [None] * len(fetches)
    if len(fetches) < 2:
        return unpiped
    try:
        statements = [_stage(conn, fetch) for fetch in fetches]
        ready = [statement for statement in statements if statement is not None]
        if len(ready) < len(fetches):
            return unpiped
        return [_rows_from_result(result) for result in await _send_pipeline(conn, ready)]
    except Exception as exc:
        logger.warning("Oracle pipeline failed, running its statements one by one: %s", exc)
        return unpiped


async def _settle(conn: OracleConnection, fetch: _Fetch, rows: list[ResultRow] | None) -> None:
    """Resolve one lane's fetch, with the sequential call when the pipeline gave no rows."""
    try:
        result = await conn.fetch(fetch.query, *fetch.args) if rows is None else rows
    except Exception as exc:
        fetch.done.set_exception(exc)
    else:
        fetch.done.set_result(result)


class _FetchBatch:
    """Collects one fetch from every running lane and sends them together."""

    def __init__(self, conn: OracleConnection, lanes: int) -> None:
        self._conn = conn
        self._running = lanes
        self._pending: list[_Fetch] = []
        self._lock = asyncio.Lock()

    async def run(self, arm: Arm) -> Any:
        try:
            return await arm(conn=_Lane(self))
        finally:
            # A finished lane will not fetch again: stop waiting for it.
            self._running -= 1
            await self._flush_if_ready()

    async def fetch(self, query: str, args: tuple[Any, ...]) -> list[ResultRow]:
        done = asyncio.get_running_loop().create_future()
        self._pending.append(_Fetch(query, args, done))
        await self._flush_if_ready()
        return await done

    async def _flush_if_ready(self) -> None:
        if len(self._pending) < self._running:
            return
        batch = [fetch for fetch in self._pending if not fetch.done.done()]
        self._pending = []
        try:
            async with self._lock:
                for fetch, rows in zip(batch, await _run_pipeline(self._conn, batch)):
                    await _settle(self._conn, fetch, rows)
        finally:
            for fetch in batch:
                if not fetch.done.done():
                    fetch.done.cancel()


class _Lane:
    """The part of a connection the dense and temporal arms use."""

    backend_type = "oracle"

    def __init__(self, batch: _FetchBatch) -> None:
        self._batch = batch

    async def fetch(self, query: str, *args: Any) -> list[ResultRow]:
        return await self._batch.fetch(query, args)


class _HeldConnectionPool:
    """A pool that lends out one already acquired connection, to one borrower at a time."""

    # ``acquire_with_retry`` treats this as a backend and calls ``acquire()``.
    _wraps_backend = True

    def __init__(self, pool: Any, conn: Any) -> None:
        self._pool = pool
        self._conn = conn
        self._lock = asyncio.Lock()
        self._closed = False

    @property
    def ops(self) -> Any:
        return self._pool.ops

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[Any]:
        async with self._lock:
            if self._closed:
                raise ConnectionError("The recall connection was already returned to the pool")
            yield self._conn

    async def close(self) -> None:
        """Wait for the current borrower and turn away the ones still queued."""
        self._closed = True
        async with self._lock:
            pass


@asynccontextmanager
async def held_connection_pool(pool: Any, conn: Any) -> AsyncIterator[_HeldConnectionPool]:
    """Let code that acquires from a pool, such as the graph retriever, reuse ``conn``."""
    held = _HeldConnectionPool(pool, conn)
    try:
        yield held
    finally:
        await held.close()


async def run_dense_arms(conn: Any, dense: Arm, temporal: Arm | None) -> DenseArms:
    """Run the dense and temporal arms on ``conn``, pipelined when the connection can.

    Each arm is called as ``arm(conn=...)``. Without pipeline support (including every
    PostgreSQL connection) they run one after the other on ``conn`` itself.
    """
    if temporal is None:
        return DenseArms(await dense(conn=conn), {})
    if not supports_pipeline(conn):
        return DenseArms(await dense(conn=conn), await temporal(conn=conn))
    batch = _FetchBatch(conn, lanes=2)
    # Both lanes must finish before the caller releases the connection, even when one raises.
    tasks = [asyncio.create_task(batch.run(arm)) for arm in (dense, temporal)]
    await asyncio.gather(*tasks, return_exceptions=True)
    return DenseArms(tasks[0].result(), tasks[1].result())
