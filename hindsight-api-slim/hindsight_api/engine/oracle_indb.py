"""Shared async Oracle AI Database 26ai helper for in-database ONNX models.

Both :class:`OracleInDbEmbeddings` (``VECTOR_EMBEDDING``) and
:class:`OracleInDbCrossEncoder` (``PREDICTION``) share this pool and query
helpers so they reuse one async connection pool per ``(event_loop, dsn)`` and
validate SQL model identifiers identically.
"""

from __future__ import annotations

import asyncio
import logging
import re
import weakref
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any

from .db._oracle_helpers import apply_call_timeout, restore_call_timeout
from .db.oracle import (
    _apply_drcp_pool_kwargs,
    _flush_statement_cache,
    _import_oracledb,
    _is_drcp_dsn,
    _oracle_connect_params,
)

logger = logging.getLogger(__name__)

_ORACLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$#]{0,127}$")
ORACLE_RERANK_MAX_BYTES = 4000
ORACLE_EMBED_MAX_BYTES = 32000
_loop_pools: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, Any]] = weakref.WeakKeyDictionary()
_pool_init_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()


def truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """Truncate *text* so its UTF-8 encoding fits within *max_bytes* without splitting a codepoint."""
    if max_bytes <= 0 or not text:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def validate_oracle_model_name(name: str) -> str:
    """Validate and normalize an Oracle mining/ONNX model identifier.

    ``VECTOR_EMBEDDING`` and ``PREDICTION`` require the model name as a SQL
    identifier rather than a bind variable, so strict identifier validation is
    mandatory before interpolating it into SQL.
    """
    cleaned = name.strip()
    if not _ORACLE_IDENT_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid Oracle ONNX model name {name!r}: must match ^[A-Za-z_][A-Za-z0-9_$#]{{0,127}}$")
    return cleaned.upper()


def _apply_target_schema(conn: Any, target_schema: str, drcp_enabled: bool) -> None:
    active = conn.current_schema
    if active is not None and active != target_schema:
        _flush_statement_cache(conn)
    if drcp_enabled or active != target_schema:
        conn.current_schema = target_schema


class OracleInDbClient:
    """Lightweight per-loop async Oracle client for in-DB ONNX SQL calls."""

    def __init__(
        self,
        database_url: str,
        *,
        schema: str | None = None,
        max_concurrent: int = 4,
    ) -> None:
        self.database_url = database_url
        self.schema = schema if schema and schema.lower() != "public" else None
        self.max_concurrent = max(1, max_concurrent)
        self._drcp_enabled = _is_drcp_dsn(_oracle_connect_params(database_url)["dsn"])
        self._default_schema: str | None = None

    async def _get_pool(self) -> Any:
        loop = asyncio.get_running_loop()
        pools = _loop_pools.setdefault(loop, {})
        if self.database_url in pools:
            return pools[self.database_url]

        lock = _pool_init_locks.setdefault(loop, asyncio.Lock())
        async with lock:
            if self.database_url in pools:
                return pools[self.database_url]
            oracledb = _import_oracledb()
            kwargs = _apply_drcp_pool_kwargs(_oracle_connect_params(self.database_url), oracledb)
            pool = oracledb.create_pool_async(
                **kwargs,
                min=1,
                max=max(4, self.max_concurrent),
                stmtcachesize=50,
            )
            pools[self.database_url] = pool
            logger.info("OracleInDbClient: created async pool (max=%s)", max(4, self.max_concurrent))
            return pool

    async def _resolve_default_schema(self, conn: Any) -> str:
        if self._default_schema is None:
            cursor = conn.cursor()
            try:
                await cursor.execute("SELECT SYS_CONTEXT('USERENV', 'SESSION_USER') FROM DUAL")
                row = await cursor.fetchone()
                if not row or not row[0]:
                    raise RuntimeError("Oracle did not return SESSION_USER while resetting CURRENT_SCHEMA")
                self._default_schema = str(row[0])
            finally:
                cursor.close()
        return self._default_schema

    async def _apply_schema(self, conn: Any) -> None:
        if not isinstance(getattr(conn, "current_schema", False), (str, type(None))):
            return
        if self.schema is None and not self._drcp_enabled:
            return
        target_schema = self.schema if self.schema is not None else await self._resolve_default_schema(conn)
        _apply_target_schema(conn, target_schema, self._drcp_enabled)

    async def _release(self, pool: Any, conn: Any, previous_timeout: int | None) -> None:
        restore_call_timeout(conn, conn, previous_timeout)
        try:
            await pool.release(conn)
        except asyncio.CancelledError:
            await self._discard(pool, conn)
            raise

    @staticmethod
    async def _discard(pool: Any, conn: Any) -> None:
        # An interrupted Oracle round trip can leave the connection out of sync.
        try:
            await pool.drop(conn)
        except (Exception, asyncio.CancelledError):
            logger.warning("OracleInDbClient: failed to drop a cancelled connection, trying to close it")
            with suppress(Exception, asyncio.CancelledError):
                await conn.close()

    @asynccontextmanager
    async def acquire(self, *, timeout: float | None = None) -> AsyncIterator[Any]:
        """Acquire a pooled connection with a driver timeout in seconds per round trip."""
        pool = await self._get_pool()
        conn = await pool.acquire()
        previous_timeout = None
        cancelled = False
        try:
            previous_timeout = apply_call_timeout(conn, timeout)
            await self._apply_schema(conn)
            yield conn
        except asyncio.CancelledError:
            cancelled = True
            await self._discard(pool, conn)
            raise
        finally:
            if not cancelled:
                await self._release(pool, conn, previous_timeout)

    @asynccontextmanager
    async def _cursor(self, *, timeout: float | None = None) -> AsyncIterator[Any]:
        async with self.acquire(timeout=timeout) as conn:
            cur = conn.cursor()
            try:
                yield cur
            except BaseException:
                # Keep the query error or cancellation when closing the cursor also fails.
                with suppress(Exception):
                    cur.close()
                raise
            else:
                cur.close()

    async def verify_mining_model(self, model_name: str, expected_function: str) -> None:
        """Confirm *model_name* is loaded in Oracle with *expected_function*."""
        async with self._cursor() as cur:
            await cur.execute(
                "SELECT mining_function FROM user_mining_models WHERE UPPER(model_name) = :m",
                {"m": model_name.upper()},
            )
            row = await cur.fetchone()
            if row is None:
                await cur.execute(
                    "SELECT mining_function FROM all_mining_models WHERE UPPER(model_name) = :m",
                    {"m": model_name.upper()},
                )
                row = await cur.fetchone()

        if row is None:
            raise RuntimeError(
                f"Oracle ONNX model {model_name!r} is not loaded in this database schema "
                f"(checked user_mining_models and all_mining_models). Load it first via DBMS_VECTOR.LOAD_ONNX_MODEL."
            )
        actual_fn = str(row[0]).upper()
        if actual_fn != expected_function.upper():
            raise RuntimeError(
                f"Oracle ONNX model {model_name!r} has mining_function={actual_fn!r}, expected {expected_function!r}."
            )

    async def fetch_single(self, sql: str, params: dict[str, Any], *, timeout: float | None = None) -> Any:
        """Execute a single-row SQL query and return the first column."""
        async with self._cursor(timeout=timeout) as cur:
            await cur.execute(sql, params)
            row = await cur.fetchone()
            return row[0] if row is not None else None

    async def fetch_json_table_batch(self, sql: str, items: list[Any], *, timeout: float | None = None) -> list[Any]:
        """Execute a ``JSON_TABLE(:payload, ...)`` batch query and return ordered column-1 values."""
        oracledb = _import_oracledb()
        async with self._cursor(timeout=timeout) as cur:
            # Native JSON only: Oracle 26ai raises ORA-01460 for a CLOB or BLOB bind over 32 KB here.
            cur.setinputsizes(payload=oracledb.DB_TYPE_JSON)
            await cur.execute(sql, {"payload": items})
            rows = await cur.fetchall()
            return [row[1] for row in rows]
