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
from typing import TYPE_CHECKING, Any

from .aiohttp_session import LoopLocal
from .cross_encoder import CrossEncoderModel
from .db._oracle_helpers import apply_call_timeout, restore_call_timeout
from .db.oracle import (
    _apply_drcp_pool_kwargs,
    _flush_statement_cache,
    _import_oracledb,
    _is_drcp_dsn,
    _oracle_connect_params,
)
from .embeddings import Embeddings

if TYPE_CHECKING:
    from ..config import ConfigLike, RerankerMemberConfig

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
    if drcp_enabled or active != target_schema:
        # Under DRCP a reattached server session may have parsed cached cursors
        # under another tenant's schema even when the client handle reports the
        # same target_schema, so flush on every DRCP schema assignment.
        if drcp_enabled or active is not None:
            _flush_statement_cache(conn)
        conn.current_schema = target_schema


def _resolve_indb_statement_cache_size() -> int:
    from ..config import get_config

    configured = getattr(get_config(), "oracle_statement_cache_size", None)
    if isinstance(configured, bool):
        return 50
    if not isinstance(configured, int):
        return 50
    return configured if configured > 0 else 50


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
            stmtcachesize = _resolve_indb_statement_cache_size()
            pool = oracledb.create_pool_async(
                **kwargs,
                min=1,
                max=max(4, self.max_concurrent),
                stmtcachesize=stmtcachesize,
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
            cur.arraysize = max(len(items), 1)
            cur.prefetchrows = len(items) + 1
            # Native JSON only: Oracle 26ai raises ORA-01460 for a CLOB or BLOB bind over 32 KB here.
            cur.setinputsizes(payload=oracledb.DB_TYPE_JSON)
            await cur.execute(sql, {"payload": items})
            rows = await cur.fetchall()
            return [row[1] for row in rows]


class OracleInDbCrossEncoder(CrossEncoderModel):
    """In-database Oracle AI Database 26ai ONNX reranker via ``PREDICTION``."""

    def __init__(
        self,
        *,
        database_url: str | None,
        schema: str | None = None,
        model_name: str = "HS_RERANK_1",
        batch_size: int = 32,
        max_concurrent: int = 4,
        max_chars: int = 4000,
        timeout: float = 60.0,
    ) -> None:
        self.model_name = validate_oracle_model_name(model_name)
        self.batch_size = max(1, batch_size)
        self.max_concurrent = max(1, max_concurrent)
        self.max_chars = max(1, max_chars)
        self.timeout = timeout
        self._database_url = database_url
        self._schema = schema
        self._client: OracleInDbClient | None = (
            OracleInDbClient(database_url, schema=schema, max_concurrent=self.max_concurrent) if database_url else None
        )
        self._slots: LoopLocal[asyncio.Semaphore] | None = None
        self._initialized = False

    @property
    def provider_name(self) -> str:
        return "oracle"

    def _get_slots(self) -> asyncio.Semaphore:
        if self._slots is None:
            limit = self.max_concurrent
            self._slots = LoopLocal(lambda: asyncio.Semaphore(limit))
        return self._slots.get()

    async def initialize(self) -> None:
        if self._initialized:
            return
        if not self._database_url or self._client is None:
            raise ValueError(
                "HINDSIGHT_API_RERANKER_ORACLE_DATABASE_URL or HINDSIGHT_API_DATABASE_URL is required "
                "when HINDSIGHT_API_RERANKER_PROVIDER is 'oracle'"
            )
        await self._client.verify_mining_model(self.model_name, "REGRESSION")
        probe = await self._client.fetch_single(
            f"SELECT PREDICTION({self.model_name} USING :q AS DATA1, :d AS DATA2) FROM DUAL",
            {"q": "hindsight startup probe", "d": "hindsight startup probe"},
        )
        if probe is None:
            raise RuntimeError(f"Oracle PREDICTION({self.model_name}) probe returned NULL")
        self._initialized = True
        logger.info("Reranker: Oracle in-DB model %s initialized (probe=%.4f)", self.model_name, float(probe))

    def _clip(self, value: str) -> str:
        return truncate_utf8_bytes(value[: self.max_chars], ORACLE_RERANK_MAX_BYTES)

    async def _score_batch(self, batch: list[tuple[str, str]]) -> list[float]:
        assert self._client is not None
        # The driver timeout applies per round trip. Bound the full fetch, including pool acquisition.
        fetch_timeout = self.timeout * 2
        async with self._get_slots():
            if len(batch) == 1:
                q, d = batch[0]
                score = await asyncio.wait_for(
                    self._client.fetch_single(
                        f"SELECT PREDICTION({self.model_name} USING :q AS DATA1, :d AS DATA2) FROM DUAL",
                        {"q": self._clip(q), "d": self._clip(d)},
                        timeout=self.timeout,
                    ),
                    timeout=fetch_timeout,
                )
                return [float(score)]
            items = [{"q": self._clip(q), "d": self._clip(d)} for q, d in batch]
            scores = await asyncio.wait_for(
                self._client.fetch_json_table_batch(
                    f"SELECT jt.idx, PREDICTION({self.model_name} USING jt.q AS DATA1, jt.d AS DATA2) "
                    "FROM JSON_TABLE(:payload, '$[*]' COLUMNS "
                    "(idx FOR ORDINALITY, q CLOB PATH '$.q', d CLOB PATH '$.d')) jt ORDER BY jt.idx",
                    items,
                    timeout=self.timeout,
                ),
                timeout=fetch_timeout,
            )
            return [float(s) for s in scores]

    async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not self._initialized:
            raise RuntimeError("OracleInDbCrossEncoder not initialized. Call initialize() first.")
        if not pairs:
            return []
        batches = [pairs[i : i + self.batch_size] for i in range(0, len(pairs), self.batch_size)]
        results = await asyncio.gather(*(self._score_batch(batch) for batch in batches))
        return [score for batch_scores in results for score in batch_scores]


class OracleInDbEmbeddings(Embeddings):
    """In-database Oracle AI Database 26ai ONNX embeddings via ``VECTOR_EMBEDDING``."""

    def __init__(
        self,
        *,
        database_url: str | None,
        schema: str | None = None,
        model_name: str = "HS_EMBED_1",
        batch_size: int = 32,
        max_concurrent: int = 4,
        dimensions: int | None = None,
        query_prefix: str = "",
        passage_prefix: str = "",
    ) -> None:
        self.model_name = validate_oracle_model_name(model_name)
        self.batch_size = max(1, batch_size)
        self.max_concurrent_requests = max(1, max_concurrent)
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self._database_url = database_url
        self._schema = schema
        self._explicit_dimensions = dimensions
        self._dimension: int | None = dimensions
        self._client: OracleInDbClient | None = (
            OracleInDbClient(database_url, schema=schema, max_concurrent=self.max_concurrent_requests)
            if database_url
            else None
        )
        self._initialized = False

    @property
    def provider_name(self) -> str:
        return "oracle"

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            raise RuntimeError("OracleInDbEmbeddings not initialized. Call initialize() first.")
        return self._dimension

    async def initialize(self) -> None:
        if self._initialized:
            return
        if not self._database_url or self._client is None:
            from ..config import ENV_EMBEDDINGS_ORACLE_DATABASE_URL

            raise ValueError(
                f"{ENV_EMBEDDINGS_ORACLE_DATABASE_URL} or HINDSIGHT_API_DATABASE_URL is required "
                "when HINDSIGHT_API_EMBEDDINGS_PROVIDER is 'oracle'"
            )
        await self._client.verify_mining_model(self.model_name, "EMBEDDING")
        probe = await self._client.fetch_single(
            f"SELECT VECTOR_EMBEDDING({self.model_name} USING :txt AS DATA) FROM DUAL",
            {"txt": "hindsight startup probe"},
        )
        if probe is None:
            raise RuntimeError(f"Oracle VECTOR_EMBEDDING({self.model_name}) probe returned NULL")
        detected = len(probe)
        if self._explicit_dimensions is not None and detected != self._explicit_dimensions:
            raise ValueError(
                f"Oracle model {self.model_name} produced {detected}d vectors, expected {self._explicit_dimensions}d"
            )
        self._dimension = detected
        self._initialized = True
        logger.info("Embeddings: Oracle in-DB model %s initialized (dim=%d)", self.model_name, detected)

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        assert self._client is not None
        clipped = [truncate_utf8_bytes(txt, ORACLE_EMBED_MAX_BYTES) for txt in batch]
        if len(clipped) == 1:
            vec = await self._client.fetch_single(
                f"SELECT VECTOR_EMBEDDING({self.model_name} USING :txt AS DATA) FROM DUAL",
                {"txt": clipped[0]},
            )
            return [[float(x) for x in vec]]
        rows = await self._client.fetch_json_table_batch(
            f"SELECT jt.idx, VECTOR_EMBEDDING({self.model_name} USING jt.txt AS DATA) "
            "FROM JSON_TABLE(:payload, '$[*]' COLUMNS (idx FOR ORDINALITY, txt CLOB PATH '$')) jt "
            "ORDER BY jt.idx",
            clipped,
        )
        return [[float(x) for x in vec] for vec in rows]

    async def encode(self, texts: list[str]) -> list[list[float]]:
        if not self._initialized:
            raise RuntimeError("OracleInDbEmbeddings not initialized. Call initialize() first.")
        if not texts:
            return []
        return await self._encode_batched(texts, self._embed_batch)


def create_oracle_cross_encoder(member: RerankerMemberConfig) -> OracleInDbCrossEncoder:
    """Build an :class:`OracleInDbCrossEncoder` from a resolved reranker member config."""
    from ..config import get_config

    cfg = get_config()
    oracle_cfg = member.oracle
    return OracleInDbCrossEncoder(
        database_url=oracle_cfg.database_url or cfg.database_url,
        schema=cfg.database_schema,
        model_name=oracle_cfg.model,
        batch_size=oracle_cfg.batch_size,
        max_concurrent=oracle_cfg.max_concurrent,
        max_chars=oracle_cfg.max_chars,
        timeout=oracle_cfg.timeout,
    )


def create_oracle_embeddings(
    config: ConfigLike,
    *,
    query_prefix: str = "",
    passage_prefix: str = "",
) -> OracleInDbEmbeddings:
    """Build an :class:`OracleInDbEmbeddings` from resolved embeddings config."""
    return OracleInDbEmbeddings(
        database_url=config.embeddings_oracle_database_url or config.database_url,
        schema=config.database_schema,
        model_name=config.embeddings_oracle_model,
        batch_size=config.embeddings_oracle_batch_size,
        max_concurrent=config.embeddings_oracle_max_concurrent,
        dimensions=config.embeddings_oracle_dimensions,
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
    )
