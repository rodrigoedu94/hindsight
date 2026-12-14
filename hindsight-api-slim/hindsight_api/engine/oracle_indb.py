"""Shared async Oracle AI Database 26ai helper for in-database ONNX models.

Both :class:`OracleInDbEmbeddings` (``VECTOR_EMBEDDING``) and
:class:`OracleInDbCrossEncoder` (``PREDICTION``) use :class:`OracleInDbClient`
with **isolated per-model connection pools**. Oracle 26ai caches only one active
ONNX runtime model per database session PGA, so sharing one pool across embed
and rerank models evicts and cold-reloads both models on every recall.
"""

from __future__ import annotations

import asyncio
import logging
import math
import weakref
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING, Any

from .._oracle_config import (
    DEFAULT_EMBEDDINGS_ORACLE_MAX_CONCURRENT,
    DEFAULT_EMBEDDINGS_ORACLE_QUERY_CACHE_SIZE,
    DEFAULT_EMBEDDINGS_ORACLE_QUERY_CACHE_TTL,
    DEFAULT_RERANKER_ORACLE_PREWARM_SESSIONS,
    DEFAULT_RERANKER_ORACLE_QUERY_FOCUS_WINDOW,
    DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE,
)
from ._oracle_indb_perf import (
    OraclePoolSpec,
    QueryEmbeddingCache,
    _call_if_present,
    _cap_prewarm_target,
    _close_pool_safely,
    _loop_pools,
    _pool_init_locks,
    _pool_prewarm_locks,
    _pop_loop_pool,
    _PrewarmProbe,
    _raise_prewarm_release_outcome,
    _track_loop_pool_user,
    dedupe_pairs,
    extract_query_focused_window,
    partition_balanced_batches,
    truncate_utf8_bytes,
    validate_oracle_model_name,
)
from ._oracle_indb_perf import (
    close_pools_for_loop as close_pools_for_loop,
)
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

ORACLE_RERANK_MAX_BYTES = 4000
ORACLE_EMBED_MAX_BYTES = 32000
# Conservative default (2 rerank + 1 embed = 3 warmed sessions) fits comfortably
# within Oracle Always Free's 30-session limit alongside the primary DB pool.
_MAX_AUTO_PREWARM_SESSIONS = 2
_AUTO_PREWARM_SENTINEL = -1
_DEFAULT_PREWARM_ACQUIRE_TIMEOUT = 30.0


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
    return configured if isinstance(configured, int) and not isinstance(configured, bool) and configured > 0 else 50


class OracleInDbClient:
    """Lightweight per-loop async Oracle client with per-model pool isolation for ONNX SQL calls."""

    def __init__(
        self,
        database_url: str,
        *,
        schema: str | None = None,
        max_concurrent: int = 4,
        pool_spec: OraclePoolSpec | None = None,
    ) -> None:
        spec = pool_spec or OraclePoolSpec()
        self.database_url = database_url
        self.schema = schema if schema and schema.lower() != "public" else None
        self.max_concurrent = max(1, max_concurrent)
        self.pool_key = spec.pool_key
        resolved = spec.resolve(database_url, self.max_concurrent)
        self.min_sessions = resolved.min_sessions
        self._pool_min = resolved.min_sessions
        self._pool_max = resolved.max_sessions
        self._pool_cache_key = resolved.pool_cache_key
        self._drcp_enabled = _is_drcp_dsn(_oracle_connect_params(database_url)["dsn"])
        self._default_schema: str | None = None
        self._pool_loops: weakref.WeakSet[asyncio.AbstractEventLoop] = weakref.WeakSet()

    async def _get_pool(self) -> Any:
        loop = asyncio.get_running_loop()
        pools = _loop_pools.setdefault(loop, {})
        if self._pool_cache_key in pools:
            self._pool_loops.add(loop)
            _track_loop_pool_user(loop, self._pool_cache_key, self)
            return pools[self._pool_cache_key]

        lock = _pool_init_locks.setdefault(loop, asyncio.Lock())
        async with lock:
            if self._pool_cache_key in pools:
                self._pool_loops.add(loop)
                _track_loop_pool_user(loop, self._pool_cache_key, self)
                return pools[self._pool_cache_key]
            oracledb = _import_oracledb()
            kwargs = _apply_drcp_pool_kwargs(_oracle_connect_params(self.database_url), oracledb)
            pool = oracledb.create_pool_async(
                **kwargs,
                min=self._pool_min,
                max=self._pool_max,
                stmtcachesize=_resolve_indb_statement_cache_size(),
            )
            pools[self._pool_cache_key] = pool
            self._pool_loops.add(loop)
            _track_loop_pool_user(loop, self._pool_cache_key, self)
            logger.info(
                "OracleInDbClient: created async pool (key=%s, min=%d, max=%d)",
                self.pool_key or "default",
                self._pool_min,
                self._pool_max,
            )
            return pool

    async def aclose(self, *, force: bool = False) -> None:
        """Close and deregister this client's pool on the running loop and any closed owner loops."""
        running_loop = asyncio.get_running_loop()
        self._pool_loops.discard(running_loop)
        pool = _pop_loop_pool(running_loop, self._pool_cache_key, self)
        if pool is not None:
            await _close_pool_safely(pool, force=force)
        for closed_loop in [lp for lp in list(self._pool_loops) if lp is not running_loop and lp.is_closed()]:
            self._pool_loops.discard(closed_loop)
            stale_pool = _pop_loop_pool(closed_loop, self._pool_cache_key, self)
            if stale_pool is not None:
                await _close_pool_safely(stale_pool, force=True)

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
        # An interrupted Oracle round trip or failed release can leave the connection out of sync.
        try:
            if await _call_if_present(pool, "drop", conn):
                return
        except (Exception, asyncio.CancelledError):
            logger.warning("OracleInDbClient: failed to drop a broken/cancelled connection, trying to close it")
        with suppress(Exception, asyncio.CancelledError):
            await _call_if_present(conn, "close")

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

    async def _probe_prewarm_conn(self, probe: _PrewarmProbe, conn: Any, idx: int) -> None:
        await self._apply_schema(conn)
        cur = conn.cursor()
        try:
            await cur.execute(probe.sql, probe.params)
            await cur.fetchone()
        except asyncio.CancelledError:
            probe.discarded.add(idx)
            with suppress(Exception):
                cur.close()
            await self._discard(probe.pool, conn)
            raise
        except BaseException:
            with suppress(Exception):
                cur.close()
            raise
        cur.close()

    def _get_prewarm_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        locks = _pool_prewarm_locks.setdefault(loop, {})
        lock = locks.get(self._pool_cache_key)
        if lock is None:
            lock = asyncio.Lock()
            locks[self._pool_cache_key] = lock
        return lock

    async def _acquire_prewarm_conns(
        self,
        pool: Any,
        target: int,
        timeout: float | None,
    ) -> list[tuple[Any, int | None]]:
        acquire_timeout = timeout if (timeout is not None and timeout > 0) else _DEFAULT_PREWARM_ACQUIRE_TIMEOUT
        acquired: list[tuple[Any, int | None]] = []
        try:
            for _ in range(target):
                conn = await asyncio.wait_for(pool.acquire(), timeout=acquire_timeout)
                acquired.append((conn, apply_call_timeout(conn, timeout)))
        except BaseException:
            await self._release_prewarm_conns(pool, acquired, set(), raise_on_release_error=False)
            raise
        return acquired

    async def _run_prewarm_probes(
        self,
        probe: _PrewarmProbe,
        acquired: list[tuple[Any, int | None]],
    ) -> list[BaseException | None]:
        tasks = [
            asyncio.create_task(self._probe_prewarm_conn(probe, conn, idx)) for idx, (conn, _) in enumerate(acquired)
        ]
        try:
            return list(await asyncio.gather(*tasks, return_exceptions=True))
        except asyncio.CancelledError:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _release_one_prewarm_conn(
        self,
        pool: Any,
        conn_entry: tuple[Any, int | None],
        idx: int,
    ) -> tuple[asyncio.CancelledError | None, Exception | None]:
        conn, prev_timeout = conn_entry
        try:
            await self._release(pool, conn, prev_timeout)
            return None, None
        except asyncio.CancelledError as exc:
            return exc, None
        except Exception as exc:
            logger.warning("OracleInDbClient: failed to release prewarmed connection %d: %s", idx, exc)
            await self._discard(pool, conn)
            return None, exc

    async def _release_prewarm_conns(
        self,
        pool: Any,
        acquired: list[tuple[Any, int | None]],
        discarded: set[int],
        *,
        raise_on_release_error: bool = True,
    ) -> None:
        outcomes = [
            await self._release_one_prewarm_conn(pool, entry, idx)
            for idx, entry in enumerate(acquired)
            if idx not in discarded
        ]
        _raise_prewarm_release_outcome(outcomes, raise_on_release_error=raise_on_release_error)

    @staticmethod
    def _first_probe_error(results: list[BaseException | None]) -> BaseException | None:
        for outcome in results:
            if isinstance(outcome, BaseException):
                return outcome
        return None

    async def prewarm_sessions(
        self,
        count: int,
        sql: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> int:
        """Warm up to *count* distinct pooled sessions serially per pool without deadlock."""
        requested = max(0, count)
        if requested == 0:
            return 0
        async with self._get_prewarm_lock():
            pool = await self._get_pool()
            target = _cap_prewarm_target(requested, pool)
            acquired = await self._acquire_prewarm_conns(pool, target, timeout)
            probe = _PrewarmProbe(pool=pool, sql=sql, params=params, discarded=set())
            probe_error: BaseException | None = None
            try:
                results = await self._run_prewarm_probes(probe, acquired)
                probe_error = self._first_probe_error(results)
            except BaseException as exc:
                probe_error = exc
                raise
            finally:
                await self._release_prewarm_conns(
                    pool,
                    acquired,
                    probe.discarded,
                    raise_on_release_error=(probe_error is None),
                )
            if probe_error is not None:
                raise probe_error
            return len(acquired)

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
        query_focus_window: bool = DEFAULT_RERANKER_ORACLE_QUERY_FOCUS_WINDOW,
        prewarm_sessions: int | None = DEFAULT_RERANKER_ORACLE_PREWARM_SESSIONS,
        sigmoid_temperature: float = DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE,
        outputs_raw_logits: bool | None = None,
    ) -> None:
        if not math.isfinite(sigmoid_temperature) or sigmoid_temperature <= 0.0:
            raise ValueError(f"sigmoid_temperature must be finite and > 0, got {sigmoid_temperature!r}")
        self.model_name = validate_oracle_model_name(model_name)
        self.batch_size = max(1, batch_size)
        self.max_concurrent = max(1, max_concurrent)
        self.max_chars = max(1, max_chars)
        self.timeout = timeout
        self.query_focus_window = query_focus_window
        # Sentinel -1 (or None / any negative value) means automatic prewarm sizing;
        # explicit 0 disables prewarming instead of falling back to auto.
        self.prewarm_sessions = (
            _AUTO_PREWARM_SENTINEL if prewarm_sessions is None or prewarm_sessions < 0 else prewarm_sessions
        )
        self.sigmoid_temperature = float(sigmoid_temperature)
        # Output semantics: True=raw logits, False=[0,1] probs, None=latch True on finite out-of-range.
        self.outputs_raw_logits: bool | None = outputs_raw_logits
        self._database_url = database_url
        self._schema = schema
        self._client: OracleInDbClient | None = (
            OracleInDbClient(
                database_url,
                schema=schema,
                max_concurrent=self.max_concurrent,
                pool_spec=OraclePoolSpec(
                    pool_key=f"rerank:{self.model_name}", min_sessions=self._target_prewarm_sessions()
                ),
            )
            if database_url
            else None
        )
        self._slots: LoopLocal[asyncio.Semaphore] | None = None
        self._initialized = False

    def _target_prewarm_sessions(self) -> int:
        if self.prewarm_sessions == 0:
            return 0
        if self.prewarm_sessions > 0:
            return min(self.prewarm_sessions, self.max_concurrent)
        return min(self.max_concurrent, _MAX_AUTO_PREWARM_SESSIONS)

    @property
    def provider_name(self) -> str:
        return "oracle"

    def _get_slots(self) -> asyncio.Semaphore:
        if self._slots is None:
            limit = self.max_concurrent
            self._slots = LoopLocal(lambda: asyncio.Semaphore(limit))
        return self._slots.get()

    async def _maybe_prewarm(self, probe_sql: str, probe_params: dict[str, Any]) -> int:
        target = self._target_prewarm_sessions()
        if target <= 0 or not isinstance(self._client, OracleInDbClient):
            return 0
        if target == 1:
            return 1
        return await self._client.prewarm_sessions(target, probe_sql, probe_params, timeout=self.timeout)

    def _observe_raw_scores(self, scores: Sequence[float]) -> None:
        if self.outputs_raw_logits is not None:
            return
        if any(s < 0.0 or s > 1.0 for s in scores if math.isfinite(s)):
            self.outputs_raw_logits = True

    async def initialize(self) -> None:
        if self._initialized:
            return
        if not self._database_url or self._client is None:
            raise ValueError(
                "HINDSIGHT_API_RERANKER_ORACLE_DATABASE_URL or HINDSIGHT_API_DATABASE_URL is required "
                "when HINDSIGHT_API_RERANKER_PROVIDER is 'oracle'"
            )
        await self._client.verify_mining_model(self.model_name, "REGRESSION")
        probe_sql = f"SELECT PREDICTION({self.model_name} USING :q AS DATA1, :d AS DATA2) FROM DUAL"
        probe_params = {"q": "hindsight startup probe", "d": "hindsight startup probe"}
        probe = await self._client.fetch_single(probe_sql, probe_params)
        if probe is None:
            raise RuntimeError(f"Oracle PREDICTION({self.model_name}) probe returned NULL")
        probe_value = float(probe)
        self._observe_raw_scores((probe_value,))
        warmed = await self._maybe_prewarm(probe_sql, probe_params)
        self._initialized = True
        msg = "Reranker: Oracle in-DB model %s initialized (probe=%.4f, raw_logits=%s, warmed_sessions=%d)"
        logger.info(msg, self.model_name, probe_value, self.outputs_raw_logits, warmed)

    async def aclose(self, *, force: bool = False) -> None:
        """Close this reranker's dedicated Oracle connection pool on the active event loop."""
        self._initialized = False
        if isinstance(self._client, OracleInDbClient):
            await self._client.aclose(force=force)

    def _clip(self, value: str) -> str:
        return truncate_utf8_bytes(value[: self.max_chars], ORACLE_RERANK_MAX_BYTES)

    def _clip_pair(self, query: str, doc: str) -> tuple[str, str]:
        clipped_q = truncate_utf8_bytes(query[: self.max_chars], ORACLE_RERANK_MAX_BYTES)
        windowed_d = (
            extract_query_focused_window(query, doc, self.max_chars, max_bytes=ORACLE_RERANK_MAX_BYTES)
            if self.query_focus_window
            else doc[: self.max_chars]
        )
        clipped_d = truncate_utf8_bytes(windowed_d, ORACLE_RERANK_MAX_BYTES)
        return clipped_q, clipped_d

    async def _score_clipped_batch(self, batch: list[tuple[str, str]]) -> list[float]:
        assert self._client is not None
        # The driver timeout applies per round trip. Bound the full fetch, including pool acquisition.
        fetch_timeout = self.timeout * 2
        async with self._get_slots():
            if len(batch) == 1:
                q, d = batch[0]
                score = await asyncio.wait_for(
                    self._client.fetch_single(
                        f"SELECT PREDICTION({self.model_name} USING :q AS DATA1, :d AS DATA2) FROM DUAL",
                        {"q": q, "d": d},
                        timeout=self.timeout,
                    ),
                    timeout=fetch_timeout,
                )
                return [float(score)]
            items = [{"q": q, "d": d} for q, d in batch]
            scores = await asyncio.wait_for(
                self._client.fetch_json_table_batch(
                    f"SELECT jt.idx, PREDICTION({self.model_name} USING jt.q AS DATA1, jt.d AS DATA2) "
                    "FROM JSON_TABLE(:payload, '$[*]' COLUMNS "
                    "(idx FOR ORDINALITY, q VARCHAR2(4000) PATH '$.q', d VARCHAR2(4000) PATH '$.d')) jt "
                    "ORDER BY jt.idx",
                    items,
                    timeout=self.timeout,
                ),
                timeout=fetch_timeout,
            )
            return [float(s) for s in scores]

    async def _score_batch(self, batch: list[tuple[str, str]]) -> list[float]:
        clipped = [self._clip_pair(q, d) for q, d in batch]
        return await self._score_clipped_batch(clipped)

    @staticmethod
    def _scatter_scores(batch_results: list[list[float]], index_map: list[int]) -> list[float]:
        unique_scores = [score for batch_scores in batch_results for score in batch_scores]
        return [unique_scores[idx] for idx in index_map]

    async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not self._initialized:
            raise RuntimeError("OracleInDbCrossEncoder not initialized. Call initialize() first.")
        if not pairs:
            return []
        clipped = [self._clip_pair(q, d) for q, d in pairs]
        unique_pairs, index_map = dedupe_pairs(clipped)
        batches = partition_balanced_batches(unique_pairs, self.batch_size, self.max_concurrent)
        results = list(await asyncio.gather(*(self._score_clipped_batch(batch) for batch in batches)))
        scores = self._scatter_scores(results, index_map)
        self._observe_raw_scores(scores)
        return scores


class OracleInDbEmbeddings(Embeddings):
    """In-database Oracle AI Database 26ai ONNX embeddings via ``VECTOR_EMBEDDING``."""

    def __init__(
        self,
        *,
        database_url: str | None,
        schema: str | None = None,
        model_name: str = "HS_EMBED_1",
        batch_size: int = 32,
        max_concurrent: int = DEFAULT_EMBEDDINGS_ORACLE_MAX_CONCURRENT,
        dimensions: int | None = None,
        query_prefix: str = "",
        passage_prefix: str = "",
        query_cache_size: int = DEFAULT_EMBEDDINGS_ORACLE_QUERY_CACHE_SIZE,
        query_cache_ttl: float = DEFAULT_EMBEDDINGS_ORACLE_QUERY_CACHE_TTL,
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
            OracleInDbClient(
                database_url,
                schema=schema,
                max_concurrent=self.max_concurrent_requests,
                pool_spec=OraclePoolSpec(pool_key=f"embed:{self.model_name}", min_sessions=1),
            )
            if database_url
            else None
        )
        self._query_cache = QueryEmbeddingCache(
            max_size=query_cache_size,
            ttl_seconds=query_cache_ttl,
            namespace=self.model_name,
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

    async def aclose(self, *, force: bool = False) -> None:
        """Close this embeddings provider's dedicated Oracle connection pool and clear query cache."""
        self._initialized = False
        self._query_cache.clear()
        if isinstance(self._client, OracleInDbClient):
            await self._client.aclose(force=force)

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

    async def encode_query(self, texts: list[str]) -> list[list[float]]:
        """Encode recall queries with exact-text LRU+TTL caching and async singleflight."""
        if not self._initialized:
            raise RuntimeError("OracleInDbEmbeddings not initialized. Call initialize() first.")
        if not texts:
            return []
        effective = [
            truncate_utf8_bytes(f"{self.query_prefix}{text}" if self.query_prefix else text, ORACLE_EMBED_MAX_BYTES)
            for text in texts
        ]
        return await self._query_cache.get_or_compute(effective, self.encode)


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
        query_focus_window=oracle_cfg.query_focus_window,
        prewarm_sessions=oracle_cfg.prewarm_sessions,
        sigmoid_temperature=oracle_cfg.sigmoid_temperature,
        outputs_raw_logits=oracle_cfg.outputs_raw_logits,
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
        query_cache_size=getattr(
            config, "embeddings_oracle_query_cache_size", DEFAULT_EMBEDDINGS_ORACLE_QUERY_CACHE_SIZE
        ),
        query_cache_ttl=getattr(config, "embeddings_oracle_query_cache_ttl", DEFAULT_EMBEDDINGS_ORACLE_QUERY_CACHE_TTL),
    )
