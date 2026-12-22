"""Shared doubles, fixtures and row writers for the Oracle Wave-4 test modules.

The doubles stand in for the external ML/LLM edges only (embeddings, cross-encoder, LLM);
every database path in the E2E tests runs against the verified Autonomous test connection.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest_asyncio

from hindsight_api.config import clear_config_cache
from hindsight_api.engine.cross_encoder import CrossEncoderModel
from hindsight_api.engine.embeddings import Embeddings
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.query_analyzer import DateparserQueryAnalyzer
from hindsight_api.engine.response_models import LLMCallResult, TokenUsage
from hindsight_api.engine.schema import fq_store_table, fq_table
from hindsight_api.engine.task_backend import WorkerTaskBackend
from hindsight_api.tracing import unregister_span_recorder


def unit_vec_floats(index: int, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


def unit_vec(index: int, dim: int = 384) -> str:
    return str(unit_vec_floats(index, dim))


class StubCrossEncoder(CrossEncoderModel):
    """A cross-encoder member that returns scripted logits, or raises ``error``."""

    def __init__(self, provider: str, **opts: Any) -> None:
        self._provider = provider
        self._scores: list[float] | None = opts.get("scores")
        self._error: Exception | None = opts.get("error")
        if opts.get("sigmoid_temperature") is not None:
            self.sigmoid_temperature = opts["sigmoid_temperature"]

    @property
    def provider_name(self) -> str:
        return self._provider

    async def initialize(self) -> None:
        return None

    async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self._error is not None:
            raise self._error
        assert self._scores is not None
        return list(self._scores[: len(pairs)])


class StubEmbeddings(Embeddings):
    """Embeds every text as the same unit vector, ``default_index``."""

    def __init__(self, *, default_index: int = 1, dim: int = 384) -> None:
        self._dim = dim
        self.default_index = default_index

    @property
    def provider_name(self) -> str:
        return "stub"

    @property
    def dimension(self) -> int:
        return self._dim

    async def initialize(self) -> None:
        return None

    async def encode(self, texts: list[str]) -> list[list[float]]:
        vec = unit_vec_floats(self.default_index, self._dim)
        return [list(vec) for _ in texts]


class StubLLM:
    """Minimal external-LLM boundary double that records calls and returns scripted JSON."""

    provider = "stub"

    def __init__(self, responder: Callable[[str, list[dict[str, Any]]], str]) -> None:
        self._responder = responder
        self.calls: list[tuple[str, list[dict[str, Any]]]] = []

    def with_config(self, *_args: Any, **_kwargs: Any) -> StubLLM:
        return self

    async def cleanup(self) -> None:
        return None

    async def call(self, *, messages: list[dict[str, Any]], scope: str = "", **kwargs: Any) -> LLMCallResult:
        self.calls.append((scope, messages))
        raw = self._responder(scope, messages)
        response_format = kwargs.get("response_format")
        skip_validation = bool(kwargs.get("skip_validation", False))
        if response_format is not None and not skip_validation:
            content: Any = response_format.model_validate_json(raw)
        elif skip_validation:
            content = json.loads(raw)
        else:
            content = raw
        return LLMCallResult(content=content, usage=TokenUsage())


@pytest_asyncio.fixture(scope="function")
async def oracle_engine(oracle_db_url: str) -> AsyncIterator[MemoryEngine]:
    """Initialize a real MemoryEngine backed by live Oracle 26ai with stubbed ML/LLM edges."""
    old_backend = os.environ.get("HINDSIGHT_API_DATABASE_BACKEND")
    os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = "oracle"
    clear_config_cache()
    engine = MemoryEngine(
        db_url=oracle_db_url,
        memory_llm_provider="openai",
        memory_llm_api_key="test-key",
        memory_llm_model="gpt-4o-mini",
        embeddings=StubEmbeddings(default_index=1, dim=384),
        cross_encoder=StubCrossEncoder("oracle", scores=[1.0] * 32, sigmoid_temperature=3.5),
        query_analyzer=DateparserQueryAnalyzer(),
        pool_min_size=2,
        pool_max_size=6,
        run_migrations=False,
        task_backend=WorkerTaskBackend(),
        skip_llm_verification=True,
    )
    await engine.initialize()
    try:
        yield engine
    finally:
        try:
            await engine.close()
        finally:
            unregister_span_recorder(engine._llm_recorder)
        if old_backend is None:
            os.environ.pop("HINDSIGHT_API_DATABASE_BACKEND", None)
        else:
            os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = old_backend
        clear_config_cache()


async def _delete_bank_rows(backend: Any, bank_id: str) -> None:
    async with backend.acquire() as conn:
        await conn.execute(
            f"DELETE FROM {fq_store_table('observation_sources')} "
            f"WHERE observation_id IN (SELECT id FROM {fq_store_table('memory_units')} WHERE bank_id = $1)",
            bank_id,
        )
        for table_fn, table_name in (
            (fq_table, "async_operations"),
            (fq_table, "mental_models"),
            (fq_store_table, "memory_units"),
            (fq_store_table, "documents"),
            (fq_table, "banks"),
        ):
            await conn.execute(f"DELETE FROM {table_fn(table_name)} WHERE bank_id = $1", bank_id)


@pytest_asyncio.fixture(scope="function")
async def oracle_bank(oracle_engine: MemoryEngine) -> AsyncIterator[tuple[MemoryEngine, Any, str]]:
    """Create and clean up an isolated bank in live Oracle 26ai."""
    backend = oracle_engine._backend
    bank_id = f"w4-{uuid.uuid4().hex[:12]}"
    async with backend.acquire() as conn:
        await conn.execute(f"INSERT INTO {fq_table('banks')} (bank_id, name) VALUES ($1, $2)", bank_id, bank_id)
    try:
        yield oracle_engine, backend, bank_id
    finally:
        await _delete_bank_rows(backend, bank_id)


async def insert_unit(conn: Any, bank_id: str, **row: Any) -> None:
    """Insert one memory unit; ``source_ids`` makes it an observation's sources list."""
    source_ids: list[uuid.UUID] | None = row.get("source_ids")
    await conn.execute(
        f"INSERT INTO {fq_store_table('memory_units')} "
        "(id, bank_id, text, context, fact_type, embedding, tags, metadata, "
        "source_memory_ids, proof_count, event_date, created_at, updated_at) "
        "VALUES ($1, $2, $3, 'ctx', $4, $5::vector, $6, $7, $8, $9, $10, $10, $10)",
        row["uid"],
        bank_id,
        row["text"],
        row["fact_type"],
        row["emb"],
        row["tags"],
        row.get("metadata") or {},
        source_ids,
        len(source_ids) if source_ids else 1,
        row["event_date"],
    )


def assert_no_connection_details(text: str, url: str) -> None:
    """Check for connection information without displaying any credential on failure."""
    from hindsight_api.engine.db.oracle import _oracle_connect_params

    params = _oracle_connect_params(url)
    fields = {"url": url, **{key: params[key] for key in ("user", "password", "dsn")}}
    assert "oracle" not in text.lower()
    leaked = [label for label, value in fields.items() if value and value in text]
    assert not leaked, f"Unexpected connection fields in response: {leaked}"
