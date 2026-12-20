"""Oracle AI Database 26ai configuration constants and reranker member config.

Isolated from :mod:`hindsight_api.config` so upstream configuration additions
merge cleanly while keeping all ``HINDSIGHT_API_*`` symbols re-exported at the
top-level config module for backward compatibility.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

ENV_EMBEDDINGS_ORACLE_MODEL = "HINDSIGHT_API_EMBEDDINGS_ORACLE_MODEL"
ENV_EMBEDDINGS_ORACLE_BATCH_SIZE = "HINDSIGHT_API_EMBEDDINGS_ORACLE_BATCH_SIZE"
ENV_EMBEDDINGS_ORACLE_MAX_CONCURRENT = "HINDSIGHT_API_EMBEDDINGS_ORACLE_MAX_CONCURRENT"
ENV_EMBEDDINGS_ORACLE_DIMENSIONS = "HINDSIGHT_API_EMBEDDINGS_ORACLE_DIMENSIONS"
ENV_EMBEDDINGS_ORACLE_DATABASE_URL = "HINDSIGHT_API_EMBEDDINGS_ORACLE_DATABASE_URL"
ENV_EMBEDDINGS_ORACLE_QUERY_CACHE_SIZE = "HINDSIGHT_API_EMBEDDINGS_ORACLE_QUERY_CACHE_SIZE"
ENV_EMBEDDINGS_ORACLE_QUERY_CACHE_TTL = "HINDSIGHT_API_EMBEDDINGS_ORACLE_QUERY_CACHE_TTL"

ENV_RERANKER_ORACLE_MODEL = "HINDSIGHT_API_RERANKER_ORACLE_MODEL"
ENV_RERANKER_ORACLE_BATCH_SIZE = "HINDSIGHT_API_RERANKER_ORACLE_BATCH_SIZE"
ENV_RERANKER_ORACLE_MAX_CONCURRENT = "HINDSIGHT_API_RERANKER_ORACLE_MAX_CONCURRENT"
ENV_RERANKER_ORACLE_MAX_CHARS = "HINDSIGHT_API_RERANKER_ORACLE_MAX_CHARS"
ENV_RERANKER_ORACLE_TIMEOUT = "HINDSIGHT_API_RERANKER_ORACLE_TIMEOUT"
ENV_RERANKER_ORACLE_DATABASE_URL = "HINDSIGHT_API_RERANKER_ORACLE_DATABASE_URL"
ENV_RERANKER_ORACLE_QUERY_FOCUS_WINDOW = "HINDSIGHT_API_RERANKER_ORACLE_QUERY_FOCUS_WINDOW"
ENV_RERANKER_ORACLE_PREWARM_SESSIONS = "HINDSIGHT_API_RERANKER_ORACLE_PREWARM_SESSIONS"
ENV_RERANKER_ORACLE_SIGMOID_TEMPERATURE = "HINDSIGHT_API_RERANKER_ORACLE_SIGMOID_TEMPERATURE"

ENV_ORACLE_VECTOR_SEARCH = "HINDSIGHT_API_ORACLE_VECTOR_SEARCH"
ENV_ORACLE_VECTOR_TARGET_ACCURACY = "HINDSIGHT_API_ORACLE_VECTOR_TARGET_ACCURACY"
ENV_ORACLE_STATEMENT_CACHE_SIZE = "HINDSIGHT_API_ORACLE_STATEMENT_CACHE_SIZE"
ENV_ORACLE_USE_PROPERTY_GRAPH = "HINDSIGHT_API_ORACLE_USE_PROPERTY_GRAPH"
ENV_ORACLE_PGQ_MAX_HOPS = "HINDSIGHT_API_ORACLE_PGQ_MAX_HOPS"

DEFAULT_EMBEDDINGS_ORACLE_MODEL = "HS_EMBED_1"
DEFAULT_EMBEDDINGS_ORACLE_BATCH_SIZE = 32
# Conservative default (2) leaves headroom within Oracle Always Free's 30-session cap.
DEFAULT_EMBEDDINGS_ORACLE_MAX_CONCURRENT = 2
DEFAULT_EMBEDDINGS_ORACLE_QUERY_CACHE_SIZE = 512
DEFAULT_EMBEDDINGS_ORACLE_QUERY_CACHE_TTL = 300.0

DEFAULT_RERANKER_ORACLE_MODEL = "HS_RERANK_1"
DEFAULT_RERANKER_ORACLE_BATCH_SIZE = 32
DEFAULT_RERANKER_ORACLE_MAX_CONCURRENT = 4
DEFAULT_RERANKER_ORACLE_MAX_CHARS = 4000
DEFAULT_RERANKER_ORACLE_TIMEOUT = 60.0
DEFAULT_RERANKER_ORACLE_QUERY_FOCUS_WINDOW = True
# -1 selects automatic prewarm (min(max_concurrent, 2)); explicit 0 disables prewarming.
DEFAULT_RERANKER_ORACLE_PREWARM_SESSIONS = -1
# Temperature scaling for Oracle in-DB cross-encoder logits (e.g. HS_RERANK_1):
# T=3.5 prevents +3.5..+7.0 logits from saturating at 0.97..0.999 where recency
# boosts can override semantic ranking while keeping strict monotonicity.
DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE = 3.5

VALID_ORACLE_VECTOR_SEARCH = ("exact", "approx")
DEFAULT_ORACLE_VECTOR_SEARCH = "exact"
DEFAULT_ORACLE_VECTOR_TARGET_ACCURACY = 95
DEFAULT_ORACLE_STATEMENT_CACHE_SIZE = 0
DEFAULT_ORACLE_USE_PROPERTY_GRAPH = True
DEFAULT_ORACLE_PGQ_MAX_HOPS = 2


def _env_str(base: str, suffix: str, default: str) -> str:
    raw = os.getenv(f"{base}{suffix}")
    return raw.strip() if raw and raw.strip() else default


def _env_opt_str(base: str, suffix: str) -> str | None:
    raw = os.getenv(f"{base}{suffix}")
    return raw.strip() if raw and raw.strip() else None


def _env_int(base: str, suffix: str, default: int) -> int:
    raw = os.getenv(f"{base}{suffix}")
    if not raw or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"Invalid {base}{suffix}: expected an integer, got {raw!r}") from e


def _env_float(base: str, suffix: str, default: float) -> float:
    raw = os.getenv(f"{base}{suffix}")
    if not raw or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ValueError(f"Invalid {base}{suffix}: expected a number, got {raw!r}") from e


def _env_bool(base: str, suffix: str, default: bool) -> bool:
    raw = os.getenv(f"{base}{suffix}")
    if not raw or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid {base}{suffix}: expected a boolean, got {raw!r}")


def _env_opt_bool(base: str, suffix: str) -> bool | None:
    raw = os.getenv(f"{base}{suffix}")
    if not raw or not raw.strip():
        return None
    return _env_bool(base, suffix, False)


def _env_positive_float(base: str, suffix: str, default: float) -> float:
    val = _env_float(base, suffix, default)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Invalid {base}{suffix}: expected a finite number > 0, got {val!r}")
    return val


@dataclass(frozen=True)
class OracleRerankerConfig:
    """Settings for an Oracle 26ai in-database ONNX reranker member."""

    model: str
    batch_size: int
    max_concurrent: int
    max_chars: int
    timeout: float
    database_url: str | None
    query_focus_window: bool = DEFAULT_RERANKER_ORACLE_QUERY_FOCUS_WINDOW
    prewarm_sessions: int = DEFAULT_RERANKER_ORACLE_PREWARM_SESSIONS
    sigmoid_temperature: float = DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE
    outputs_raw_logits: bool | None = None

    @classmethod
    def from_env(cls, base: str) -> "OracleRerankerConfig":
        """Read one member's Oracle in-DB reranker settings from *base*."""
        return cls(
            model=_env_str(base, "ORACLE_MODEL", DEFAULT_RERANKER_ORACLE_MODEL),
            batch_size=_env_int(base, "ORACLE_BATCH_SIZE", DEFAULT_RERANKER_ORACLE_BATCH_SIZE),
            max_concurrent=_env_int(base, "ORACLE_MAX_CONCURRENT", DEFAULT_RERANKER_ORACLE_MAX_CONCURRENT),
            max_chars=_env_int(base, "ORACLE_MAX_CHARS", DEFAULT_RERANKER_ORACLE_MAX_CHARS),
            timeout=_env_float(base, "ORACLE_TIMEOUT", DEFAULT_RERANKER_ORACLE_TIMEOUT),
            database_url=_env_opt_str(base, "ORACLE_DATABASE_URL"),
            query_focus_window=_env_bool(
                base,
                "ORACLE_QUERY_FOCUS_WINDOW",
                DEFAULT_RERANKER_ORACLE_QUERY_FOCUS_WINDOW,
            ),
            prewarm_sessions=_env_int(
                base,
                "ORACLE_PREWARM_SESSIONS",
                DEFAULT_RERANKER_ORACLE_PREWARM_SESSIONS,
            ),
            sigmoid_temperature=_env_positive_float(
                base,
                "ORACLE_SIGMOID_TEMPERATURE",
                DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE,
            ),
            outputs_raw_logits=_env_opt_bool(base, "ORACLE_OUTPUTS_RAW_LOGITS"),
        )
