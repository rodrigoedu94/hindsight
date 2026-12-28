"""Values from a full mental model read, preserved for refresh comparisons."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self


@dataclass(frozen=True)
class RefreshSnapshot:
    id: str
    source_query: str
    content: str
    structured_content: dict[str, Any] | None
    reflect_response: dict[str, Any] | None
    last_refreshed_at: str | None
    last_memory_seen_at: str | None
    last_refresh_failed_at: str | None

    @classmethod
    def from_model(cls, model: Mapping[str, Any]) -> Self:
        return cls(
            id=model["id"],
            source_query=model["source_query"],
            content=model["content"],
            structured_content=model["structured_content"],
            reflect_response=model["reflect_response"],
            last_refreshed_at=model["last_refreshed_at"],
            last_memory_seen_at=model["last_memory_seen_at"],
            last_refresh_failed_at=model["last_refresh_failed_at"],
        )
