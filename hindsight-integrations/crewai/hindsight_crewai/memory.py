"""Use CrewAI's text-level Memory API so Hindsight owns extraction and embeddings."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal

from crewai.memory import Memory, MemoryMatch, MemoryRecord
from pydantic import ConfigDict, Field, InstanceOf
from pydantic.dataclasses import dataclass

from .storage import HindsightStorage


@dataclass(config=ConfigDict(extra="forbid"))
class _WriteOptions:
    """Match CrewAI's argument order. Reject unsupported isolation before any I/O."""

    scope: None = None
    categories: None = None
    metadata: dict[str, Any] | None = None
    importance: float | None = None
    source: None = None
    private: Literal[False] = False
    agent_role: str | None = None
    root_scope: None = None


@dataclass(config=ConfigDict(extra="forbid"))
class _RecallOptions:
    """Never widen a scoped or private query to the entire bank."""

    scope: None = None
    categories: None = None
    limit: int = 10
    depth: Literal["shallow", "deep"] = "deep"
    source: None = None
    include_private: Literal[False] = False


class HindsightMemory(Memory):
    """Crew memory backed by one Hindsight bank. Filtering belongs to HindsightStorage."""

    model_config = ConfigDict(extra="forbid")
    # Crew serializes the base Memory fields, even when the subclass excludes them.
    storage: None = Field(default=None, exclude=True, frozen=True)
    backend: InstanceOf[HindsightStorage] = Field(exclude=True, repr=False)
    root_scope: None = Field(default=None, frozen=True)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> HindsightMemory:
        # Rebuild private locks via Pydantic. CrewAI's get_default() skips their factories on Pydantic 2.13.
        fields = {name: getattr(self, name) for name in type(self).model_fields}
        return type(self)(**deepcopy(fields, memo))

    def extract_memories(self, content: str) -> list[str]:
        """Hand the original text to Hindsight for extraction during retain."""
        return [content] if content.strip() else []

    def remember(self, content: str, *args: Any, **kwargs: Any) -> MemoryRecord | None:
        if self.read_only or not content.strip():
            return None
        options = _WriteOptions(*args, **kwargs)
        role = (options.agent_role or "").strip()
        if self.backend.requires_agent and not role:
            raise ValueError("Routed memory requires an agent role for every write")
        importance = self.default_importance if options.importance is None else options.importance
        record = MemoryRecord(content=content, metadata=options.metadata or {}, importance=importance)
        self.backend.save(content, metadata=options.metadata, agent=options.agent_role)
        return record

    def remember_many(self, contents: list[str], *args: Any, **kwargs: Any) -> list[MemoryRecord]:
        for content in contents:
            self.remember(content, *args, **kwargs)
        return []

    def recall(self, query: str, *args: Any, **kwargs: Any) -> list[MemoryMatch]:
        options = _RecallOptions(*args, **kwargs)
        if options.limit <= 0:
            return []
        return [
            MemoryMatch(
                record=MemoryRecord(id=result["id"], content=result["context"], metadata=result["metadata"]),
                score=result["score"],
            )
            for result in self.backend.search(query, limit=options.limit, missing_bank_ok=True)
        ]

    def reset(self, scope: str | None = None) -> None:
        if self.read_only:
            raise ValueError("Cannot reset read-only Hindsight memory")
        if scope is not None or not self.backend.is_whole_bank:
            raise ValueError("Reset requires a single, unfiltered Hindsight bank")
        self.backend.reset()

    def reset_all(self) -> None:
        self.reset()
