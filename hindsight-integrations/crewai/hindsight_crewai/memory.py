"""Use CrewAI's text-level Memory API so Hindsight owns extraction and embeddings."""

from __future__ import annotations

from typing import Any, Literal

from crewai.memory import MemoryMatch, MemoryRecord, MemoryScope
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


class HindsightMemory(MemoryScope):
    """One bank is a runtime-bound scope. Agent copies must never build a default Memory."""

    model_config = ConfigDict(extra="forbid")
    root_path: Literal["/"] = Field(default="/", frozen=True)
    backend: InstanceOf[HindsightStorage] = Field(exclude=True, repr=False)
    root_scope: None = Field(default=None, frozen=True)
    default_importance: float = Field(default=0.5, ge=0.0, le=1.0)
    write_disabled: bool = Field(default=False, alias="read_only")

    @property
    def read_only(self) -> bool:
        return self.write_disabled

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
