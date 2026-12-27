"""CrewAI Storage backend powered by Hindsight.

HindsightMemory uses save/search/reset to retain and recall text.
"""

from __future__ import annotations

import json
import logging
from contextlib import closing
from importlib import metadata
from typing import TYPE_CHECKING, Any, Callable, Literal

from hindsight_client_api.exceptions import NotFoundException
from pydantic import TypeAdapter

from ._compat import call_sync
from .config import DEFAULT_HINDSIGHT_API_URL, get_config
from .errors import HindsightError

if TYPE_CHECKING:
    from hindsight_client import Hindsight
    from hindsight_client_api.models.recall_result import RecallResult

logger = logging.getLogger(__name__)

try:
    _VERSION = metadata.version("hindsight-crewai")
except metadata.PackageNotFoundError:
    _VERSION = "0.0.0"
_USER_AGENT = f"hindsight-crewai/{_VERSION}"
_TAGS_MATCH = TypeAdapter(Literal["any", "all", "any_strict", "all_strict", "exact"])


def _missing_bank(error: NotFoundException, bank_id: str) -> bool:
    try:
        return json.loads(error.body or "") == {"detail": f"Bank '{bank_id}' not found"}
    except (TypeError, ValueError):
        return False


def _result_metadata(result: RecallResult) -> dict[str, Any]:
    fields = {
        "type": result.type,
        "source_context": result.context,
        "occurred_start": result.occurred_start,
        "document_id": result.document_id,
    }
    data: dict[str, Any] = {key: value for key, value in fields.items() if value}
    data.update(result.metadata or {})
    if result.tags:
        data["tags"] = result.tags
    return data


class HindsightStorage:
    """CrewAI Storage backend that persists memories to Hindsight.

    Maps text operations to Hindsight's memory API:
    - save(value, metadata, agent)  -> client.retain(bank_id, content)
    - search(query, limit)          -> client.recall(bank_id, query)
    - reset()                       -> client.delete_bank() + recreate

    Args:
        bank_id: The Hindsight memory bank ID for this crew.
        hindsight_api_url: Override the configured API URL.
        api_key: Override the configured API key.
        budget: Recall budget level (low/mid/high). Overrides config.
        max_tokens: Max recall tokens. Overrides config.
        tags: Tags for retain operations. Overrides config.
        recall_tags: Tags to filter recall. Overrides config.
        recall_tags_match: Tag matching mode. Overrides config.
        per_agent_banks: If True, each agent gets its own bank
            (bank_id is suffixed with sanitized agent role). Default False.
        bank_resolver: Custom callable (bank_id, agent) -> resolved_bank_id.
            Overrides per_agent_banks if provided.
        mission: If provided, creates/updates the bank with this mission.
        verbose: Enable verbose logging. Overrides config.

    Example::

        from hindsight_crewai import configure, HindsightMemory, HindsightStorage

        configure(
            hindsight_api_url="https://api.hindsight.ai",
            api_key="hsk_...",
        )
        storage = HindsightStorage(bank_id="my-crew")
        memory = HindsightMemory(backend=storage)
    """

    def __init__(
        self,
        bank_id: str,
        hindsight_api_url: str | None = None,
        api_key: str | None = None,
        budget: str | None = None,
        max_tokens: int | None = None,
        tags: list[str] | None = None,
        recall_tags: list[str] | None = None,
        recall_tags_match: str | None = None,
        per_agent_banks: bool = False,
        bank_resolver: Callable[[str, str | None], str] | None = None,
        mission: str | None = None,
        verbose: bool | None = None,
    ):
        self._bank_id = bank_id
        self._per_agent_banks = per_agent_banks
        self._bank_resolver = bank_resolver
        self._mission = mission
        self._created_banks: set[str] = set()

        # Resolve settings: constructor args override global config
        config = get_config()
        self._api_url = hindsight_api_url or (config.hindsight_api_url if config else DEFAULT_HINDSIGHT_API_URL)
        self._api_key = api_key or (config.api_key if config else None)
        self._budget = budget or (config.budget if config else "mid")
        self._max_tokens = max_tokens or (config.max_tokens if config else 4096)
        self._tags = tags or (config.tags if config else None)
        self._recall_tags_match = recall_tags_match or (config.recall_tags_match if config else "any")
        self._recall_tags = recall_tags or (config.recall_tags if config else None)
        if self._recall_tags_match == "exact" and recall_tags == []:
            self._recall_tags = []
        self._verbose = verbose if verbose is not None else (config.verbose if config else False)

        # Eagerly create the default bank if mission is provided
        if mission:
            self._ensure_bank(self._bank_id)

    def _get_client(self) -> Hindsight:
        """Open and close each client on the same worker event loop."""
        from hindsight_client import Hindsight

        return Hindsight(
            base_url=self._api_url,
            api_key=self._api_key,
            timeout=30.0,
            user_agent=_USER_AGENT,
        )

    def _resolve_bank_id(self, agent: str | None = None) -> str:
        """Resolve the effective bank_id for this operation.

        If bank_resolver is provided, delegates to it.
        If per_agent_banks=True and agent is provided, uses
        ``f"{bank_id}-{sanitized_agent}"``.
        Otherwise returns the base bank_id.
        """
        if self._bank_resolver:
            return self._bank_resolver(self._bank_id, agent)
        if self._per_agent_banks and agent:
            sanitized = agent.lower().replace(" ", "-")
            return f"{self._bank_id}-{sanitized}"
        return self._bank_id

    def _ensure_bank(self, bank_id: str) -> None:
        """Create bank if not already created in this session."""
        if bank_id in self._created_banks:
            return

        def _create() -> None:
            with closing(self._get_client()) as client:
                client.create_bank(
                    bank_id=bank_id,
                    name=bank_id,
                    mission=self._mission,
                )

        try:
            call_sync(_create)
            self._created_banks.add(bank_id)
            if self._verbose:
                logger.info(f"Created/updated bank: {bank_id}")
        except Exception as e:
            # Bank may already exist — that's fine
            self._created_banks.add(bank_id)
            if self._verbose:
                logger.warning(f"Bank creation for {bank_id}: {e}")

    def save(
        self,
        value: str,
        metadata: dict[str, Any] | None = None,
        agent: str | None = None,
    ) -> None:
        """Store a memory to Hindsight.

        Called by CrewAI automatically after each task completes.

        Args:
            value: The task output text to store.
            metadata: Optional metadata dict from CrewAI.
            agent: Optional agent role/name that produced this output.

        Raises:
            HindsightError: If the retain operation fails.
        """
        bank_id = self._resolve_bank_id(agent)
        self._ensure_bank(bank_id)

        # Build retain metadata — Hindsight requires dict[str, str]
        retain_metadata: dict[str, str] = {"source": "crewai"}
        if agent:
            retain_metadata["agent"] = agent
        if metadata:
            for k, v in metadata.items():
                retain_metadata[k] = str(v)

        def _retain() -> None:
            with closing(self._get_client()) as client:
                client.retain(
                    bank_id=bank_id,
                    content=value,
                    context=f"crewai:task_output:{agent or 'unknown'}",
                    metadata=retain_metadata,
                    tags=self._tags,
                )

        try:
            call_sync(_retain)
            if self._verbose:
                logger.info(f"Stored memory to bank {bank_id} (agent={agent}, len={len(value)})")
        except Exception as e:
            logger.error(f"Failed to store memory: {e}")
            raise HindsightError(f"Failed to store memory: {e}") from e

    def search(
        self,
        query: str,
        limit: int = 10,
        score_threshold: float = 0.5,
        *,
        missing_bank_ok: bool = False,
    ) -> list[dict[str, Any]]:
        """Search memories in Hindsight via recall.

        Called by CrewAI automatically at the start of each task.

        Args:
            query: The search query (constructed by CrewAI from task description).
            limit: Maximum results to return.
            score_threshold: Minimum relevance score (0-1).
            missing_bank_ok: Treat a missing bank as empty on the first CrewAI read.

        Returns:
            List of dicts with keys: id, context, score, metadata.

        Raises:
            HindsightError: If the recall operation fails.
        """
        bank_id = self._resolve_bank_id(agent=None)

        try:
            recall_results = self._recall_text(query, bank_id, missing_bank_ok)
            # Convert RecallResponse to CrewAI's expected list[dict] format.
            results: list[dict[str, Any]] = []
            total = max(len(recall_results), 1)

            for i, r in enumerate(recall_results[:limit]):
                # Hindsight returns results ordered by relevance.
                # Assign descending synthetic scores.
                score = 1.0 - (i / total)

                if score < score_threshold:
                    break

                results.append(
                    {
                        "id": r.id,
                        "context": r.text,
                        "score": round(score, 4),
                        "metadata": _result_metadata(r),
                    }
                )

            if self._verbose:
                logger.info(f"Recalled {len(results)} memories from bank {bank_id} for query: {query[:80]}")

            return results

        except Exception as e:
            logger.error(f"Failed to search memories: {e}")
            raise HindsightError(f"Failed to search memories: {e}") from e

    def _recall_text(self, query: str, bank_id: str, missing_bank_ok: bool) -> list[RecallResult]:
        def _recall() -> list[RecallResult]:
            with closing(self._get_client()) as client:
                response = client.recall(
                    bank_id=bank_id,
                    query=query,
                    budget=self._budget,
                    max_tokens=self._max_tokens,
                    tags=self._recall_tags,
                    tags_match=_TAGS_MATCH.validate_python(self._recall_tags_match),
                )
                return getattr(response, "results", [])

        try:
            return call_sync(_recall)
        except NotFoundException as error:
            if missing_bank_ok and _missing_bank(error, bank_id):
                return []
            raise

    @property
    def requires_agent(self) -> bool:
        """Whether the CrewAI adapter needs an identity to route a write."""
        return self._per_agent_banks or self._bank_resolver is not None

    @property
    def is_whole_bank(self) -> bool:
        """Whether a CrewAI reset can target exactly this storage's data."""
        if self._tags or self._recall_tags:
            return False
        return not self.requires_agent and self._recall_tags_match == "any"

    def reset(self) -> None:
        """Clear all memories by deleting and recreating the bank.

        This removes all facts, entities, and mental models from the
        bank. The bank is recreated with its original mission if one
        was provided.
        """

        def _delete() -> None:
            with closing(self._get_client()) as client:
                client.delete_bank(self._bank_id)

        try:
            call_sync(_delete)
            self._created_banks.discard(self._bank_id)

            if self._verbose:
                logger.info(f"Reset bank: {self._bank_id}")

            # Recreate the bank if mission was set
            if self._mission:
                self._ensure_bank(self._bank_id)

        except Exception as e:
            logger.warning(f"Failed to reset bank: {e}")
            # Don't raise — reset is best-effort
