"""Hindsight-CrewAI: Persistent memory for AI agent crews.

Use HindsightMemory for automatic recall and retention across crew runs.

Basic usage::

    from hindsight_crewai import configure, HindsightCrew, HindsightMemory, HindsightStorage

    configure(
        hindsight_api_url="https://api.hindsight.ai",
        api_key="hsk_...",
    )

    crew = HindsightCrew(
        agents=[...],
        tasks=[...],
        memory=HindsightMemory(
            backend=HindsightStorage(bank_id="my-crew")
        ),
    )

Per-agent banks::

    storage = HindsightStorage(
        bank_id="crew-shared",
        per_agent_banks=True,
    )
"""

from .config import (
    HindsightCrewAIConfig,
    configure,
    get_config,
    reset_config,
)
from .errors import HindsightError
from .memory import HindsightCrew, HindsightMemory
from .storage import HindsightStorage
from .tools import HindsightReflectTool

__version__ = "0.1.0"

__all__ = [
    "configure",
    "get_config",
    "reset_config",
    "HindsightCrewAIConfig",
    "HindsightStorage",
    "HindsightCrew",
    "HindsightMemory",
    "HindsightReflectTool",
    "HindsightError",
]
