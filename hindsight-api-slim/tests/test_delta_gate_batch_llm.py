"""Memories asked about together keep the ones that could change the page (#6315).

One request with many questions leans to "no" on borderline memories (#7261), and a memory the
gate drops never reaches the page. The mechanics are covered in ``test_decision_engine.py``; this
asks the real decision model, then has an independent judge read what it dropped.
"""

from __future__ import annotations

import pytest

from hindsight_api.config import DEFAULT_MENTAL_MODEL_DELTA_GATE_BATCH_DROP_ABOVE
from hindsight_api.engine.decision_model import decision_engine
from tests.llm_judge import assert_meets_criteria

pytestmark = pytest.mark.hs_llm_core

_TOPIC = "What is the state and plan of the Atlas project, the move of the billing database to PostgreSQL?"
_PAGE = """# Atlas

## Plan
Billing moves from MySQL 8 to PostgreSQL 18 on 14 March, in one weekend window. Marta Reis leads it.

## How
Change data capture runs on Debezium through the shared Kafka cluster. Northwind Hosting provides the servers in Porto.

## Risks
The invoice export job still uses MySQL-only syntax. Finance closes the quarter on 31 March and needs billing up.
"""
_RELEVANT = [
    "The invoice export job was rewritten in standard SQL.",
    "Ivo Lima will replace Marta Reis on every project she leads.",
    "The company froze all production changes between 10 and 20 March.",
]
_BORDERLINE = [
    "Northwind Hosting announced a power maintenance in Porto on 14 and 15 March.",
    "The Kafka cluster will be unavailable on the second weekend of March.",
    "Finance brought the quarter close forward to 20 March.",
]
_UNRELATED = [
    "The mobile app now supports dark mode.",
    "The office coffee machine is replaced in March.",
    "The analytics team uses BigQuery for its dashboards.",
    "The recruiting team hired two designers.",
    "The marketing site moved from WordPress to a static generator.",
    "The company picnic is on 14 June.",
]


async def test_a_batch_drops_only_memories_that_leave_the_page_as_it_is():
    model = decision_engine("reflect")
    if model is None:
        pytest.skip("needs a decision model (HINDSIGHT_API_DECISION_MODEL_*)")
    memories = [
        memory for group in zip(_UNRELATED[:3], _RELEVANT, _UNRELATED[3:], _BORDERLINE, strict=True) for memory in group
    ]

    verdicts = await model.could_change_page_batch(
        _TOPIC, _PAGE, memories, DEFAULT_MENTAL_MODEL_DELTA_GATE_BATCH_DROP_ABOVE
    )

    dropped = [memory for memory, could_change in zip(memories, verdicts, strict=True) if not could_change]
    assert dropped, "the batch dropped nothing, so it filters nothing"
    await assert_meets_criteria(
        response="\n".join(f"- {memory}" for memory in dropped),
        criteria=(
            "Every listed memory is unrelated to the page: none of them changes, adds to, or puts at risk the "
            "plan, people, dates, suppliers or systems the page describes."
        ),
        context=f"Page topic: {_TOPIC}\n\nThe page:\n{_PAGE}\n\nThe response lists the memories left out of the page.",
    )
