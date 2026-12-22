"""Original smoke contract, run with the verified ATP engine and deterministic providers."""

import uuid
from datetime import datetime, timezone

import pytest

from hindsight_api.engine.response_models import Budget


@pytest.mark.asyncio
async def test_bank_retain_recall_and_mental_model(memory, request_context):
    bank = f"e2e-oracle-{uuid.uuid4().hex[:8]}"
    context = {"bank_id": bank, "request_context": request_context}
    profile = await memory.ensure_bank_profile(**context)
    assert profile["bank_id"] == bank
    try:
        documents = (
            "Alice is a software engineer who loves Python and machine learning.",
            "Bob manages the infrastructure team and has 10 years of cloud experience.",
            "Carol is a data scientist specializing in NLP and computer vision.",
        )
        retained = set()
        for day, text in enumerate(documents, 1):
            ids = await memory.retain_async(
                **context, content=text, context="team overview", event_date=datetime(2024, 6, day, tzinfo=timezone.utc)
            )
            assert ids
            retained.update(map(str, ids))
        recall = await memory.recall_async(
            **context, query="Who works on natural language processing?", budget=Budget.LOW, max_tokens=500
        )
        assert any(str(fact.id) in retained for fact in recall.results)
        model = await memory.create_mental_model(
            **context,
            name="Team Overview",
            source_query="team members and their specialties",
            content="The team consists of Alice (Python/ML), Bob (infrastructure) and Carol (NLP/CV).",
        )
        model_id = model.get("mental_model_id") or model.get("id")
        assert model_id
        models = await memory.list_mental_models(**context)
        assert models.total > 0
        assert any((m.get("mental_model_id") or m.get("id")) == model_id for m in models.items)
    finally:
        await memory.delete_bank(bank, request_context=request_context)
