"""Original smoke contract, run with the verified ATP engine and deterministic providers."""

import io
import json
import uuid
import zipfile
from datetime import datetime, timezone

import pytest

from hindsight_api.engine.response_models import Budget
from hindsight_api.engine.retain.bank_utils import bank_exists
from hindsight_api.engine.transfer import export_bank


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
    await _check_uuid_bank(memory, request_context)


async def _check_uuid_bank(memory, request_context):
    """The same adapter must bind a UUID-shaped bank as text and a fact UUID as RAW."""
    bank = str(uuid.uuid4()).upper()
    backend = await memory._get_backend()
    assert not await bank_exists(backend, bank)
    context = {"bank_id": bank, "request_context": request_context}
    try:
        assert (await memory.ensure_bank_profile(**context))["bank_id"] == bank
        assert await bank_exists(backend, bank)
        ids = await memory.retain_async(**context, content="Helen owns a red bicycle.", document_id="bicycle")
        retained = {str(unit) for unit in ids}
        recall = await memory.recall_async(**context, query="Who owns a bicycle?", budget=Budget.LOW, max_tokens=500)
        matches = [str(fact.id) for fact in recall.results if str(fact.id) in retained]
        assert matches
        await memory.update_memory_unit(**context, memory_id=matches[0], state="invalidated", reason="wrong colour")
        archive = await export_bank(backend, bank, file_storage=memory._file_storage)
        with zipfile.ZipFile(io.BytesIO(archive)) as exported:
            manifest = json.loads(exported.read("manifest.json"))
            assert manifest["source_bank_id"] == bank
            assert manifest["invalidated_memory_count"] == 1
            [retired] = json.loads(exported.read("data/invalidated_memory_units.json"))
            assert retired["document_id"] == "bicycle"
            assert retired["invalidation_reason"] == "wrong colour"
    finally:
        await memory.delete_bank(**context)
    assert not await bank_exists(backend, bank)
