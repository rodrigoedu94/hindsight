"""A destructive delta cannot replace curated preferences, even without a validator (LIN-902)."""

import json
from collections.abc import AsyncIterator

import pytest
from hindsight_client import Hindsight
from hindsight_client_api.models.create_mental_model_request import CreateMentalModelRequest
from hindsight_client_api.models.mental_model_trigger_input import MentalModelTriggerInput

from hindsight_system_tests import LLMStub, reflect_loop, wait_until_settled
from hindsight_system_tests.payloads import consolidation, extracted, fact, remove_block_saying
from hindsight_system_tests.steps import anchor_for

pytestmark = pytest.mark.asyncio

_BANK = "ai-hub"
_MODEL = "user-preferences"
_QUERY = "Which launch rules apply to Atlas?"
_REQUIRED = "Keep the gate closed."
_BODY = f"## Atlas\n\nCheck the orbit.\n\n{_REQUIRED}\n"


@pytest.fixture
async def preferences(client: Hindsight, llm: LLMStub) -> AsyncIterator[str]:
    # The policy targets a fixed pair. Never reuse or clean up an existing bank.
    assert _BANK not in {bank.bank_id for bank in (await client.banks.list_banks(q=_BANK)).banks}
    await client.acreate_bank(bank_id=_BANK, name="Synthetic Atlas rules")
    try:
        llm.on_step("consolidate").returns(consolidation())
        reflect_loop(llm, answer=_BODY, query=_QUERY)
        await _retain(client, llm, "Atlas launches require two checks.")
        created = await client.mental_models.create_mental_model(
            _BANK,
            CreateMentalModelRequest(
                id=_MODEL,
                name="Atlas rules",
                source_query=_QUERY,
                trigger=MentalModelTriggerInput(mode="delta", fact_types=["world"], exclude_mental_models=True),
            ),
        )
        assert created.mental_model_id == _MODEL
        await wait_until_settled(client, _BANK)
        await _retain(client, llm, "Atlas has another launch scheduled.")
        llm.on_step("mental_model_delta").answers_with(remove_block_saying(_REQUIRED))
        yield _MODEL
    finally:
        await client.banks.delete_bank(_BANK)


async def _retain(client: Hindsight, llm: LLMStub, text: str) -> None:
    llm.on_step("extract_facts", contains=text).returns(extracted(fact(text, entities=["Atlas"])))
    await client.aretain(bank_id=_BANK, content=text)
    await wait_until_settled(client, _BANK)


async def test_refusal_preserves_the_page_and_pauses_automatic_refresh(
    client: Hindsight, llm: LLMStub, preferences: str
) -> None:
    models = client.mental_models
    before = await models.get_mental_model(_BANK, preferences, detail="full")
    assert before.content == _BODY
    assert before.last_refresh_failed_at is None
    history = await models.get_mental_model_history(_BANK, preferences)
    submitted = await models.refresh_mental_model(_BANK, preferences)
    await wait_until_settled(client, _BANK, allow_failed=True)
    status = await client.operations.get_operation_status(_BANK, submitted.operation_id)
    assert status.status == "failed"
    assert status.details is not None
    assert status.details.outcome == "refresh_failed_candidate_rejected"
    assert status.details.failure_reason == "candidate_rejected"
    after = await models.get_mental_model(_BANK, preferences, detail="full")
    assert after.content == before.content
    assert after.last_memory_seen_at == before.last_memory_seen_at
    assert after.last_refreshed_at == before.last_refreshed_at
    assert after.last_refresh_failed_at is not None
    assert (await client.banks.get_agent_stats(_BANK)).paused_mental_models == 1
    records = await models.get_mental_model_history(_BANK, preferences)
    assert isinstance(records, list)
    refusal, *older = records
    assert older == history
    assert refusal["kind"] == "refresh_failed"
    assert refusal["failure_reason"] == "candidate_rejected"

    # The next delta sees the entire document with the same section and block ids.
    preview = await models.dry_run_refresh_mental_model(_BANK, preferences)
    calls = [call for call in llm.calls if anchor_for("mental_model_delta") in call.all_text]
    assert len(calls) == 2
    documents = [json.loads(call.user_text.split("```json\n", 1)[1].split("\n```", 1)[0]) for call in calls]
    assert documents[0] == documents[1]
    assert not preview.would_persist
    assert preview.preview_content == _BODY
    assert preview.diff == ""
    assert await models.get_mental_model_history(_BANK, preferences) == records
    unchanged = await models.get_mental_model(_BANK, preferences, detail="full")
    assert unchanged.last_refresh_failed_at == after.last_refresh_failed_at
