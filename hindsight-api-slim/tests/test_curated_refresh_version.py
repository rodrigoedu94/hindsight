"""A curated refresh may write only against the snapshot it read (LIN-902)."""

import asyncio
from dataclasses import dataclass
from typing import Any, NoReturn
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine import memory_engine
from hindsight_api.engine.mental_model_refresh import RefreshMode
from hindsight_api.engine.reflect import agent as reflect_agent
from hindsight_api.engine.reflect.models import StructuredOutputResult
from hindsight_api.engine.reflect.structured_doc import document_from_sections, render_document, split_markdown
from hindsight_api.engine.response_models import ReflectResult
from hindsight_api.extensions.operation_validator import MentalModelAppendApproval, ValidationResult
from hindsight_api.models import RequestContext
from hindsight_api.worker.exceptions import DeferOperation
from tests.conftest import stub_refresh_has_sources
from tests.snapshots import RefreshSnapshot
from tests.test_refresh_outcome_metadata import _FACTS, _SCHEMA, _CandidateValidator, _patch_delta_llm
from tests.test_refresh_outcome_metadata import bank_with_model as bank_with_model

_BODY = "# Team\n\nKeep A.\n\nKeep B.\n"
_APPEND = _BODY + "\nKeep C.\n"
_HEADING = {"heading": "Team\n\nKeep A.\n\nKeep B.", "level": 1}
_COLLAPSED = document_from_sections({"sections": [_HEADING]})
_REPAIRED = split_markdown(_BODY).model_dump()


@dataclass
class _Page:
    memory: memory_engine.MemoryEngine
    bank: str
    before: RefreshSnapshot
    context: RequestContext
    trigger_mode: RefreshMode


@pytest.fixture(params=["full", "delta"])
async def page(
    request: pytest.FixtureRequest,
    bank_with_model: tuple[memory_engine.MemoryEngine, str, dict[str, Any]],
    request_context: RequestContext,
    monkeypatch: pytest.MonkeyPatch,
) -> _Page:
    memory, bank, mm = bank_with_model
    monkeypatch.setattr(memory_engine, "_CURATED_PREFERENCES", (bank, mm["id"]))
    stub_refresh_has_sources(monkeypatch, memory)
    before = await memory.update_mental_model(
        bank,
        mm["id"],
        content=_BODY,
        structured_content=_COLLAPSED.model_dump(),
        trigger={"mode": request.param},
        request_context=request_context,
    )
    assert render_document(_COLLAPSED) == _BODY
    assert before is not None
    return _Page(memory, bank, RefreshSnapshot.from_model(before), request_context, before["trigger"]["mode"])


@pytest.mark.parametrize("change", ["stable", "manual", "structure", "resave", "budget"])
async def test_approved_append_checks_the_locked_snapshot(
    page: _Page, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    memory, bank, before, request_context = page.memory, page.bank, page.before, page.context
    model = before.id
    proposed = document_from_sections({"sections": [{**_HEADING, "blocks": ["Keep C."]}]})
    assert render_document(proposed) == _APPEND
    approval = MentalModelAppendApproval(before.source_query, _BODY, _APPEND)
    validator = _CandidateValidator([ValidationResult(allowed=True, append_approval=approval)])
    monkeypatch.setattr(memory, "_operation_validator", validator)
    reply = ReflectResult(text=_APPEND, document=proposed, based_on={"observation": _FACTS})
    monkeypatch.setattr(memory, "reflect_async", AsyncMock(return_value=reply))
    _patch_delta_llm(
        monkeypatch,
        memory,
        returns=[{"op": "append_block", "section_id": _COLLAPSED.sections[0].id, "text": "Keep C."}],
    )
    if change == "stable":
        result = await memory.refresh_mental_model(bank, model, request_context=request_context)
        assert result is not None
        assert result["content"] == _APPEND
        assert result["structured_content"] == proposed.model_dump()
    else:
        # This fires between the unlocked pre-image read and SELECT FOR UPDATE.
        edits: dict[str, dict[str, Any]] = {
            "manual": {"content": _BODY},
            "structure": {"structured_content": _REPAIRED},
            "resave": {"content": _BODY, "structured_content": _COLLAPSED.model_dump()},
            "budget": {"max_tokens": 512},
        }
        embed = memory._mental_model_embedding_vector
        edited: RefreshSnapshot | None = None

        async def edit_during_embedding(*args: str) -> list[float] | None:
            nonlocal edited
            monkeypatch.setattr(memory, "_mental_model_embedding_vector", embed)
            row = await memory.update_mental_model(bank, model, **edits[change], request_context=request_context)
            assert row is not None
            edited = RefreshSnapshot.from_model(row)
            return await embed(*args)

        monkeypatch.setattr(memory, "_mental_model_embedding_vector", edit_during_embedding)
        with pytest.raises(DeferOperation):
            await memory.refresh_mental_model(bank, model, request_context=request_context)
        after = await memory.get_mental_model(bank, model, request_context=request_context)
        assert after is not None and edited is not None
        assert after["content"] == edited.content == _BODY
        assert after["structured_content"] == edited.structured_content
        assert after["reflect_response"] == edited.reflect_response
        assert after["last_refreshed_at"] == edited.last_refreshed_at
        assert after["last_memory_seen_at"] == edited.last_memory_seen_at
    assert [ctx.refresh_mode for ctx in validator.seen] == [page.trigger_mode]


@pytest.mark.parametrize("outcome", ["unchanged", "no_facts", "rejected", "empty", "extraction"])
async def test_structure_edit_defers_initial_write(page: _Page, monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    memory, bank, before, request_context = page.memory, page.bank, page.before, page.context
    model = before.id
    if outcome == "no_facts":
        monkeypatch.setattr(memory, "_siblings_are_a_source", AsyncMock(return_value=False))
    if outcome == "extraction":
        await memory.update_mental_model(
            bank, model, trigger={"response_schema": _SCHEMA}, request_context=request_context
        )
        monkeypatch.setattr(
            reflect_agent,
            "_generate_structured_output",
            AsyncMock(return_value=StructuredOutputResult(error="invalid")),
        )
    identical = outcome in ("unchanged", "extraction")
    _patch_delta_llm(monkeypatch, memory, returns=[] if identical else RuntimeError("invalid"))
    reply = ReflectResult(
        text="" if outcome == "empty" else _BODY,
        document=_COLLAPSED if identical else None,
        based_on={"observation": [] if outcome == "no_facts" else _FACTS},
    )
    monkeypatch.setattr(memory, "reflect_async", AsyncMock(return_value=reply))
    update = memory.update_mental_model
    history = await memory.get_mental_model_history(bank, model, request_context=request_context)

    async def repair_before_write(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
        response = kwargs["reflect_response"]
        if outcome == "no_facts":
            assert response["outcome"] == "content_preserved_no_new_facts"
        if outcome == "extraction":
            assert response["refresh_skipped"] == "structured_output_failed"
        await update(bank, model, structured_content=_REPAIRED, request_context=request_context)
        return await update(*args, **kwargs)

    monkeypatch.setattr(memory, "update_mental_model", repair_before_write)
    with pytest.raises(DeferOperation):
        await memory.refresh_mental_model(bank, model, request_context=request_context)
    after = await memory.get_mental_model(bank, model, request_context=request_context)
    assert after is not None
    assert after["structured_content"] == _REPAIRED
    assert after["content"] == before.content
    assert after["reflect_response"] == before.reflect_response
    assert after["last_refreshed_at"] == before.last_refreshed_at
    assert after["last_memory_seen_at"] == before.last_memory_seen_at
    assert after["last_refresh_failed_at"] == before.last_refresh_failed_at
    assert await memory.get_mental_model_history(bank, model, request_context=request_context) == history


_FAILURES: dict[type[BaseException], str] = {
    memory_engine.ReflectToolExecutionError: "retrieval_failed",
    memory_engine.ReflectNoAnswerError: "no_answer",
    RuntimeError: "unexpected_error",
    asyncio.CancelledError: "unexpected_error",
}


@pytest.mark.parametrize("edit", [False, True])
@pytest.mark.parametrize("failure", list(_FAILURES))
async def test_failure_before_candidate_uses_attempt_version(
    page: _Page, monkeypatch: pytest.MonkeyPatch, edit: bool, failure: type[BaseException]
) -> None:
    memory, bank, before, request_context = page.memory, page.bank, page.before, page.context
    model = before.id
    task = {"type": "refresh_mental_model", "bank_id": bank, "mental_model_id": model}
    history = await memory.get_mental_model_history(bank, model, request_context=request_context)

    async def fail(**kwargs: Any) -> NoReturn:
        if edit:
            await memory.update_mental_model(bank, model, structured_content=_REPAIRED, request_context=request_context)
        raise failure("synthetic")

    monkeypatch.setattr(memory, "reflect_async", fail)
    if failure is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            await memory._handle_refresh_mental_model(task)
        await memory.on_task_wall_timeout(task, None, "timed out", "reflect")
    else:
        with pytest.raises((memory_engine.MentalModelRefreshError, RuntimeError)) as error:
            await memory._handle_refresh_mental_model(task)
        await memory._pause_automatic_refresh_after_final_failure(task, error.value)
    after = await memory.get_mental_model(bank, model, request_context=request_context)
    records = await memory.get_mental_model_history(bank, model, request_context=request_context)
    assert after is not None and records is not None
    if edit:
        assert after["structured_content"] == _REPAIRED
        assert records == history
        assert after["last_refresh_failed_at"] is None
    else:
        assert records[0]["failure_reason"] == _FAILURES[failure]
        assert after["last_refresh_failed_at"] is not None


@pytest.mark.parametrize("phase", ["history", "pause"])
async def test_structure_repair_after_refusal_stops_remaining_writes(
    page: _Page, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    memory, bank, before, request_context = page.memory, page.bank, page.before, page.context
    model = before.id
    monkeypatch.setattr(
        memory, "reflect_async", AsyncMock(return_value=ReflectResult(text="Loss.", based_on={"observation": _FACTS}))
    )
    _patch_delta_llm(monkeypatch, memory, returns=[{"op": "remove_section", "section_id": _COLLAPSED.sections[0].id}])
    method = "_record_mental_model_refresh_failure" if phase == "history" else "_pause_automatic_refresh"
    write = getattr(memory, method)
    history = await memory.get_mental_model_history(bank, model, request_context=request_context)

    async def repair(*args: Any, **kwargs: Any) -> None:
        await memory.update_mental_model(bank, model, structured_content=_REPAIRED, request_context=request_context)
        await write(*args, **kwargs)

    monkeypatch.setattr(memory, method, repair)
    task = {"bank_id": bank, "mental_model_id": model}
    with pytest.raises(memory_engine.MentalModelRefreshError) as error:
        await memory._handle_refresh_mental_model(task)
    await memory._pause_automatic_refresh_after_final_failure(task, error.value)
    after = await memory.get_mental_model(bank, model, request_context=request_context)
    assert after is not None
    assert after["structured_content"] == _REPAIRED
    assert after["last_refresh_failed_at"] is None
    records = await memory.get_mental_model_history(bank, model, request_context=request_context)
    assert records is not None
    if phase == "history":
        assert records == history
    else:
        assert records[0]["failure_reason"] == error.value.reason


async def test_timeout_before_read_cannot_fail_a_curated_page(page: _Page) -> None:
    memory, bank, before, request_context = page.memory, page.bank, page.before, page.context
    task = {"type": "refresh_mental_model", "bank_id": bank, "mental_model_id": before.id}
    history = await memory.get_mental_model_history(bank, before.id, request_context=request_context)
    await memory.on_task_wall_timeout(task, None, "timeout", "starting")
    after = await memory.get_mental_model(bank, before.id, request_context=request_context)
    assert after is not None
    assert after["last_refresh_failed_at"] is None
    assert await memory.get_mental_model_history(bank, before.id, request_context=request_context) == history
