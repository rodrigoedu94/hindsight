"""Publication and preview must agree on the curated document (LIN-902)."""

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest

from hindsight_api.engine import memory_engine
from hindsight_api.engine.reflect.structured_doc import render_document, split_markdown
from hindsight_api.extensions.operation_validator import (
    MentalModelAppendApproval,
    MentalModelCandidateContext,
    ValidationResult,
)
from hindsight_api.models import RequestContext
from tests.snapshots import RefreshSnapshot
from tests.test_refresh_outcome_metadata import _FACTS, _CandidateValidator, _patch_reflect
from tests.test_refresh_outcome_metadata import bank_with_model as bank_with_model

_A = "# Equipe\n\nKeep A.\n"
_BODY = _A + "\nKeep B.\n"
_APPEND = _BODY + "\nKeep C.\n"


@dataclass
class _Page:
    memory: memory_engine.MemoryEngine
    bank: str
    before: RefreshSnapshot


@pytest.fixture
async def curated(
    bank_with_model: tuple[memory_engine.MemoryEngine, str, dict[str, Any]],
    request_context: RequestContext,
    monkeypatch: pytest.MonkeyPatch,
) -> _Page:
    memory, bank, mm = bank_with_model
    monkeypatch.setattr(memory_engine, "_CURATED_PREFERENCES", (bank, mm["id"]))
    before = await memory.update_mental_model(
        bank, mm["id"], content=_BODY, trigger={"mode": "full"}, request_context=request_context
    )
    assert before is not None
    _patch_reflect(monkeypatch, memory, text=_A, facts=_FACTS)
    return _Page(memory, bank, RefreshSnapshot.from_model(before))


@pytest.mark.parametrize("stored", [None, {"version": 1, "sections": []}])
def test_legacy_markdown_can_still_supply_the_baseline(stored: dict | None) -> None:
    assert memory_engine._compatible_preferences(
        _BODY, "query", _BODY, None, stored=stored, proposed=split_markdown(_BODY)
    )


async def test_invalid_structure_cannot_be_replaced_from_markdown(
    curated: _Page, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory, bank, before = curated.memory, curated.bank, curated.before
    stored = before.structured_content
    assert stored is not None
    stored["sections"][0].update(id="time", unknown=True)
    await memory.update_mental_model(bank, before.id, structured_content=stored, request_context=request_context)
    _patch_reflect(monkeypatch, memory, text=_BODY, facts=_FACTS)
    with pytest.raises(memory_engine.MentalModelRefreshError) as exc:
        await memory.refresh_mental_model(bank, before.id, request_context=request_context)
    assert exc.value.reason == "candidate_rejected"
    page = await memory.get_mental_model(bank, before.id, request_context=request_context)
    assert page is not None and page["structured_content"] == stored


def test_approval_does_not_cover_a_different_render() -> None:
    approval = MentalModelAppendApproval("query", _BODY, _APPEND)
    different = split_markdown(_BODY + "\nKeep D.\n")
    assert not memory_engine._compatible_preferences(_BODY, "query", _APPEND, approval, stored=None, proposed=different)


class _MutatingValidator(_CandidateValidator):
    async def validate_mental_model_candidate(self, ctx: MentalModelCandidateContext) -> ValidationResult:
        assert ctx.candidate_structured is not None
        assert render_document(ctx.candidate_structured) == _APPEND
        ctx.candidate_structured.sections[0].blocks[-1].text = "Keep D."
        return await super().validate_mental_model_candidate(ctx)


async def test_reviewer_cannot_edit_the_approved_append(
    curated: _Page, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory, bank, before = curated.memory, curated.bank, curated.before
    approval = MentalModelAppendApproval(before.source_query, _BODY, _APPEND)
    validator = _MutatingValidator([ValidationResult(allowed=True, append_approval=approval)])
    monkeypatch.setattr(memory, "_operation_validator", validator)
    _patch_reflect(monkeypatch, memory, text=_APPEND, facts=_FACTS)
    await memory.refresh_mental_model(bank, before.id, request_context=request_context)
    page = await memory.get_mental_model(bank, before.id, request_context=request_context)
    assert page is not None and page["content"] == _APPEND
    assert page["structured_content"] == split_markdown(_APPEND).model_dump()


@pytest.mark.parametrize("case", [(_A, "rejected"), (_APPEND, "approval"), (_BODY, "")])
async def test_preview_does_not_request_publication_review(
    curated: _Page, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch, case: tuple[str, str]
) -> None:
    memory, bank, before = curated.memory, curated.bank, curated.before
    validator = _CandidateValidator([ValidationResult.accept()])
    monkeypatch.setattr(memory, "_operation_validator", validator)
    candidate, warning = case
    _patch_reflect(monkeypatch, memory, text=candidate, facts=_FACTS)
    preview = await memory.dry_run_refresh_mental_model(bank, before.id, request_context=request_context)
    assert preview is not None and preview.would_persist == (candidate == _BODY)
    assert preview.preview_content == preview.current_content == _BODY
    assert warning in " ".join(preview.warnings)
    assert not preview.diff
    assert validator.seen == []


def _cancel_at_refusal(monkeypatch: pytest.MonkeyPatch, memory: memory_engine.MemoryEngine, rollback: bool) -> None:
    decode = memory._row_to_mental_model
    pool_type = type(memory._require_backend().get_pool())
    release = pool_type.release
    refusing = False

    def observe_returning(row: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal refusing
        model = decode(row, **kwargs)
        if (model.get("reflect_response") or {}).get("refresh_skipped") == "candidate_rejected":
            if rollback:
                raise asyncio.CancelledError
            refusing = True
        return model

    async def cancel_on_release(pool: Any, conn: Any, **kwargs: Any) -> None:
        await release(pool, conn, **kwargs)
        if refusing:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            await asyncio.sleep(0)

    monkeypatch.setattr(memory, "_row_to_mental_model", observe_returning)
    monkeypatch.setattr(pool_type, "release", cancel_on_release)


@pytest.mark.parametrize("phase", ["commit", "rollback", "edit"])
async def test_timeout_uses_only_the_committed_refusal(
    curated: _Page, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    memory, bank, before = curated.memory, curated.bank, curated.before
    model = before.id
    task = {"type": "refresh_mental_model", "bank_id": bank, "mental_model_id": model}
    history = await memory.get_mental_model_history(bank, model, request_context=request_context)
    with monkeypatch.context() as patch:
        _cancel_at_refusal(patch, memory, phase == "rollback")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(memory._handle_refresh_mental_model(task))

    committed = await memory.get_mental_model(bank, model, request_context=request_context)
    assert committed is not None
    assert (committed["reflect_response"] == before.reflect_response) == (phase == "rollback")
    if phase == "edit":
        await memory.update_mental_model(bank, model, content=_APPEND, request_context=request_context)
        history = await memory.get_mental_model_history(bank, model, request_context=request_context)
    await memory.on_task_wall_timeout(task, None, "timeout", "refresh")
    page = await memory.get_mental_model(bank, model, request_context=request_context)
    records = await memory.get_mental_model_history(bank, model, request_context=request_context)
    assert page is not None and records is not None
    if phase == "edit":
        assert records == history
        assert page["last_refresh_failed_at"] is None
        assert page["content"] == _APPEND
    else:
        assert records[0].get("failure_reason") == "unexpected_error"
        assert page["last_refresh_failed_at"] is not None
