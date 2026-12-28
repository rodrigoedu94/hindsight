"""A refresh in flight must not undo a clear or an edit made while it ran (#7454).

The refresh reads the page, spends its LLM call on that copy, then writes. A page
cleared (or edited) during the LLM call used to get the old text back. The write is
now a compare-and-set on the content the refresh started from: on a mismatch it
writes nothing and defers, so the worker reruns it on the page as it is now.

The fake ``reflect_async`` is the LLM call: it changes the page before answering,
so the ordering is fixed, with no sleeps.
"""

import uuid
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine import memory_engine
from hindsight_api.engine.memory_engine import MemoryEngine, MentalModelRefreshError
from hindsight_api.engine.reflect.structured_doc import split_markdown
from hindsight_api.engine.response_models import ReflectResult
from hindsight_api.models import RequestContext
from hindsight_api.worker.exceptions import DeferOperation
from tests.conftest import stub_refresh_has_sources
from tests.snapshots import RefreshSnapshot
from tests.test_refresh_outcome_metadata import bank_with_model as bank_with_model

ORIGINAL = "# Team\n\nAlice leads platform.\n"
EDITED = "# Team\n\nWritten by hand.\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["clear", "edit"])
# A real answer takes the content write; an empty one takes the failure path,
# which must not stamp its failure on the newer page either.
@pytest.mark.parametrize("answer", ["# Team\n\nAlice leads platform. Bob joined.", ""])
async def test_change_during_refresh_survives(memory: MemoryEngine, request_context, monkeypatch, change, answer):
    bank_id = f"test-mm-7454-{uuid.uuid4().hex[:8]}"
    try:
        await memory.ensure_bank_profile(bank_id, request_context=request_context)
        mm = await memory.create_mental_model(
            bank_id=bank_id,
            name="Team",
            source_query="team?",
            content=ORIGINAL,
            trigger={"mode": "full"},
            request_context=request_context,
        )

        async def reflect_while_page_changes(**kwargs):
            if change == "clear":
                await memory.clear_mental_model(bank_id, mm["id"], request_context=request_context)
            else:
                await memory.update_mental_model(bank_id, mm["id"], content=EDITED, request_context=request_context)
            return ReflectResult.model_validate({"text": answer, "based_on": {}})

        monkeypatch.setattr(memory, "reflect_async", reflect_while_page_changes)
        stub_refresh_has_sources(monkeypatch, memory)

        before = await memory.get_mental_model(bank_id, mm["id"], request_context=request_context)
        with pytest.raises(DeferOperation):
            await memory.refresh_mental_model(
                bank_id=bank_id, mental_model_id=mm["id"], request_context=request_context
            )

        after = await memory.get_mental_model(bank_id, mm["id"], request_context=request_context)
        assert after is not None and before is not None
        if change == "clear":
            assert after["content"] == ""
            assert after["structured_content"] is None
        else:
            assert after["content"] == EDITED
        # The stale run wrote nothing at all: no watermark, no failure stamp.
        assert after["last_memory_seen_at"] == before["last_memory_seen_at"]
        assert after["last_refresh_failed_at"] is None
        assert "refresh_skipped" not in (after["reflect_response"] or {})
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
async def test_unchanged_page_still_refreshes(memory: MemoryEngine, request_context, monkeypatch):
    """The guard only fires on a real change: an untouched page takes the new text."""
    bank_id = f"test-mm-7454-ok-{uuid.uuid4().hex[:8]}"
    try:
        await memory.ensure_bank_profile(bank_id, request_context=request_context)
        mm = await memory.create_mental_model(
            bank_id=bank_id,
            name="Team",
            source_query="team?",
            content=ORIGINAL,
            trigger={"mode": "full"},
            request_context=request_context,
        )

        async def reflect(**kwargs):
            return ReflectResult.model_validate({"text": "# Team\n\nBob joined.", "based_on": {}})

        monkeypatch.setattr(memory, "reflect_async", reflect)
        stub_refresh_has_sources(monkeypatch, memory)

        refreshed = await memory.refresh_mental_model(
            bank_id=bank_id, mental_model_id=mm["id"], request_context=request_context
        )
        assert refreshed is not None
        assert "Bob joined." in refreshed["content"]
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


@dataclass
class _Page:
    memory: MemoryEngine
    bank: str
    model: str
    context: RequestContext
    curated: bool


@pytest.fixture(params=[False, True], ids=["ordinary", "curated"])
async def page(
    request: pytest.FixtureRequest,
    bank_with_model: tuple[MemoryEngine, str, dict[str, Any]],
    request_context: RequestContext,
    monkeypatch: pytest.MonkeyPatch,
) -> _Page:
    memory, bank, mm = bank_with_model
    if request.param:
        monkeypatch.setattr(memory_engine, "_CURATED_PREFERENCES", (bank, mm["id"]))
    await memory.update_mental_model(bank, mm["id"], content=ORIGINAL, request_context=request_context)
    return _Page(memory, bank, mm["id"], request_context, request.param)


@pytest.mark.parametrize("edit", ["query", "structure", "outer_space", "content"])
@pytest.mark.parametrize("answer", ["New draft.", ORIGINAL, "", None], ids=["write", "same", "failure", "no_sources"])
async def test_refresh_compare_and_set_scope(
    page: _Page, monkeypatch: pytest.MonkeyPatch, edit: str, answer: str | None
) -> None:
    """Only curated preferences defer for changes beyond the stripped body."""
    memory, bank, model, context = page.memory, page.bank, page.model, page.context
    structure = split_markdown(ORIGINAL)
    changed = structure.model_copy(deep=True)
    changed.sections[0].id = "manual"
    edits: dict[str, dict[str, Any]] = {
        "query": {"source_query": "New query?"},
        "structure": {"structured_content": changed.model_dump()},
        "outer_space": {"content": " " + ORIGINAL + "\n", "structured_content": structure.model_dump()},
        "content": {"content": EDITED},
    }
    edited: RefreshSnapshot | None = None
    history_at_edit: list[dict[str, Any]] = []

    async def edit_during_refresh(*args: Any, **kwargs: Any) -> bool:
        nonlocal edited
        row = await memory.update_mental_model(bank, model, **edits[edit], request_context=context)
        assert row is not None
        edited = RefreshSnapshot.from_model(row)
        history_at_edit.extend(await memory.get_mental_model_history(bank, model, request_context=context) or [])
        return answer is not None

    monkeypatch.setattr(memory, "_siblings_are_a_source", edit_during_refresh)
    monkeypatch.setattr(memory, "reflect_async", AsyncMock(return_value=ReflectResult(text=answer or "", based_on={})))
    refresh = memory.refresh_mental_model(bank, model, request_context=context, mode="full")
    if page.curated or edit == "content":
        with pytest.raises(DeferOperation):
            await refresh
        after = await memory.get_mental_model(bank, model, request_context=context)
        assert after is not None
        assert edited is not None
        assert after["content"] == edited.content
        assert after["structured_content"] == edited.structured_content
        assert after["source_query"] == edited.source_query
        assert after["reflect_response"] == edited.reflect_response
        assert after["last_refreshed_at"] == edited.last_refreshed_at
        assert after["last_memory_seen_at"] == edited.last_memory_seen_at
        assert after["last_refresh_failed_at"] == edited.last_refresh_failed_at
        assert await memory.get_mental_model_history(bank, model, request_context=context) == history_at_edit
    elif answer == "":
        with pytest.raises(MentalModelRefreshError) as error:
            await refresh
        assert error.value.reason == "empty_candidate"
        after = await memory.get_mental_model(bank, model, request_context=context)
        assert after is not None
        assert edited is not None
        assert after["content"] == edited.content
        assert after["reflect_response"]["refresh_skipped"] == "empty_candidate"
    else:
        after = await refresh
        assert after is not None
        assert edited is not None
        assert after["content"] == (edited.content if answer is None else answer.rstrip() + "\n")
        assert after["last_refreshed_at"] != edited.last_refreshed_at
    assert after["source_query"] == edited.source_query
