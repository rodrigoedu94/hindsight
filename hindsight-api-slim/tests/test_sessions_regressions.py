"""Functional regression tests for SessionService P2 fixes (LIN-665)."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, replace
from typing import Any

import httpx
import pytest

from hindsight_api import config as config_module
from hindsight_api.api import create_app
from hindsight_api.engine.response_models import LLMCallTrace, MemoryFact, ReflectResult, TokenUsage
from hindsight_api.engine.sessions.models import (
    MAX_EVENT_TEXT,
    ContentPart,
    SessionAppendRequest,
    SessionMessage,
    SessionOptions,
)
from hindsight_api.engine.sessions.saving import (
    BATCH_DOCUMENT_ID_PREFIX,
    batch_document_id,
)
from hindsight_api.engine.sessions.service import _events_of
from hindsight_api.extensions import OperationValidationError
from hindsight_api.worker.exceptions import DeferOperation
from tests.session_regression_helpers import (
    BankSessions,
    TurnSpec,
    assert_batch_docs_provenance,
    assert_batch_meta,
    assert_has_text,
    complete_stub_retain,
    install_crash_once_retain,
    install_retain_batch_spy,
    other_doc_id,
    set_env,
    temp_bank,
    unit_ids,
)

_ALICE_TEXT = "Alice owns the Orion satellite project in Berlin."
_BOB_TEXT = "Bob maintains billing software in Paris."


@dataclass(frozen=True)
class _CollisionCase:
    disable_before_first: bool = False
    disable_before_second: bool = False
    first_session: str = "s1"
    first_doc_opt: str | None = None
    second_session: str = "s1"
    second_doc_opt: str | None = None
    reuse_after_first: bool = False


_COLLISION_CASES: dict[str, _CollisionCase] = {
    "prefix": _CollisionCase(disable_before_second=True, first_session="s1:turns:1-1"),
    "long_and_copied": _CollisionCase(disable_before_first=True, first_doc_opt="a" * 512, second_session="s2"),
    "shared": _CollisionCase(disable_before_first=True, second_session="s2", second_doc_opt="session:s1"),
    "reuse": _CollisionCase(disable_before_first=True, reuse_after_first=True),
    "flag_toggle": _CollisionCase(disable_before_second=True),
}


async def _verify_retry_phase(
    env: BankSessions,
    calls: list[dict[str, Any]],
    executions: list[str],
    doc1_id: str,
) -> list[str]:
    plan = await env.save_plan("s-retry")
    assert plan is not None
    assert plan["to_seq"] == 2
    assert plan["operation_id"] == calls[0]["operation_id"]
    assert calls[0]["document_id"] == batch_document_id(plan["operation_id"])
    assert calls[0]["update_mode"] == "replace"
    docs_mid = await env.documents()
    assert len(docs_mid) == 1
    assert docs_mid[0]["id"] == doc1_id
    assert docs_mid[0]["original_text"] is None
    units_before = await env.units(doc1_id)
    assert units_before
    assert executions == [doc1_id]
    return unit_ids(units_before)


async def _verify_multibyte_third_session(
    env: BankSessions,
    preserved: dict[str, list[str]],
) -> None:
    multibyte_doc = "sess-" + ("é" * 250)
    await env.save_turn(TurnSpec("s3", "m-carol", "Carol designs telemetry antennas in Munich.", multibyte_doc))
    all_docs = await env.documents()
    assert len(all_docs) == 3
    doc3_id = other_doc_id(all_docs, set(preserved))
    carol_units = await env.units(doc3_id)
    assert_has_text(carol_units, "Carol")
    assert carol_units[0]["metadata"]["session_document_id"] == multibyte_doc
    await env.assert_units_preserved(preserved)


async def _verify_flag_toggle_reappend(
    env: BankSessions,
    doc2_id: str,
    bob_ids: list[str],
) -> None:
    await env.set_document_text(True)
    await env.save_turn(TurnSpec("s1", "m-carol", "Carol coordinates launch readiness in Madrid."))
    all_docs = await env.documents()
    assert {d["id"] for d in all_docs} == {"session:s1", doc2_id}
    main_doc = await env.memory.get_document("session:s1", env.bank_id, request_context=env.request_context)
    assert main_doc is not None
    assert main_doc["original_text"] is not None
    assert "Alice owns" in main_doc["original_text"]
    assert "Carol coordinates" in main_doc["original_text"]
    await env.assert_units_preserved({doc2_id: bob_ids})


@pytest.fixture
def store_document_text_disabled(memory: Any):
    """Disable store_document_text globally via ConfigResolver snapshot and env var."""
    resolver = memory._config_resolver
    original_env = os.environ.get("HINDSIGHT_API_STORE_DOCUMENT_TEXT")
    original_global = resolver._global_config
    os.environ["HINDSIGHT_API_STORE_DOCUMENT_TEXT"] = "false"
    config_module.clear_config_cache()
    resolver._global_config = replace(original_global, store_document_text=False)
    try:
        yield
    finally:
        resolver._global_config = original_global
        if original_env is None:
            os.environ.pop("HINDSIGHT_API_STORE_DOCUMENT_TEXT", None)
        else:
            os.environ["HINDSIGHT_API_STORE_DOCUMENT_TEXT"] = original_env
        config_module.clear_config_cache()


@pytest.mark.asyncio
async def test_long_messages_over_100k_are_preserved_in_turns_and_saved_document(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User, assistant, ContentPart, and tool messages >100k keep full text while watcher stays capped."""
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    submitted: list[dict[str, Any]] = []

    async def capture_retain(bank_id: str, contents: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        submitted.append({"bank_id": bank_id, "contents": contents, **kwargs})
        return await complete_stub_retain(memory, bank_id, contents, kwargs["operation_id"])

    monkeypatch.setattr(memory, "submit_async_retain", capture_retain)

    user_tail = "USER_TAIL_MARKER_PAST_100K"
    long_user = ("u" * (MAX_EVENT_TEXT + 500)) + user_tail
    long_assistant = ("a" * (MAX_EVENT_TEXT + 500)) + "ASSISTANT_TAIL_MARKER_PAST_100K"
    parts_tail = "PARTS_TAIL_MARKER_PAST_100K"
    long_parts = [
        ContentPart(type="text", text="p" * (MAX_EVENT_TEXT + 100)),
        ContentPart(type="text", text=parts_tail),
    ]
    joined_parts = f"{long_parts[0].text}\n{parts_tail}"
    long_tool = ("t" * (MAX_EVENT_TEXT + 500)) + "TOOL_TAIL_MARKER_PAST_100K"

    watcher_events = _events_of(SessionMessage(id="w1", role="user", content=long_user))
    assert len(watcher_events) == 1
    assert len(watcher_events[0].text) == MAX_EVENT_TEXT
    assert user_tail not in watcher_events[0].text

    async with temp_bank(memory, request_context, "long-msg") as env:
        messages = [
            SessionMessage(id="m1", role="user", content=long_user),
            SessionMessage(id="m2", role="assistant", content=long_assistant),
            SessionMessage(id="m3", role="user", content=long_parts),
            SessionMessage(id="m4", role="tool", tool_call_id="c1", content=long_tool),
        ]
        await env.append_turn("s-long", messages, SessionOptions(document=True, thoughts=False))
        turns = (await memory.sessions.read_turns(env.bank_id, "s-long", request_context=request_context)).items
        assert [t.content for t in turns] == [long_user, long_assistant, joined_parts, long_tool]
        assert len(submitted) == 1
        saved_lines = [json.loads(line) for line in submitted[0]["contents"][0]["content"].splitlines()]
        saved_by_role = [(line["role"], line["content"]) for line in saved_lines]
        assert ("user", long_user) in saved_by_role
        assert ("assistant", long_assistant) in saved_by_role
        assert ("user", joined_parts) in saved_by_role


@pytest.mark.asyncio
async def test_long_assistant_reply_records_thought_feedback_past_100k(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verdict line placed at the end of a >100k assistant reply is still recorded."""
    note_text = "Before you change units.py: K is 1024."

    async def fake_reflect(**_: Any) -> ReflectResult:
        return ReflectResult(
            text=note_text,
            abstained=False,
            based_on={"observation": [MemoryFact(id=str(uuid.uuid4()), text=note_text, fact_type="observation")]},
            usage=TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110),
            llm_trace=[LLMCallTrace(scope="final", duration_ms=1)],
        )

    monkeypatch.setattr(memory, "_reflect_decision_model", lambda: None)
    monkeypatch.setattr(memory, "reflect_async", fake_reflect)
    async with temp_bank(memory, request_context, "long-fb") as env:
        await memory.sessions.append(
            env.bank_id,
            "s-fb",
            SessionAppendRequest(
                messages=[SessionMessage(id="u1", role="user", content="Fix the unit sizes in units.py please")],
                session=SessionOptions(thoughts=True, document=False),
            ),
            request_context=request_context,
        )
        detail = await memory.sessions.get(env.bank_id, "s-fb", request_context=request_context)
        assert len(detail.thoughts) == 1
        thought_number = detail.thoughts[0].number
        long_reply = (
            "x" * (MAX_EVENT_TEXT + 500)
        ) + f"\n> **Thanks to Hindsight thought #{thought_number}**, kept K=1024."
        await memory.sessions.append(
            env.bank_id,
            "s-fb",
            SessionAppendRequest(messages=[SessionMessage(id="a1", role="assistant", content=long_reply)]),
            request_context=request_context,
        )
        after = await memory.sessions.get(env.bank_id, "s-fb", request_context=request_context)
        assert after.verdicts == {"used": 1}
        assert after.thoughts[0].feedback is not None
        assert after.thoughts[0].feedback.verdict == "used"


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_session_save_extracts_two_batches_with_per_bank_store_document_text_disabled(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-bank store_document_text=false extracts 2 batches with provenance and zero overwrite."""
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    batch1 = [
        SessionMessage(id="b1-u", role="user", content="Alice works on Orion satellite telemetry at Acme."),
        SessionMessage(id="b1-a", role="assistant", content="Noted that Alice leads Orion telemetry."),
    ]
    batch2 = [
        SessionMessage(id="b2-u", role="user", content="Bob manages Zephyr database migrations on Kubernetes."),
        SessionMessage(id="b2-a", role="assistant", content="Recorded that Bob manages Zephyr migrations."),
    ]
    opts = SessionOptions(document=True, thoughts=False, tags=["team:aero"], metadata={"harness": "hermes"})
    async with temp_bank(memory, request_context, "sdt-off") as env:
        await env.set_document_text(False)
        await env.append_turn("chat-1", batch1, opts)
        docs_after_b1 = await env.documents()
        assert len(docs_after_b1) == 1
        assert_batch_docs_provenance(docs_after_b1, "chat-1")
        doc1_id = docs_after_b1[0]["id"]
        batch1_units_before = await env.units(doc1_id)
        assert batch1_units_before
        for unit in batch1_units_before:
            assert_batch_meta(unit["metadata"], "chat-1", doc1_id)
            assert unit["metadata"]["harness"] == "hermes"

        await env.append_turn("chat-1", batch2)
        summary = await memory.sessions.get(env.bank_id, "chat-1", request_context=request_context)
        assert summary.document_id == "session:chat-1"
        assert (summary.saved_turn_count, summary.unsaved_turn_count) == (4, 0)
        assert await env.save_plan("chat-1") is None

        docs_after_b2 = await env.documents()
        assert len(docs_after_b2) == 2
        assert_batch_docs_provenance(docs_after_b2, "chat-1")
        doc2_id = other_doc_id(docs_after_b2, {doc1_id})
        await env.assert_no_raw_text(doc1_id)
        await env.assert_no_raw_text(doc2_id)
        await env.assert_units_preserved({doc1_id: unit_ids(batch1_units_before)})
        assert_has_text(await env.units(doc1_id), "Alice")
        assert_has_text(await env.units(doc2_id), "Bob")
        assert (await env.recall("Who works on Orion satellite telemetry?")).results
        assert (await env.recall("Who manages Zephyr database migrations?")).results


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_other_banks_preserve_append_mode_when_peer_bank_disables_document_text(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Banks with default store_document_text=true keep append mode on one session document."""
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    async with (
        temp_bank(memory, request_context, "sdt-peer-off") as off_env,
        temp_bank(memory, request_context, "sdt-peer-on") as on_env,
    ):
        await off_env.set_document_text(False)
        await memory.ensure_bank_profile(bank_id=on_env.bank_id, request_context=request_context)
        opts = SessionOptions(document=True, thoughts=False)
        await on_env.append_turn(
            "chat-1", [SessionMessage(id="on-1", role="user", content="Carol uses PostgreSQL in production.")], opts
        )
        await on_env.append_turn(
            "chat-1", [SessionMessage(id="on-2", role="user", content="Dave maintains the Redis cache cluster.")]
        )
        on_docs = await on_env.documents()
        assert [d["id"] for d in on_docs] == ["session:chat-1"]
        assert on_docs[0]["original_text"] is not None
        assert "Carol uses PostgreSQL" in on_docs[0]["original_text"]
        assert "Dave maintains the Redis" in on_docs[0]["original_text"]


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_session_save_retry_with_global_store_document_text_disabled_does_not_reprocess(
    memory: Any,
    request_context: Any,
    monkeypatch: pytest.MonkeyPatch,
    store_document_text_disabled: Any,
) -> None:
    """Crash after real submit_async_retain + retry replays without reprocessing, then saves batch 2."""
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    monkeypatch.setattr(memory._task_backend, "can_defer", True)
    calls = install_crash_once_retain(memory, monkeypatch)
    executions = install_retain_batch_spy(memory, monkeypatch)

    async def noop_queue(*_: Any, **__: Any) -> None:
        return None

    monkeypatch.setattr(memory.sessions, "_queue", noop_queue)
    batch1 = [
        SessionMessage(id="r1", role="user", content="Elena deployed the payment gateway to Frankfurt."),
        SessionMessage(id="r2", role="assistant", content="Confirmed Frankfurt payment gateway deployment."),
    ]
    batch2 = [
        SessionMessage(id="r3", role="user", content="Frank rotated the billing TLS certificates."),
        SessionMessage(id="r4", role="assistant", content="Billing TLS rotation is complete."),
    ]
    async with temp_bank(memory, request_context, "sdt-retry") as env:
        await env.append_turn("s-retry", batch1, SessionOptions(document=True, thoughts=False))
        with pytest.raises(RuntimeError, match="simulated worker crash"):
            await memory.sessions.run_sync({"bank_id": env.bank_id, "session_id": "s-retry"})

        doc1_id = calls[0]["document_id"]
        doc1_ids_before = await _verify_retry_phase(env, calls, executions, doc1_id)

        await env.append_turn("s-retry", batch1)
        await env.append_turn("s-retry", batch2)
        with pytest.raises(DeferOperation):
            await memory.sessions.run_sync({"bank_id": env.bank_id, "session_id": "s-retry"})
        assert len(calls) == 2
        assert calls[1] == calls[0]
        assert executions == [doc1_id]
        await env.assert_units_preserved({doc1_id: doc1_ids_before})

        set_env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "0")
        await memory.sessions.run_sync({"bank_id": env.bank_id, "session_id": "s-retry"})
        assert len(calls) == 3
        doc2_id = calls[2]["document_id"]
        assert doc2_id != doc1_id
        assert calls[2]["operation_id"] != calls[0]["operation_id"]
        assert calls[2]["update_mode"] == "replace"
        assert executions == [doc1_id, doc2_id]

        docs_final = await env.documents()
        assert len(docs_final) == 2
        assert all(d["original_text"] is None for d in docs_final)
        assert other_doc_id(docs_final, {doc1_id}) == doc2_id
        await env.assert_units_preserved({doc1_id: doc1_ids_before})
        assert_has_text(await env.units(doc2_id), "Frank")
        summary = await memory.sessions.get(env.bank_id, "s-retry", request_context=request_context)
        assert (summary.message_count, summary.saved_turn_count, summary.unsaved_turn_count) == (4, 4, 0)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
@pytest.mark.parametrize("case", list(_COLLISION_CASES))
async def test_session_save_prevents_collisions_across_modes_ids_and_lifecycle(
    memory: Any,
    request_context: Any,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Opaque per-plan IDs prevent overwrites across prefix, long/copied IDs, shared IDs, reuse, and flag toggles."""
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    cfg = _COLLISION_CASES[case]
    async with temp_bank(memory, request_context, f"col-{case[:8]}") as env:
        await memory.ensure_bank_profile(bank_id=env.bank_id, request_context=request_context)
        if cfg.disable_before_first:
            await env.set_document_text(False)

        await env.save_turn(TurnSpec(cfg.first_session, "m-alice", _ALICE_TEXT, cfg.first_doc_opt))
        docs_after_first = await env.documents()
        assert len(docs_after_first) == 1
        doc1_id = docs_after_first[0]["id"]
        alice_units = await env.units(doc1_id)
        assert_has_text(alice_units, "Alice")
        alice_ids = unit_ids(alice_units)
        if case == "long_and_copied":
            assert doc1_id.startswith(BATCH_DOCUMENT_ID_PREFIX)
            assert len(doc1_id.encode("utf-8")) < 512
            assert alice_units[0]["metadata"]["session_document_id"] == "a" * 512

        if cfg.reuse_after_first:
            await memory.sessions.delete(env.bank_id, cfg.first_session, request_context=request_context)
        if cfg.disable_before_second:
            await env.set_document_text(False)

        if case == "long_and_copied":
            with pytest.raises(OperationValidationError) as exc:
                await env.save_turn(TurnSpec(cfg.second_session, "m-copy", _BOB_TEXT, doc1_id))
            assert exc.value.status_code == 422
        await env.save_turn(TurnSpec(cfg.second_session, "m-bob", _BOB_TEXT, cfg.second_doc_opt))
        docs_after_second = await env.documents()
        assert len(docs_after_second) == 2
        doc2_id = other_doc_id(docs_after_second, {doc1_id})
        alice_units_after = await env.units(doc1_id)
        bob_units = await env.units(doc2_id)
        assert unit_ids(alice_units_after) == alice_ids
        assert_has_text(alice_units_after, "Alice")
        assert_has_text(bob_units, "Bob")

        if case == "long_and_copied":
            await _verify_multibyte_third_session(env, {doc1_id: alice_ids, doc2_id: unit_ids(bob_units)})
        elif case == "flag_toggle":
            await _verify_flag_toggle_reappend(env, doc2_id, unit_ids(bob_units))


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_from_this_session_verifies_real_provenance_and_rejects_lookalike_externals(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Watcher own-session check verifies stored provenance against Postgres without false exclusions."""
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    async with temp_bank(memory, request_context, "own-real") as env:
        await memory.ensure_bank_profile(bank_id=env.bank_id, request_context=request_context)
        await env.save_turn(TurnSpec("s1:turns:1-1", "a", _ALICE_TEXT))
        await env.save_turn(TurnSpec("s1", "b", _BOB_TEXT))
        alice_units = await env.units("session:s1:turns:1-1")
        bob_units = await env.units("session:s1")
        assert alice_units and bob_units
        assert await env.from_this_session("s1", [alice_units[0]["id"]]) is False
        assert await env.from_this_session("s1", [bob_units[0]["id"]]) is True

        lookalike_doc_id = batch_document_id(str(uuid.uuid4()))
        await memory.retain_batch_async(
            bank_id=env.bank_id,
            contents=[
                {
                    "content": "External architecture rule: always use UTC timestamps.",
                    "document_id": lookalike_doc_id,
                    "metadata": {"session_id": "s1"},
                }
            ],
            request_context=request_context,
        )
        ext_units = await env.units(lookalike_doc_id)
        assert ext_units
        assert await env.from_this_session("s1", [ext_units[0]["id"]]) is False

        await env.set_document_text(False)
        await env.save_turn(TurnSpec("s1", "c", "Carol reviews launch telemetry for Orion."))
        await env.save_turn(TurnSpec("s2", "d", "Dave audits payroll invoices in Lyon.", "session:s1"))
        all_units = await env.units()
        s1_batch_unit = next(u for u in all_units if "Carol" in u["text"])
        s2_shared_unit = next(u for u in all_units if "Dave" in u["text"])
        assert await env.from_this_session("s1", [s1_batch_unit["id"]]) is True
        assert await env.from_this_session("s1", [s2_shared_unit["id"]]) is False
        assert await env.from_this_session("s2", [s2_shared_unit["id"]]) is True


@pytest.mark.asyncio
async def test_from_this_session_handles_observations_spanning_batches_and_external_sources(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observations built solely from this session's main+batch facts match; mixed or unknown sources do not."""
    async with temp_bank(memory, request_context, "own-obs") as env:
        await memory.sessions.append(
            env.bank_id,
            "s1",
            SessionAppendRequest(
                messages=[SessionMessage(id="m1", role="user", content="Start work on billing")],
                session=SessionOptions(document=False, thoughts=False),
            ),
            request_context=request_context,
        )
        op1, op2 = str(uuid.uuid4()), str(uuid.uuid4())
        units = {
            "s-main": {"document_id": "session:s1", "metadata": {"session_id": "s1"}},
            "s-batch1": {
                "document_id": batch_document_id(op1),
                "metadata": {
                    "session_id": "s1",
                    "session_document_id": "session:s1",
                    "session_batch_operation_id": op1,
                },
            },
            "s-batch2": {
                "document_id": batch_document_id(op2),
                "metadata": {
                    "session_id": "s1",
                    "session_document_id": "session:s1",
                    "session_batch_operation_id": op2,
                },
            },
            "s-lookalike": {"document_id": batch_document_id(str(uuid.uuid4())), "metadata": {"session_id": "s1"}},
            "u-obs-own": {"document_id": None, "source_memory_ids": ["s-main", "s-batch1", "s-batch2"]},
            "u-obs-mixed": {"document_id": None, "source_memory_ids": ["s-batch1", "s-lookalike"]},
            "u-obs-missing": {"document_id": None, "source_memory_ids": ["s-batch1", "does-not-exist"]},
        }

        async def get_unit(_bank: str, mid: str, request_context: Any) -> dict[str, Any] | None:
            return units.get(mid)

        monkeypatch.setattr(memory, "get_memory_unit", get_unit)
        assert await env.from_this_session("s1", ["u-obs-own"]) is True
        assert await env.from_this_session("s1", ["u-obs-mixed"]) is False
        assert await env.from_this_session("s1", ["u-obs-missing"]) is False


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_http_client_compatibility_with_store_document_text_disabled_and_long_turn(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP sessions API stays compatible for clients with store_document_text=false and >100k text."""
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    app = create_app(memory, initialize_memory=False)
    transport = httpx.ASGITransport(app=app)
    long_text = ("h" * (MAX_EVENT_TEXT + 250)) + "HTTP_LONG_SUFFIX_PAST_100K"
    async with temp_bank(memory, request_context, "http-compat") as env:
        await env.set_document_text(False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.post(
                f"/v1/default/banks/{env.bank_id}/sessions/hermes-1",
                json={
                    "messages": [{"id": "t1:0", "role": "user", "content": long_text}],
                    "turn_end": True,
                    "session": {"document_id": "hermes-1", "document": True, "thoughts": False},
                },
            )
            assert r1.status_code == 200
            assert r1.json() == {"thoughts": [], "checking": False}
            turns_resp = await client.get(f"/v1/default/banks/{env.bank_id}/sessions/hermes-1/turns")
            assert turns_resp.status_code == 200
            assert turns_resp.json()["items"][0]["content"] == long_text
            detail_resp = await client.get(f"/v1/default/banks/{env.bank_id}/sessions/hermes-1")
            detail = detail_resp.json()
            assert detail_resp.status_code == 200
            assert detail["document_id"] == "hermes-1"
            assert (detail["saved_turn_count"], detail["unsaved_turn_count"]) == (1, 0)

        docs = await env.documents()
        assert len(docs) == 1
        assert docs[0]["original_text"] is None
        assert docs[0]["id"].startswith(BATCH_DOCUMENT_ID_PREFIX)
        assert (docs[0].get("document_metadata") or {}).get("session_document_id") == "hermes-1"


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_copied_batch_id_cannot_overwrite_another_session_after_enabling_document_text(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    async with temp_bank(memory, request_context, "copied-batch") as bank:
        await bank.set_document_text(False)
        await bank.save_turn(TurnSpec("s1", "alice", _ALICE_TEXT))
        [first] = await bank.documents()
        batch_id = first["id"]
        alice_ids = unit_ids(await bank.units(batch_id))
        assert alice_ids
        await bank.set_document_text(True)
        for alias in (batch_id, batch_id + "\x01", batch_id.replace(":", ":\x7f")):
            with pytest.raises(OperationValidationError) as exc:
                await bank.save_turn(TurnSpec("s2", "bob", _BOB_TEXT, alias))
            assert exc.value.status_code == 422
        await bank.assert_units_preserved({batch_id: alice_ids})
        await bank.assert_no_raw_text(batch_id)
        custom = f"{BATCH_DOCUMENT_ID_PREFIX}my-notes"
        await bank.save_turn(TurnSpec("s2", "carol", "Carol runs the Orion project.", custom))
        [other] = [doc for doc in await bank.documents() if doc["id"] != batch_id]
        assert other["id"] == custom
        assert "Carol" in other["original_text"]
        await bank.assert_units_preserved({batch_id: alice_ids})


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
@pytest.mark.parametrize(
    "policy",
    [
        (False, None, "alternate"),
        (False, "alternate", None),
        (True, None, "alternate"),
        (True, "alternate", None),
        pytest.param((True, None, "alternate\x01"), id="sanitized-name"),
        pytest.param((True, "alternate", "\x01"), id="sanitized-default"),
    ],
)
async def test_session_saves_respect_the_stricter_text_policy(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch, policy: tuple[bool, str | None, str | None]
) -> None:
    bank_stores, default_name, selected_name = policy
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    async with temp_bank(memory, request_context, "sdt-strategy") as env:
        await env.set_document_text(bank_stores)
        await memory._config_resolver.update_bank_config(
            env.bank_id,
            {
                "retain_strategies": {"alternate": {"store_document_text": not bank_stores}},
                "retain_default_strategy": default_name,
            },
        )
        opts = SessionOptions(document=True, thoughts=False, strategy=selected_name)
        for index, text in enumerate((_ALICE_TEXT, _BOB_TEXT)):
            message = SessionMessage(id=f"m{index}", role="user", content=text)
            await env.append_turn("client", [message], None if index else opts)
        docs = await env.documents()
        assert len(docs) == 2
        assert_batch_docs_provenance(docs, "client")
        for doc in docs:
            assert await env.units(doc["id"])


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
@pytest.mark.parametrize("submit", ["submit_async_retain", "retain_batch_async"])
async def test_append_rejects_a_strategy_that_disables_text(memory: Any, request_context: Any, submit: str) -> None:
    from hindsight_api.engine.memory_engine import InvalidRetainRequestError

    async with temp_bank(memory, request_context, "sdt-append") as env:
        await env.set_document_text(True)
        await memory._config_resolver.update_bank_config(
            env.bank_id, {"retain_strategies": {"private": {"store_document_text": False}}}
        )
        item = {"document_id": "journal", "content": _ALICE_TEXT, "update_mode": "append"}
        with pytest.raises(InvalidRetainRequestError, match="store_document_text"):
            await getattr(memory, submit)(env.bank_id, [item], request_context=request_context, strategy="private")
        assert await env.documents() == []


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_session_identity_cannot_alias_another_after_retain_sanitization(
    memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    async with temp_bank(memory, request_context, "sdt-identity") as env:
        await env.set_document_text(False)
        opts = SessionOptions(document=True, thoughts=False, metadata={"session_id\x01": "other"})
        message = SessionMessage(id="m", role="user", content=_ALICE_TEXT)
        await env.append_turn("client", [message], opts)
        with pytest.raises(OperationValidationError, match="session_id") as exc:
            await env.append_turn("client\x01", [message], opts)
        assert exc.value.status_code == 422
        docs = await env.documents()
        assert len(docs) == 1
        assert_batch_docs_provenance(docs, "client")
