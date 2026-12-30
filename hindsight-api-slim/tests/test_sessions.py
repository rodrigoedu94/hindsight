"""Sessions: core scenarios mirrored by test_oracle_sessions.py.

The task backend is synchronous here, so a check or save an append queues runs before the append
returns. Reflect, retain and the decision model are stubbed: what they do with a moment is tested
elsewhere; this is about what the session does around them.
"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from hindsight_api.engine.sessions.models import MAX_MESSAGES_PER_APPEND
from hindsight_api.engine.sessions.turns import TurnSearch
from hindsight_api.engine.sessions.watch import QUESTION
from tests.session_regression_helpers import complete_stub_retain, use_queue
from tests.session_test_helpers import (
    _bank,
    _column,
    _edit,
    _env,
    _lines,
    _record_retains,
    _reflect_stub,
    _req,
    _turns,
    disable_decision_model,
    pin_sessions_enabled,
)


@pytest.fixture(autouse=True)
def _no_decision_model(request, monkeypatch):
    """No decision model unless a test sets one: a written note then goes out, whatever the env says."""
    disable_decision_model(request, monkeypatch)


@pytest.fixture(autouse=True)
def _fresh_config(monkeypatch):
    """Sessions on (the default, pinned against a developer .env), and a fresh config after each test."""
    yield from pin_sessions_enabled(monkeypatch)


async def test_append_takes_each_message_once_and_a_retry_stores_nothing_twice(memory, request_context, monkeypatch):
    use_queue(memory, monkeypatch)
    bank = _bank()
    s = memory.sessions
    r = await s.append(
        bank,
        "s1",
        _req({"id": "a", "role": "user", "text": "hi"}, {"id": "b", "role": "assistant", "text": "hello"}),
        request_context=request_context,
    )
    assert r.thoughts == [] and not r.checking
    # The response was lost: the client sends the same messages again, plus a new one (twice).
    await s.append(
        bank,
        "s1",
        _req(
            {"id": "a", "role": "user", "text": "hi"},
            {"id": "b", "role": "assistant", "text": "hello"},
            {"id": "c", "role": "user", "text": "next"},
            {"id": "c", "role": "user", "text": "next"},
        ),
        request_context=request_context,
    )
    assert await _turns(memory, bank, "s1", request_context) == [
        ("user", "hi"),
        ("assistant", "hello"),
        ("user", "next"),
    ]
    summary = await s.get(bank, "s1", request_context=request_context)
    assert summary.message_count == 3 and summary.unsaved_turn_count == 3 and summary.saved_turn_count == 0
    assert summary.turn_count == 3
    assert summary.document_id == "session:s1" and not summary.settings.thoughts and summary.settings.document


def _assert_initial_check_call(calls: list[dict]) -> None:
    assert calls
    assert calls[0]["abstain"] is True
    assert calls[0]["query"] == QUESTION
    # A check reads every memory type (no filter), as text and dates, and no mental models.
    assert "fact_types" not in calls[0]
    assert calls[0]["exclude_mental_models"] is True
    assert calls[0]["evidence_text_only"] is True


async def _assert_first_delivery(s, bank, request_context, m1: str) -> None:
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.outcomes == {"thought": 1}
    assert [(n.seq, n.trigger) for n in detail.thoughts] == [(1, "request")]
    assert detail.thoughts[0].memory_ids == [m1]
    assert detail.thoughts[0].delivered_at is None

    r = await s.append(bank, "s1", _req(), request_context=request_context)
    assert [n.seq for n in r.thoughts] == [1]
    assert r.thoughts[0].text.startswith("Before you change")
    handed = (await s.get(bank, "s1", request_context=request_context)).thoughts[0].delivered_at
    assert handed is not None
    # Not acked yet: it comes back, as a lost response needs, and keeps its first hand-off time.
    resent = await s.append(bank, "s1", _req(), request_context=request_context)
    assert [n.seq for n in resent.thoughts] == [1]
    assert (await s.get(bank, "s1", request_context=request_context)).thoughts[0].delivered_at == handed
    assert (await s.append(bank, "s1", _req(ack=1), request_context=request_context)).thoughts == []


async def _assert_edit_and_repeat(s, bank, request_context, calls: list[dict]) -> None:
    await s.append(bank, "s1", _req(*_edit("1", "HALF_UP"), ack=1), request_context=request_context)
    r = await s.append(bank, "s1", _req(ack=1), request_context=request_context)
    assert [n.text for n in r.thoughts] == ["You used HALF_UP; the rule is HALF_DOWN."]
    assert "ALREADY TOLD ME:\nBefore you change pay/rounding.py" in calls[1]["context"]
    assert '"new_string": "HALF_UP"' in calls[1]["context"]

    await s.append(bank, "s1", _req(*_edit("2", "HALF_UP  # still")), request_context=request_context)
    # Reflect is told both, and a reworded note on the same memories is held back anyway.
    assert "ALREADY TOLD ME:\nBefore you change pay/rounding.py" in calls[2]["context"]
    assert "You used HALF_UP; the rule is HALF_DOWN." in calls[2]["context"]
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.outcomes == {"thought": 2, "repeat": 1}
    assert (detail.checked_count, detail.thought_count) == (3, 2)
    assert not detail.checking
    # The repeat says why and which thought it repeated; a batch of work names its first turn.
    repeat = detail.recent_moments[-1]
    assert (repeat.repeat_reason, repeat.repeat_of) == ("same_memories", detail.thoughts[1].number)
    assert repeat.from_seq is not None
    assert repeat.from_seq <= repeat.turn_seq
    assert repeat.thought == "HALF_UP again: half cents round down here."
    assert repeat.steps
    assert detail.acked_thought == 1  # the client acknowledged the heads-up only


async def test_a_note_is_delivered_until_acked_and_never_repeated(memory, request_context, monkeypatch):
    calls: list[dict] = []
    m1, m2 = str(uuid.uuid4()), str(uuid.uuid4())
    answers = [
        ("Before you change pay/rounding.py: half cents round down.", [m1]),  # the heads-up
        ("You used HALF_UP; the rule is HALF_DOWN.", [m1, m2]),  # an edit against it, a new memory: said
        ("HALF_UP again: half cents round down here.", [m2]),  # reworded, on memories already used: a repeat
    ]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, calls))
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}, thoughts=True, document=False),
        request_context=request_context,
    )
    # The check ran during the append (synchronous backend); the note comes back on the next append.
    _assert_initial_check_call(calls)
    await _assert_first_delivery(s, bank, request_context, m1)
    await _assert_edit_and_repeat(s, bank, request_context, calls)


async def test_a_turn_end_saves_the_unsaved_turns_into_the_document(memory, request_context, monkeypatch):
    use_queue(memory, monkeypatch)
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    turn = (
        {"id": "1", "role": "user", "text": "Keep the retries at 7 please"},
        {
            "id": "2",
            "role": "assistant",
            "kind": "tool_call",
            "tool": "Edit",
            "call_id": "e",
            "input": {"file_path": "a.py"},
        },
        {"id": "3", "role": "tool", "kind": "tool_result", "call_id": "e", "text": "done"},
        {"id": "4", "role": "assistant", "text": "Set to 7."},
    )
    await s.append(bank, "s1", _req(*turn, tags=["team:a"], metadata={"repo": "x"}), request_context=request_context)
    assert submitted == []  # no turn end yet: nothing is saved
    await s.append(bank, "s1", _req({"kind": "turn_end"}), request_context=request_context)
    assert len(submitted) == 1
    item = submitted[0]["contents"][0]
    assert _lines(item) == [
        ("system", "REF-ID: session:s1"),
        ("user", "Keep the retries at 7 please"),
        ("action", "Edit a.py"),
        ("assistant", "Set to 7."),
    ]
    assert item["document_id"] == "session:s1" and item["update_mode"] == "append"
    assert item["tags"] == ["team:a"] and item["metadata"]["repo"] == "x" and item["metadata"]["session_id"] == "s1"
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.saved_turn_count, summary.unsaved_turn_count) == (4, 0)
    assert await _column(memory, bank, "s1", "save_plan") is None
    assert await _column(memory, bank, "s1", "turns_since_save") == 0

    # The next turn appends only what is new, without the header, under a new operation id.
    await s.append(
        bank,
        "s1",
        _req({"id": "6", "role": "user", "text": "And what about the request timeout?"}, {"kind": "turn_end"}),
        request_context=request_context,
    )
    assert len(submitted) == 2
    assert _lines(submitted[1]["contents"][0]) == [("user", "And what about the request timeout?")]
    assert submitted[1]["operation_id"] != submitted[0]["operation_id"]
    assert (await s.get(bank, "s1", request_context=request_context)).saved_turn_count == 5


async def test_a_save_that_died_after_submitting_resubmits_the_same_operation(memory, request_context, monkeypatch):
    use_queue(memory, monkeypatch)
    submitted: list[dict] = []
    fail = [True]

    async def submit_async_retain(bank_id, contents, **kwargs):
        submitted.append({"operation_id": kwargs.get("operation_id"), "lines": _lines(contents[0])})
        receipt = await complete_stub_retain(memory, bank_id, contents, kwargs["operation_id"])
        if fail:
            fail.pop()
            raise RuntimeError("worker died")
        return receipt

    monkeypatch.setattr(memory, "submit_async_retain", submit_async_retain)

    async def save() -> None:
        # Saved now, not at idle; only here: an append's own queued save (run at once on this test
        # backend) is not due and does nothing.
        _env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "0")
        try:
            await s.run_sync({"bank_id": bank, "session_id": "s1"})
        finally:
            _env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "600000")

    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "s1", _req({"id": "1", "role": "user", "text": "hello"}, document=True), request_context=request_context
    )
    with pytest.raises(RuntimeError):
        await save()
    plan = await _column(memory, bank, "s1", "save_plan")
    assert plan["to_seq"] == 1 and plan["operation_id"] == submitted[0]["operation_id"]
    # More arrived before the retry: the retried save still covers exactly the planned turns, then
    # queues a save of its own for the rest (it runs at once on this test backend).
    await s.append(bank, "s1", _req({"id": "2", "role": "user", "text": "later"}), request_context=request_context)
    await save()
    assert len(submitted) == 3 and submitted[0] == submitted[1]
    assert submitted[1]["lines"] == [("system", "REF-ID: session:s1"), ("user", "hello")]
    assert submitted[2]["operation_id"] != submitted[0]["operation_id"]
    assert submitted[2]["lines"] == [("user", "later")]
    assert (await s.get(bank, "s1", request_context=request_context)).unsaved_turn_count == 0
    # Nothing left: a save finds nothing to do.
    await save()
    assert len(submitted) == 3


async def test_an_idle_session_saves_what_is_unsaved_and_document_off_never_does(memory, request_context, monkeypatch):
    """There is no close: a session that went quiet (finished, or its client died mid-turn) is idle,
    and its turns not saved yet are saved then. With `document` off, never."""
    use_queue(memory, monkeypatch)
    from hindsight_api.worker.exceptions import DeferOperation

    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "a", _req({"id": "1", "role": "user", "text": "hello"}, document=True), request_context=request_context
    )
    await s.append(bank, "a", _req({"kind": "turn_end"}), request_context=request_context)
    assert submitted == []  # one turn end: under the server's every-10-turns save
    # On a real queue the save goes back for later: not due by turns, and the session only just moved.
    with pytest.raises(DeferOperation) as deferred:
        await s.run_sync({"bank_id": bank, "session_id": "a"})
    summary = await s.get(bank, "a", request_context=request_context)
    wait = (deferred.value.exec_date - summary.last_event_at).total_seconds()
    assert wait == 600 and submitted == []  # the default idle window, from the last message
    # Once idle, it saves.
    _env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "0")
    await s.run_sync({"bank_id": bank, "session_id": "a"})
    assert len(submitted) == 1 and "hello" in submitted[0]["contents"][0]["content"]
    # Saved: a later save finds nothing to do.
    await s.run_sync({"bank_id": bank, "session_id": "a"})
    assert len(submitted) == 1
    await s.append(
        bank, "b", _req({"id": "1", "role": "user", "text": "hello"}, document=False), request_context=request_context
    )
    await s.append(bank, "b", _req({"kind": "turn_end"}), request_context=request_context)
    assert len(submitted) == 1


async def test_sessions_are_bank_scoped_and_listed_newest_first(memory, request_context):
    a, b, s = _bank(), _bank(), memory.sessions
    await s.append(a, "same", _req({"id": "1", "role": "user", "text": "in a"}), request_context=request_context)
    await s.append(a, "other", _req({"id": "1", "role": "user", "text": "in a"}), request_context=request_context)
    await s.append(
        b,
        "same",
        _req({"id": "1", "role": "user", "text": "in b"}, {"id": "2", "role": "user", "text": "more"}),
        request_context=request_context,
    )
    listing = await s.list(a, request_context=request_context)
    assert listing.total == 2 and [x.session_id for x in listing.items] == ["other", "same"]
    assert [x.session_id for x in (await s.list(a, q="SAM", request_context=request_context)).items] == ["same"]
    assert (await s.get(a, "same", request_context=request_context)).message_count == 1
    assert (await s.get(b, "same", request_context=request_context)).message_count == 2


async def test_http_routes(api_client, memory, monkeypatch):
    use_queue(memory, monkeypatch)
    bank = _bank()
    r = await api_client.post(
        f"/v1/default/banks/{bank}/sessions/s1",
        json={"messages": [{"id": "1", "role": "user", "content": "hi"}], "session": {"metadata": {"harness": "cli"}}},
    )
    assert r.status_code == 200 and r.json() == {"thoughts": [], "checking": False}
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions")).json()["total"] == 1
    # Kept by when they were last active, like the documents list's window.
    sessions = f"/v1/default/banks/{bank}/sessions"
    assert (await api_client.get(sessions, params={"start_date": "2999-01-01T00:00:00Z"})).json()["total"] == 0
    assert (await api_client.get(sessions, params={"end_date": "2999-01-01T00:00:00Z"})).json()["total"] == 1
    assert (await api_client.get(sessions, params={"start_date": "not a date"})).status_code == 400
    detail = (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).json()
    assert detail["metadata"] == {"harness": "cli"} and detail["message_count"] == 1
    assert (detail["thoughts"], detail["outcomes"], detail["files"], detail["unsaved_turn_count"]) == ([], {}, [], 1)
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions/nope")).status_code == 404
    bad = await api_client.post(f"/v1/default/banks/{bank}/sessions/s1", json={"messages": [{"role": "user"}]})
    assert bad.status_code == 422


async def test_a_check_waits_for_the_session_to_settle_on_a_queue(memory, request_context, monkeypatch):
    from hindsight_api.engine.sessions.service import SYNC_TASK
    from hindsight_api.worker.exceptions import DeferOperation

    calls: list[dict] = []
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("", [])], calls))
    queued: list[str] = []

    async def queue(task, key, session, rc):
        queued.append(task)

    monkeypatch.setattr(memory.sessions, "_queue", queue)
    bank = _bank()
    await memory.sessions.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding bug in it"}, thoughts=True, document=False),
        request_context=request_context,
    )
    assert queued == [SYNC_TASK] and calls == []
    # On a real queue the check goes back for later: the session only just moved.
    monkeypatch.setattr(memory._task_backend, "can_defer", True)
    with pytest.raises(DeferOperation) as deferred:
        await memory.sessions.run_sync({"bank_id": bank, "session_id": "s1"})
    summary = await memory.sessions.get(bank, "s1", request_context=request_context)
    assert summary.checking  # a moment waits
    wait = (deferred.value.exec_date - summary.last_event_at).total_seconds()
    assert 0.5 < wait <= 1.0 and calls == []  # quiet window, by the database's clock
    # Once it has settled, it runs.
    _env(monkeypatch, "HINDSIGHT_API_SESSION_CHECK_QUIET_MS", "0")
    await memory.sessions.run_sync({"bank_id": bank, "session_id": "s1"})
    assert len(calls) == 1
    assert not (await memory.sessions.get(bank, "s1", request_context=request_context)).checking


async def test_notes_are_numbered_across_the_bank_and_found_by_number(memory, request_context, monkeypatch):
    """A note's number names one note in the bank, and "#N" finds the session that got it."""
    bank = _bank()
    s = memory.sessions
    monkeypatch.setattr(
        memory,
        "reflect_async",
        _reflect_stub([("Before you change units.py: K is 1024.", [str(uuid.uuid4())])] * 2, []),
    )
    for sid in ("s1", "s2"):
        await s.append(
            bank,
            sid,
            _req({"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}, thoughts=True, document=False),
            request_context=request_context,
        )
    numbers = {
        sid: [n.number for n in (await s.get(bank, sid, request_context=request_context)).thoughts]
        for sid in ("s1", "s2")
    }
    # Each session's notes count from seq 1; the numbers are unique in the bank.
    first, second = sorted(numbers["s1"] + numbers["s2"])
    assert second == first + 1
    newest = "s1" if numbers["s1"] == [second] else "s2"
    for q in (f"#{second}", str(second), f"  #٠٠{second}  ", "0" * 4301 + str(second)):
        found = await s.list(bank, q=q, request_context=request_context)
        assert [x.session_id for x in found.items] == [newest], q
    assert (await s.list(bank, q="#999999", request_context=request_context)).items == []


async def _assert_session_number_search(memory, bank: str, request_context) -> None:
    """Exercise the real text and numeric filters with stable ordering in both dialects."""
    backend = await memory._get_backend()
    sessions = [
        ("small-note", 42),
        ("last-note", 2_147_483_647),
        ("older-#10000000000", None),
        ("newer-#10000000000", None),
        ("unrelated-10000000000", None),
    ]
    async with backend.acquire() as conn, conn.transaction():
        for minute, (sid, number) in enumerate(sessions):
            await conn.execute(
                "INSERT INTO sessions (bank_id, session_id, document_id, settings, updated_at, thought_count) "
                "VALUES ($1, $2, $3, '{}', $4, $5)",
                bank,
                sid,
                f"doc-{sid}",
                datetime(2026, 1, 1, 12, minute, tzinfo=timezone.utc),
                int(number is not None),
            )
            if number is not None:
                await conn.execute(
                    "INSERT INTO session_moments (bank_id, session_id, seq, record, thought_number) "
                    "VALUES ($1, $2, 1, '{}', $3)",
                    bank,
                    sid,
                    number,
                )

    async def check_page(query: str, offset: int, expected: list[str], total: int, thoughts: int) -> None:
        page = await memory.sessions.list(bank, q=query, limit=1, offset=offset, request_context=request_context)
        assert (page.total, page.totals.thought_count) == (total, thoughts)
        assert [item.session_id for item in page.items] == expected

    await check_page("#2147483647", 0, ["last-note"], 1, 1)
    await check_page("#9999999999", 0, [], 0, 0)
    for query in ("42", "0" * 4301 + "42", "0" * 32_767 + "42"):
        await check_page(query, 0, ["small-note"], 1, 1)
    # Both LIKE wildcards count toward Oracle's 4,000-byte bind limit.
    for suffix in ("", "x"):
        await check_page("é" * 1_999 + suffix, 0, [], 0, 0)
    await check_page("x" * 32_768, 0, [], 0, 0)
    # Above both numeric ranges, the leading # stays part of the text search.
    await check_page("#10000000000", 0, ["newer-#10000000000"], 2, 0)
    await check_page("#10000000000", 1, ["older-#10000000000"], 2, 0)
    await check_page("#10000000000", 2, [], 2, 0)


async def test_session_search_number_boundaries(memory, request_context) -> None:
    bank = _bank()
    await memory._ensure_bank_exists(bank, request_context)
    await _assert_session_number_search(memory, bank, request_context)


def _page_turn(i: int) -> dict:
    role = "user" if i % 2 else "assistant"
    return {"id": str(i), "role": role, "text": f"line {i}"}


async def test_turns_are_read_by_seq_in_pages(memory, request_context, api_client):
    bank, s = _bank(), memory.sessions
    await s.append(bank, "s1", _req(*(_page_turn(i) for i in range(1, 6))), request_context=request_context)
    page = await s.read_turns(bank, "s1", from_seq=2, limit=2, request_context=request_context)
    assert [(t.seq, t.content) for t in page.items] == [(2, "line 2"), (3, "line 3")]
    assert page.more
    rest = await s.read_turns(bank, "s1", from_seq=4, request_context=request_context)
    assert [t.seq for t in rest.items] == [4, 5]
    assert not rest.more
    window = await s.read_turns(bank, "s1", from_seq=2, to_seq=3, limit=2, request_context=request_context)
    assert [t.seq for t in window.items] == [2, 3]
    assert not window.more
    r = await api_client.get(f"/v1/default/banks/{bank}/sessions/s1/turns", params={"from_seq": 5})
    assert [t["content"] for t in r.json()["items"]] == ["line 5"]
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions/missing/turns")).status_code == 404


async def _seed_search_turns(s, bank: str, other: str, request_context) -> None:
    await s.append(
        bank,
        "a",
        _req(
            {"id": "1", "role": "user", "text": "Why does the invoice rounding drop half cents?"},
            {
                "id": "2",
                "role": "assistant",
                "text": "The invoice rounding uses floor, so half cents drop. Rounding rounding.",
            },
            {
                "id": "3",
                "role": "assistant",
                "kind": "tool_call",
                "tool": "Bash",
                "call_id": "c",
                "input": {"command": "ls"},
            },
            {"id": "4", "role": "tool", "kind": "tool_result", "call_id": "c", "text": "files: invoice and rounding"},
        ),
        request_context=request_context,
    )
    await s.append(
        bank,
        "b",
        _req({"id": "1", "role": "user", "text": "Deploy the invoice service"}),
        request_context=request_context,
    )
    await s.append(
        other,
        "a",
        _req({"id": "1", "role": "user", "text": "invoice rounding elsewhere"}),
        request_context=request_context,
    )


async def _assert_search_api_filters(api_client, bank: str) -> None:
    search = f"/v1/default/banks/{bank}/sessions/search"
    r = await api_client.get(search, params={"q": "invoice", "role": "user", "session_ids": ["a", "b"]})
    assert r.status_code == 200
    assert {(h["session_id"], h["seq"]) for h in r.json()["hits"]} == {("a", 1), ("b", 1)}
    assert (await api_client.get(search, params={"q": "zzzz"})).json() == {
        "hits": [],
        "more": False,
    }
    later = (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat()
    assert (await api_client.get(search, params={"q": "invoice rounding", "start_date": later})).json()["hits"] == []
    naive = {"q": "invoice rounding", "start_date": "2999-01-01T00:00:00"}
    assert (await api_client.get(search, params=naive)).json()["hits"] == []
    assert len((await api_client.get(search, params={"q": "invoice rounding", "end_date": later})).json()["hits"]) == 4


async def test_search_finds_turns_by_their_words_with_hatchery_filters(memory, request_context, api_client):
    """BM25 best first, with the words around the match; filtered by session, role and time; one bank only."""
    bank, other, s = _bank(), _bank(), memory.sessions
    await _seed_search_turns(s, bank, other, request_context)

    found = await s.search(bank, TurnSearch(query="invoice rounding", limit=10), request_context=request_context)
    hits = [(h.session_id, h.seq, h.role) for h in found.hits]
    assert set(hits) == {("a", 1, "user"), ("a", 2, "assistant"), ("a", 4, "tool"), ("b", 1, "user")}
    assert hits[0] == ("a", 2, "assistant")  # the turn that says it most ranks first
    assert hits[-1] == ("b", 1, "user")  # one of the two words
    assert not found.more
    assert all(h.score > 0 for h in found.hits)
    assert found.hits[0].snippet.startswith("The invoice rounding uses floor")

    def only(*, limit=10, **kw):
        return s.search(bank, TurnSearch(query="invoice rounding", limit=limit, **kw), request_context=request_context)

    assert {(h.session_id, h.seq) for h in (await only(session_ids=["b"])).hits} == {("b", 1)}
    assert {(h.session_id, h.seq) for h in (await only(role="user")).hits} == {("a", 1), ("b", 1)}
    assert (await only(start=datetime.now(timezone.utc) + timedelta(minutes=1))).hits == []
    assert len((await only(end=datetime.now(timezone.utc) + timedelta(minutes=1))).hits) == 4
    capped = await only(limit=1)
    assert len(capped.hits) == 1
    assert capped.more

    await _assert_search_api_filters(api_client, bank)


@pytest.mark.parametrize("size", [1, MAX_MESSAGES_PER_APPEND])
async def test_a_batch_resent_after_its_turns_were_saved_and_dropped_is_not_stored_again(
    memory, request_context, monkeypatch, size
):
    """A retry after a lost response finds every id, even for a full batch."""
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    messages = [{"id": str(i), "role": "user", "text": f"hello {i}"} for i in range(size)]
    batch = _req(*messages, {"kind": "turn_end"}, drop_saved_turns=True)
    await s.append(bank, "s1", batch, request_context=request_context)
    await s.append(bank, "s1", batch, request_context=request_context)
    assert len(submitted) == 1
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.message_count, summary.turn_count, summary.turns_since_save) == (size, size, 0)
