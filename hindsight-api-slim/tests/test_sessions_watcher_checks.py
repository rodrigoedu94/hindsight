"""Sessions: watcher check execution, timeouts, deduplication, state, and moment tracing."""

import asyncio
import uuid

import pytest

from hindsight_api.engine.sessions.watch import QUESTION
from tests.session_test_helpers import (
    _bank,
    _column,
    _edit,
    _env,
    _record_retains,
    _reflect_stub,
    _req,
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


async def test_a_check_that_runs_too_long_gives_up_and_the_session_goes_on(memory, request_context, monkeypatch):
    """A note after the agent has moved on is no use: a check past CHECK_TIMEOUT_S is counted as an error."""
    from hindsight_api.engine.sessions import service as svc

    monkeypatch.setattr(svc, "CHECK_TIMEOUT_S", 0.2)

    async def slow_reflect(**kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(memory, "reflect_async", slow_reflect)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}, thoughts=True, document=False),
        request_context=request_context,
    )
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.outcomes == {"error": 1} and detail.thoughts == [] and detail.checked_count == 1


async def test_without_live_no_check_runs(memory, request_context, monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("note", [])], calls))
    bank = _bank()
    r = await memory.sessions.append(
        bank,
        "s1",
        _req({"id": "a", "role": "user", "text": "Fix the rounding bug in it"}),
        request_context=request_context,
    )
    assert calls == [] and r.thoughts == [] and not r.checking


async def test_the_clients_thought_query_is_added_to_every_check_until_cleared(memory, request_context, monkeypatch):
    """A client adds to the watcher's question through the append's state; the latest one sent is kept."""
    calls: list[dict] = []
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([], calls))
    bank, s = _bank(), memory.sessions
    rule = "Report recorded decisions verbatim; what the code does now is never a decision."
    request = {"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}
    await s.append(
        bank,
        "s1",
        _req(request, {"kind": "state", "data": {"thought_query": rule}}, thoughts=True, document=False),
        request_context=request_context,
    )
    await s.append(bank, "s1", _req(*_edit("1", "HALF_UP")), request_context=request_context)
    await s.append(
        bank,
        "s1",
        _req(*_edit("2", "HALF_EVEN"), {"kind": "state", "data": {"thought_query": ""}}),
        request_context=request_context,
    )

    assert [c["query"] for c in calls] == [f"{QUESTION}\n\nAlso: {rule}", f"{QUESTION}\n\nAlso: {rule}", QUESTION]


async def test_a_second_rewording_of_a_thought_sent_minutes_ago_is_held_back(memory, request_context, monkeypatch):
    """The agent answers at its turn's end: one reworded thought on new memories goes out as a reminder,
    the next one, before any verdict, is a repeat."""
    calls: list[dict] = []
    answers = [
        (
            "Before you change pay/rounding.py: half cents round down (HALF_DOWN), decided 2026-11-02.",
            [str(uuid.uuid4())],
        ),
        ("Half cents round down in pay/rounding.py (HALF_DOWN), as decided 2026-11-02.", [str(uuid.uuid4())]),
        ("In pay/rounding.py half cents round down (HALF_DOWN), decided 2026-11-02.", [str(uuid.uuid4())]),
    ]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, calls))
    bank, s = _bank(), memory.sessions
    request = {"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}
    await s.append(bank, "s1", _req(request, thoughts=True, document=False), request_context=request_context)
    await s.append(bank, "s1", _req(*_edit("1", "HALF_UP")), request_context=request_context)
    await s.append(bank, "s1", _req(*_edit("2", "HALF_EVEN")), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert len(calls) == 3 and detail.outcomes == {"thought": 2, "repeat": 1}
    repeat = detail.recent_moments[-1]
    assert (repeat.repeat_reason, repeat.repeat_of) == ("recent", detail.thoughts[0].number)


async def test_a_client_that_lost_its_ack_is_not_handed_old_notes_again(memory, request_context, monkeypatch):
    """Live: a reboot wiped the plugin's state, it sent ack 0, and every note of the session came back."""
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("Half cents round down.", [str(uuid.uuid4())])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the half cent rounding in pay/rounding.py"}
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
    assert [n.seq for n in (await s.append(bank, "s1", _req(), request_context=request_context)).thoughts] == [1]
    await s.append(bank, "s1", _req(ack=1), request_context=request_context)
    # Now the client forgets: ack 0, on an append and on a poll.
    assert (await s.append(bank, "s1", _req(ack=0), request_context=request_context)).thoughts == []
    more = _req({"id": "3", "role": "assistant", "text": "Done."}, ack=0)
    assert (await s.append(bank, "s1", more, request_context=request_context)).thoughts == []


async def test_an_abstained_check_is_counted_silent(memory, request_context, monkeypatch):
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("", [])], []))
    bank = _bank()
    r = await memory.sessions.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding bug in it"}, thoughts=True),
        request_context=request_context,
    )
    detail = await memory.sessions.get(bank, "s1", request_context=request_context)
    assert detail.outcomes == {"silent": 1} and detail.checked_count == 1 and r.thoughts == []


async def test_a_failed_check_is_counted_and_the_session_goes_on(memory, request_context, monkeypatch):
    async def broken(**_):
        raise RuntimeError("provider down")

    monkeypatch.setattr(memory, "reflect_async", broken)
    bank = _bank()
    r = await memory.sessions.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding bug in it"}, thoughts=True),
        request_context=request_context,
    )
    detail = await memory.sessions.get(bank, "s1", request_context=request_context)
    assert detail.outcomes == {"error": 1} and r.thoughts == [] and detail.message_count == 1


async def test_a_note_already_sent_word_for_word_is_a_repeat(memory, request_context, monkeypatch):
    """A heads-up does not use its memory up, but the same words never go out twice."""
    rule = "Before you change units.py: K is 1024, never 1000."
    answers = [(rule, [str(uuid.uuid4())]), (rule, [str(uuid.uuid4())])]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, []))
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the unit sizes in units.py"}, thoughts=True, document=False),
        request_context=request_context,
    )
    await s.append(bank, "s1", _req(*_edit("1", "K = 1000")), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.outcomes == {"thought": 1, "repeat": 1} and [n.text for n in detail.thoughts] == [rule]


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            (["session:s1"], False), id="sources0-False"
        ),  # built only from this session's own saved turns: the agent has them
        pytest.param(
            (["session:s1", "chat:past"], True), id="sources1-True"
        ),  # a real past point restated in this session: kept
        pytest.param((["chat:past"], True), id="sources2-True"),
    ],
)
async def test_a_note_resting_on_this_sessions_own_turns_is_not_sent(memory, request_context, monkeypatch, case):
    sources, noted = case
    own, past = str(uuid.uuid4()), str(uuid.uuid4())
    answer = ("Before you change bar.js: totals are in points.", [past, own])
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([answer], []))
    units = {
        past: {"document_id": "chat:older"},
        own: {"document_id": None, "source_memory_ids": [f"src{i}" for i in range(len(sources))]},
        **{f"src{i}": {"document_id": d} for i, d in enumerate(sources)},
    }

    async def get_memory_unit(bank_id, memory_id, request_context):
        return units.get(memory_id)

    monkeypatch.setattr(memory, "get_memory_unit", get_memory_unit)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the totals in bar.js"}, thoughts=True, document=False),
        request_context=request_context,
    )
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.outcomes == ({"thought": 1} if noted else {"repeat": 1})


async def test_a_rerun_of_the_same_request_inherits_what_earlier_runs_set_aside(memory, request_context):
    """A scheduled job's runs are separate sessions with one request: what one run set aside, the next is told."""
    from hindsight_api.engine.sessions.watch import WatchState

    bank, s = _bank(), memory.sessions
    # Each run's request names its own run folder: only the numbers differ.
    job = "You are running the scheduled job 'disk-guard'. Read JOB.md and do what it says. Write runs/{}/summary.md."
    await s.append(
        bank,
        "run1",
        _req({"id": "1", "role": "user", "text": job.format("20261031-025859.367")}, thoughts=True, document=False),
        request_context=request_context,
    )
    backend = await memory._get_backend()
    async with backend.acquire() as conn:  # an earlier run that set a note aside
        await conn.execute(
            "UPDATE sessions SET watch_state = jsonb_set(watch_state, '{set_aside}', '[41]') WHERE bank_id = $1 AND session_id = 'run1'",
            bank,
        )
    await s.append(
        bank,
        "run2",
        _req({"id": "1", "role": "user", "text": job.format("20261031-040756.139")}, thoughts=True, document=False),
        request_context=request_context,
    )
    state = WatchState.model_validate(await _column(memory, bank, "run2", "watch_state"))
    assert state.set_aside == [41]  # thought #41, by its bank-wide number
    # Runs that used a note set the other aside as already done: the next attempt still hears it.
    async with backend.acquire() as conn:
        await conn.execute(
            """UPDATE sessions SET verdicts = '{"used": 1}' WHERE bank_id = $1 AND session_id IN ('run1', 'run2')""",
            bank,
        )
    await s.append(
        bank,
        "run2b",
        _req({"id": "1", "role": "user", "text": job.format("20261031-050000.000")}, thoughts=True, document=False),
        request_context=request_context,
    )
    assert WatchState.model_validate(await _column(memory, bank, "run2b", "watch_state")).set_aside == []
    await s.append(
        bank,
        "run3",
        _req({"id": "1", "role": "user", "text": "go on"}, thoughts=True, document=False),
        request_context=request_context,
    )
    assert WatchState.model_validate(await _column(memory, bank, "run3", "watch_state")).set_aside == []


async def test_a_note_keeps_every_step_that_made_it_and_each_check_leaves_a_short_record(
    memory, request_context, monkeypatch
):
    """Notes are few: each keeps how the server made it (what reflect was told, its searches and model
    calls, the memories used). Every check, note or not, leaves a short record."""
    note = "Before you change pay/rounding.py: half cents round down."
    memory_id = str(uuid.uuid4())
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(note, [memory_id]), ("", [])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the half cent rounding in pay/rounding.py"}
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
    await s.append(bank, "s1", _req(*_edit("2", "def round_half(x): ...")), request_context=request_context)

    detail = await s.get(bank, "s1", request_context=request_context)
    (sent,) = detail.thoughts
    assert sent.moment == "Fix the half cent rounding in pay/rounding.py"
    trace = sent.trace
    assert trace is not None and trace.question == QUESTION and trace.answer == note
    # Reflect picks its own searches: none are handed to it.
    assert "Fix the half cent rounding" in trace.context
    assert [m.id for m in trace.memories] == [memory_id]
    assert [(st.kind, st.ms) for st in trace.steps] == [("final", 5)]
    # The work's check stayed silent; its record names the newest step of the batch.
    assert [(c.trigger, c.outcome, c.thought_number) for c in detail.recent_moments] == [
        ("request", "thought", sent.number),
        ("work", "silent", None),
    ]
    assert detail.recent_moments[1].moment.startswith("agent said: I changed p (2)")
    # A sent thought keeps its trace on the thought; a silent check keeps its own on the record, so a
    # wrong silence can be read.
    assert detail.recent_moments[0].trace is None
    silent = detail.recent_moments[1].trace
    assert silent is not None and silent.question == QUESTION and silent.answer == ""
    assert "agent said: I changed p (2)" in silent.context


async def test_thoughts_work_without_a_document(memory, request_context, monkeypatch):
    """The watcher reads the bank's memories, not this session's: with `document` off it still checks
    and sends a thought, and nothing is saved."""
    submitted = _record_retains(memory, monkeypatch)
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("K is 1024 here.", [str(uuid.uuid4())])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the unit sizes in units.py"}
    r = await s.append(
        bank, "s1", _req(ask, {"kind": "turn_end"}, thoughts=True, document=False), request_context=request_context
    )
    detail = await s.get(bank, "s1", request_context=request_context)
    assert [n.text for n in detail.thoughts] == ["K is 1024 here."] and detail.thoughts[0].turn_seq == 1
    _env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "0")
    await s.run_sync({"bank_id": bank, "session_id": "s1"})
    assert submitted == [] and r.thoughts == []
    assert (await s.append(bank, "s1", _req(), request_context=request_context)).thoughts[0].text == "K is 1024 here."


async def test_a_moment_set_aside_before_any_check_is_kept_with_why(memory, request_context, monkeypatch):
    """The session's record shows every moment, not only the checked ones: work a new request came
    before is kept as `not checked: ...`, with when it was seen."""
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([], []))
    bank, s = _bank(), memory.sessions
    said = {"id": "1", "role": "assistant", "text": "I will clean the build folder and then redeploy the service."}
    ask = {"id": "2", "role": "user", "text": "Stop, update the changelog for the release first"}
    await s.append(bank, "s1", _req(said, ask, thoughts=True, document=False), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    passed, checked = detail.recent_moments
    assert (passed.trigger, passed.outcome) == ("work", "not checked: a new request came first")
    assert (passed.turn_seq, checked.turn_seq) == (1, 2)  # the turns that made the moments
    assert passed.seen_at is not None and passed.started_at is None
    # The request that came first was checked: seen, then started, then ended.
    assert (checked.trigger, checked.outcome) == ("request", "silent")
    assert checked.seen_at <= checked.started_at <= checked.at
    assert detail.outcomes == {"not checked: a new request came first": 1, "silent": 1} and detail.checked_count == 1


async def test_the_file_a_request_points_to_has_its_own_column_and_is_not_rewritten_with_the_state(
    memory, request_context
):
    """The job file is the largest part of the watcher's state and rarely changes: it is kept in its own
    column, written when it changes, so an append does not rewrite it with the state."""
    bank, s = _bank(), memory.sessions
    job = {"id": "1", "role": "user", "text": "Read /jobs/site/JOB.md and do what it says."}
    read = {
        "id": "2",
        "role": "assistant",
        "kind": "tool_call",
        "tool": "Read",
        "call_id": "t1",
        "input": {"file_path": "/jobs/site/JOB.md"},
    }
    out = {"id": "3", "role": "tool", "kind": "tool_result", "call_id": "t1", "text": "Improve at most 2 pages."}
    await s.append(bank, "s1", _req(job, read, out, thoughts=True, document=False), request_context=request_context)
    assert (await _column(memory, bank, "s1", "request_file")).endswith("Improve at most 2 pages.")
    assert "request_file" not in await _column(memory, bank, "s1", "watch_state")


async def test_thought_numbers_in_the_session_keep_counting_after_old_rows_are_gone(
    memory, request_context, monkeypatch
):
    """A client acknowledges thoughts by their number in the session: it keeps counting from the
    session's count, not from the rows the retention sweep left."""
    answers = [("Half cents round down.", [str(uuid.uuid4())]), ("K is 1024.", [str(uuid.uuid4())])]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the rounding bug in pay/rounding.py please"}
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        await conn.execute("DELETE FROM session_moments WHERE bank_id = $1", bank)
    more = {"id": "2", "role": "user", "text": "Now fix the unit sizes in units.py too"}
    await s.append(bank, "s1", _req(more), request_context=request_context)
    assert [n.seq for n in (await s.get(bank, "s1", request_context=request_context)).thoughts] == [2]
