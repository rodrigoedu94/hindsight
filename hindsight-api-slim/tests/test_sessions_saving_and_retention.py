"""Sessions: document saving cadence, sync scheduling, dropped turns, and retention."""

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from hindsight_api.engine.sessions.turns import TurnSearch
from tests.session_regression_helpers import use_queue
from tests.session_test_helpers import (
    _bank,
    _column,
    _env,
    _lines,
    _record_retains,
    _reflect_stub,
    _req,
    _turn_seqs,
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


async def test_a_save_is_dated_by_its_first_turn_not_by_when_the_session_was_created(
    memory, request_context, monkeypatch
):
    # A client replaying an old conversation: the save must carry the conversation's time, under the key retain
    # reads, or extraction resolves "last year" against today (LoCoMo: 2023 chats, a 2022 painting stored as 2025).
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "old",
        _req(
            {"id": "1", "role": "user", "text": "I painted that lake sunrise last year", "at": "2023-05-08T13:56:00Z"},
            {"id": "2", "role": "assistant", "text": "It's lovely", "at": "2023-05-08T13:57:00Z"},
            {"kind": "turn_end"},
        ),
        request_context=request_context,
    )
    item = submitted[0]["contents"][0]
    assert item["event_date"].startswith("2023-05-08T13:56:00") and "timestamp" not in item


async def test_a_save_is_queued_only_every_n_turns(memory, request_context, monkeypatch):
    use_queue(memory, monkeypatch)
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "2")
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "first"}, {"kind": "turn_end"}),
        request_context=request_context,
    )
    # The same turn end again (a retry, a second hook): still one turn.
    await s.append(bank, "s1", _req({"kind": "turn_end"}), request_context=request_context)
    assert submitted == [] and await _column(memory, bank, "s1", "turns_since_save") == 1
    await s.append(
        bank,
        "s1",
        _req({"id": "2", "role": "user", "text": "second"}, {"kind": "turn_end"}),
        request_context=request_context,
    )
    assert len(submitted) == 1
    assert _lines(submitted[0]["contents"][0])[1:] == [("user", "first"), ("user", "second")]
    assert await _column(memory, bank, "s1", "turns_since_save") == 0


async def test_a_long_turn_is_saved_without_waiting_for_its_end(memory, request_context, monkeypatch):
    """A turn that leaves SAVE_AT_TURNS turns unsaved without ending is saved anyway."""
    use_queue(memory, monkeypatch)
    from hindsight_api.engine.sessions import service as svc

    monkeypatch.setattr(svc, "SAVE_AT_TURNS", 4)
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    say = lambda i: {"id": str(i), "role": "assistant", "text": f"step {i}"}  # noqa: E731
    await s.append(bank, "s1", _req(*(say(i) for i in range(3))), request_context=request_context)
    assert submitted == []  # 3 turns: under the threshold, and no turn end
    await s.append(bank, "s1", _req(say(3)), request_context=request_context)
    assert len(submitted) == 1  # 4 unsaved: saved mid-turn
    await s.append(bank, "s1", _req(say(4)), request_context=request_context)
    assert len(submitted) == 1  # 1 unsaved since: waits for the next stretch or the turn end


async def test_a_due_save_moves_the_waiting_sync_to_now(memory, request_context):
    """One sync waits per session, maybe parked until the idle save: a save that becomes due (or a new
    moment) moves it to now (queued again it would be dropped as a duplicate and wait out the idle time)."""
    bank, s = _bank(), memory.sessions
    await s.append(bank, "s1", _req({"id": "1", "role": "user", "text": "hi"}), request_context=request_context)
    backend = await memory._get_backend()
    later = datetime.now(timezone.utc) + timedelta(minutes=10)

    async def waits_until(session_id: str):
        async with backend.acquire() as conn:
            return await conn.fetchval(
                "SELECT next_retry_at FROM async_operations WHERE bank_id = $1 AND operation_type = 'session_sync' "
                "AND status = 'pending' AND task_payload->>'session_id' = $2",
                bank,
                session_id,
            )

    async with backend.acquire() as conn:
        await conn.execute("DELETE FROM async_operations WHERE bank_id = $1 AND operation_type = 'session_sync'", bank)
        for sid in ("s1", "other"):
            await conn.execute(
                "INSERT INTO async_operations (operation_id, bank_id, operation_type, status, task_payload, "
                "next_retry_at) VALUES ($1, $2, 'session_sync', 'pending', $3::jsonb, $4)",
                uuid.uuid4(),
                bank,
                json.dumps({"bank_id": bank, "session_id": sid}),
                later,
            )
    await s._queue_sync(bank, "s1", request_context)
    assert await waits_until("s1") == later  # not due: it keeps waiting
    await s._queue_sync(bank, "s1", request_context, now=True)
    assert await waits_until("s1") is None
    assert await waits_until("other") == later  # another session's save is its own


async def test_one_sync_checks_first_saves_even_when_the_check_breaks_and_parks_until_the_earliest_wait(
    memory, request_context, monkeypatch
):
    """A session has one operation for its checks and its save. The check runs first (its note is the
    part the agent waits on); a broken check does not hold up the save; what is left parks the sync until
    the earliest of a moment settling and the idle save."""
    from hindsight_api.worker.exceptions import DeferOperation

    order: list[str] = []
    submitted = _record_retains(memory, monkeypatch)
    s, bank = memory.sessions, _bank()
    real_check = s._check

    async def check(*a, **k):
        order.append("check")
        return await real_check(*a, **k)

    monkeypatch.setattr(s, "_check", check)
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("", [])], []))
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    _env(monkeypatch, "HINDSIGHT_API_SESSION_CHECK_QUIET_MS", "0")
    ask = {"id": "1", "role": "user", "text": "Fix the rounding bug in pay/rounding.py"}
    await s.append(
        bank, "s1", _req(ask, {"kind": "turn_end"}, thoughts=True, document=True), request_context=request_context
    )
    # On this test backend the append's own sync ran at once: checked, then saved.
    assert order == ["check"] and len(submitted) == 1

    async def broken(*a, **k):
        raise RuntimeError("check store down")

    monkeypatch.setattr(s, "_run_checks", broken)
    more = {"id": "2", "role": "user", "text": "Also fix the footer links in base.html please"}
    await s.append(bank, "s1", _req(more, {"kind": "turn_end"}), request_context=request_context)
    assert len(submitted) == 2  # the check broke, the save still ran

    # Parked: nothing due now, a moment settling in 0.5 s and the idle save in 10 minutes: the moment wins.
    async def settling(*a, **k):
        return datetime.now(timezone.utc) + timedelta(milliseconds=500)

    monkeypatch.setattr(s, "_run_checks", settling)
    use_queue(memory, monkeypatch)
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "10")
    await s.append(
        bank, "s1", _req({"id": "3", "role": "user", "text": "and the header"}), request_context=request_context
    )
    with pytest.raises(DeferOperation) as parked:
        await s.run_sync({"bank_id": bank, "session_id": "s1"})
    assert (parked.value.exec_date - datetime.now(timezone.utc)).total_seconds() < 1


async def test_drop_saved_turns_deletes_them_once_saved(memory, request_context, monkeypatch):
    """Even in a short session, only the ids stay after the save."""
    use_queue(memory, monkeypatch)
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "hello"}, {"kind": "turn_end"}, drop_saved_turns=True),
        request_context=request_context,
    )
    assert _lines(submitted[0]["contents"][0])[1:] == [("user", "hello")]
    assert await _turns(memory, bank, "s1", request_context) == []
    found = await s.search(bank, TurnSearch(query="hello", limit=10), request_context=request_context)
    assert found.hits == []
    await s.append(bank, "s1", _req({"id": "2", "role": "user", "text": "after"}), request_context=request_context)
    page = await s.read_turns(bank, "s1", request_context=request_context)
    assert [(t.seq, t.content) for t in page.items] == [(2, "after")]  # numbering goes on
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.turn_count, summary.saved_turn_count, summary.unsaved_turn_count) == (2, 1, 1)


async def test_the_summary_counts_saved_and_waiting_turns_by_seq(memory, request_context, monkeypatch):
    """saved = the last saved turn's seq, waiting = the turns after it: turns, not document lines."""
    use_queue(memory, monkeypatch)
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    turn = (
        {"id": "1", "role": "user", "text": "hi"},
        {"id": "2", "role": "assistant", "text": "hello"},
        {"kind": "turn_end"},
    )
    await s.append(bank, "s1", _req(*turn), request_context=request_context)
    await s.append(bank, "s1", _req({"id": "3", "role": "user", "text": "more"}), request_context=request_context)
    summary = await s.get(bank, "s1", request_context=request_context)
    assert (summary.turn_count, summary.saved_turn_count, summary.unsaved_turn_count) == (3, 2, 1)


async def test_retention_removes_old_moments_and_saved_turns_never_an_unsaved_one(memory, request_context, monkeypatch):
    """Turns and moments are kept HINDSIGHT_API_SESSION_RETENTION_DAYS, like the LLM request log; a
    turn not saved into the document yet is never removed, however old: it would be lost from memory.
    The session row and its counts stay."""
    use_queue(memory, monkeypatch)
    from hindsight_api.engine.maintenance import MaintenanceLoop

    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    _record_retains(memory, monkeypatch)
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("", [])], []))
    bank, s = _bank(), memory.sessions
    _env(monkeypatch, "HINDSIGHT_API_SESSION_CHECK_QUIET_MS", "0")
    ask = {"id": "1", "role": "user", "text": "Fix the rounding bug in pay/rounding.py please"}
    await s.append(
        bank, "s1", _req(ask, {"kind": "turn_end"}, thoughts=True, document=True), request_context=request_context
    )
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "10")
    await s.append(
        bank, "s1", _req({"id": "2", "role": "user", "text": "and the footer"}), request_context=request_context
    )
    before = await s.get(bank, "s1", request_context=request_context)
    assert (before.saved_turn_count, before.unsaved_turn_count) == (1, 1) and before.recent_moments
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        await conn.execute("UPDATE session_turns SET created_at = now() - interval '30 days' WHERE bank_id = $1", bank)
        await conn.execute("UPDATE session_moments SET at = now() - interval '30 days' WHERE bank_id = $1", bank)

    loop = MaintenanceLoop(memory)
    await loop._purge_expired("session_moments", "at", 7)
    await loop._purge_expired("session_turns", "created_at", 7)

    after = await s.get(bank, "s1", request_context=request_context)
    assert [seq for seq, _ in await _turn_seqs(memory, bank, "s1")] == [2]  # the unsaved turn stays
    assert (
        after.recent_moments == [] and after.outcomes == before.outcomes and after.checked_count == before.checked_count
    )


async def test_retention_removes_old_turns_of_a_session_that_does_not_save(memory, request_context):
    """With `document` off nothing is ever saved, so no turn is held back for memory: they expire."""
    from hindsight_api.engine.maintenance import MaintenanceLoop

    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "s1", _req({"id": "1", "role": "user", "text": "hi"}, document=False), request_context=request_context
    )
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        await conn.execute("UPDATE session_turns SET created_at = now() - interval '30 days' WHERE bank_id = $1", bank)
    await MaintenanceLoop(memory)._purge_expired("session_turns", "created_at", 7)
    assert await _turn_seqs(memory, bank, "s1") == []
