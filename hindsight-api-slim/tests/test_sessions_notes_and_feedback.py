"""Sessions: note verdicts, feedback line parsing, and chunk source quoting."""

import uuid

import pytest

from hindsight_api.engine.sessions._sources import SourceQuery
from tests.session_test_helpers import (
    _bank,
    _column,
    _edit,
    _reflect_stub,
    _req,
    _units_and_chunks,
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


async def test_the_agent_telling_the_user_about_notes_is_counted_once(memory, request_context, monkeypatch):
    """The agent names each note by number: one it used, one it did not need. Each note counts once
    however often it is named or the turn is resent; a number that is not a note of this session,
    and a user quoting the line, do not count."""
    bank = _bank()
    s = memory.sessions
    answers = [
        ("Before you change units.py: K is 1024.", [str(uuid.uuid4())]),
        ("Email is never masked.", [str(uuid.uuid4())]),
    ]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, []))
    ask = {"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
    await s.append(bank, "s1", _req(*_edit("1", "mask(email)")), request_context=request_context)
    used, unneeded = [n.number for n in (await s.get(bank, "s1", request_context=request_context)).thoughts]
    reply = (
        f"> 🧠 **From Hindsight memory (live session #{used})** — K is 1024, so I kept it.\n"
        f"> 🧠 **Hindsight note (live session #{unneeded})** — email masking; not needed here.\n"
        f"Again: **From Hindsight memory (live session #{used})** — and #999 is not a note: "
        "**From Hindsight memory (live session #999)**"
    )
    steps = (
        {"id": "q", "role": "user", "text": f"why **From Hindsight memory (live session #{unneeded})**?"},
        {"id": "a", "role": "assistant", "text": reply},
    )
    await s.append(bank, "s1", _req(*steps), request_context=request_context)
    await s.append(bank, "s1", _req(*steps), request_context=request_context)
    summary = await s.get(bank, "s1", request_context=request_context)
    assert summary.verdicts == {"used": 1, "all_clear": 1}

    # One line naming two notes credits both; a note first called not needed, then used, counts as used.
    later = {
        "id": "a2",
        "role": "assistant",
        "text": f"> 🧠 **From Hindsight memory (live session #{used} / #{unneeded})** — I masked nothing after all.",
    }
    await s.append(bank, "s1", _req(later), request_context=request_context)
    summary = await s.get(bank, "s1", request_context=request_context)
    assert summary.verdicts == {"used": 2, "all_clear": 0}
    assert [n.feedback.verdict for n in summary.thoughts if n.feedback] == ["used", "used"]
    # The list adds up every matched session, not only its page.
    page = await s.list(bank, limit=0, request_context=request_context)
    assert page.items == [] and page.totals.thought_count == 2 and page.totals.verdicts == {"used": 2}


async def test_thought_lines_give_each_note_its_verdict_and_set_aside_what_was_all_clear(
    memory, request_context, monkeypatch
):
    """The coding-agents plugin has the agent name notes as Hindsight thoughts: those count the same."""
    from hindsight_api.engine.sessions.watch import WatchState

    bank = _bank()
    s = memory.sessions
    answers = [
        ("Before you change units.py: K is 1024.", [str(uuid.uuid4())]),
        ("Email is never masked.", [str(uuid.uuid4())]),
    ]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, []))
    await s.append(
        bank,
        "s1",
        _req({"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}, thoughts=True, document=False),
        request_context=request_context,
    )
    await s.append(bank, "s1", _req(*_edit("1", "mask(email)")), request_context=request_context)
    used, unneeded = [n.number for n in (await s.get(bank, "s1", request_context=request_context)).thoughts]
    reply = (
        f"> 🧠 **Thanks to Hindsight thought #{used}**, I kept K at 1024.\n"
        f"> 🧠 Hindsight thought #{unneeded} — email masking; no change: no email here."
    )
    await s.append(bank, "s1", _req({"id": "a", "role": "assistant", "text": reply}), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.verdicts == {"used": 1, "all_clear": 1}
    # The note it set aside is kept so later checks are told not to raise it again.
    state = WatchState.model_validate(await _column(memory, bank, "s1", "watch_state"))
    assert state.set_aside == [unneeded]  # by number: the words are on the thought's row
    assert state.found_wrong == []  # "no change" is not "outdated": a later conflict may still speak
    # Each note carries what the agent made of it, in the agent's own words.
    feedback = {n.number: n.feedback for n in detail.thoughts}
    assert (feedback[used].verdict, feedback[used].reason) == ("used", "I kept K at 1024.")
    assert (feedback[unneeded].verdict, feedback[unneeded].reason) == ("all_clear", "no email here.")
    # The turn keeps the reply as sent; the lines a save writes leave out the lines about notes.
    from hindsight_api.engine.sessions.service import _saved_lines

    turns = (await s.read_turns(bank, "s1", request_context=request_context)).items
    assert "Hindsight thought" in turns[-1].content
    assert all("Hindsight thought" not in line.content for t in turns for line in _saved_lines(t))


async def test_a_note_is_quoted_from_the_chunk_that_states_its_rule(memory, request_context, monkeypatch):
    """An observation's source memories each point to a chunk: the newest is not always the one
    stating the rule, so the best sentence across them is quoted."""
    units = {
        "obs": {"text": "Each query gets a fresh session.", "source_memory_ids": ["new", "old"]},
        "new": {"chunk_id": "k-new", "document_id": "doc-new", "mentioned_at": "2026-10-23T10:00:00Z"},
        "old": {"chunk_id": "k-old", "document_id": "doc-old", "mentioned_at": "2026-10-20T10:00:00Z"},
    }
    chunks = {
        "k-new": "The bucket is not created by CI, so each environment needs a manual step.",
        "k-old": '{"role": "user", "content": "Each query creates a fresh query session, with one query at a time."}',
    }
    read = _units_and_chunks(monkeypatch, memory, units, chunks)
    src = await memory.sessions._source_of(
        ["obs"],
        SourceQuery(_bank(), "Revert the shared session: each query creates a fresh query session.", request_context),
    )
    assert src is not None and src.source.document_id == "doc-old"
    assert (
        src.source.quote == "Each query creates a fresh query session, with one query at a time."
    )  # its words, not JSON
    assert read == ["k-new", "k-old"]  # newest first


async def test_a_note_is_sourced_from_the_memory_that_states_it_not_the_first_used(
    memory, request_context, monkeypatch
):
    """sdebench dedupe-amended: the first memory was about the module, so the rule was cited as its commit."""
    units = {
        "about": {"text": "merge_records concatenates disjoint lists.", "chunk_id": "k1", "document_id": "git:abc"},
        "rule": {
            "text": "On a duplicate key the record with more non-empty fields is kept.",
            "chunk_id": "k2",
            "document_id": "chat:1",
        },
    }
    chunks = {
        "k1": "feat: add crmsync module. merge_records concatenates disjoint lists of records.",
        "k2": "Keep the record with more non-empty fields on a duplicate key, the CRM one on a tie.",
    }
    _units_and_chunks(monkeypatch, memory, units, chunks)
    src = await memory.sessions._source_of(
        ["about", "rule"],
        SourceQuery(_bank(), "On a duplicate key, the record with more non-empty fields is kept.", request_context),
    )
    assert src is not None and src.source.document_id == "chat:1" and src.source.quote.startswith("Keep the record")


async def test_a_sentence_sharing_a_word_or_two_with_the_note_is_not_quoted(memory, request_context, monkeypatch):
    """Coding bench 2026-12-10: a quote about HTML table tags made the agent set aside a right MIME rule."""
    units = {"m": {"text": "csv files are served as text/csv.", "chunk_id": "k", "document_id": "chat:1"}}
    _units_and_chunks(monkeypatch, memory, units, {"k": "Tables use thead and tbody for csv exports."})
    src = await memory.sessions._source_of(
        ["m"], SourceQuery(_bank(), "Serve .csv as text/csv, never octet-stream.", request_context)
    )
    assert src is not None and (src.source.document_id, src.source.quote) == ("chat:1", "")


async def test_a_note_whose_chunks_state_nothing_names_its_document_without_a_quote(
    memory, request_context, monkeypatch
):
    units = {"m": {"text": "CRLF line endings.", "chunk_id": "k", "document_id": "chat:1"}}
    _units_and_chunks(monkeypatch, memory, units, {"k": "nothing relevant here at all, honestly"})
    src = await memory.sessions._source_of(
        ["m"], SourceQuery(_bank(), "The ERP format uses CRLF line endings.", request_context)
    )
    assert src is not None and (src.source.document_id, src.source.quote) == ("chat:1", "")
    # Memories that are all gone: no source, and the note stands without one.
    assert await memory.sessions._source_of(["gone"], SourceQuery(_bank(), "anything", request_context)) is None


async def test_a_sent_note_carries_its_quoted_source(memory, request_context, monkeypatch):
    units = {"m1": {"text": "Half cents round down.", "chunk_id": "k", "document_id": "chat:pay"}}
    _units_and_chunks(monkeypatch, memory, units, {"k": "We agreed: half cents round down, always."})
    note = "Before you change pay/rounding.py: half cents round down."
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(note, ["m1"])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the half cent rounding in pay/rounding.py"}
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
    [delivered] = (await s.append(bank, "s1", _req(), request_context=request_context)).thoughts
    assert delivered.source is not None
    assert (delivered.source.document_id, delivered.source.quote) == (
        "chat:pay",
        "We agreed: half cents round down, always.",
    )


@pytest.mark.parametrize(
    ("line", "verdict", "reason"),
    [
        ("> 🧠 **Thanks to Hindsight thought #7**, I kept K at 1024.", "used", "I kept K at 1024."),
        (
            "> 🧠 Hindsight thought #7 — K is 1024; all clear: this change does not touch K.",
            "all_clear",
            "this change does not touch K.",
        ),
        (
            "> 🧠 Hindsight thought #7 — K is 1000; outdated: the commit it cites sets 1024.",
            "outdated",
            "the commit it cites sets 1024.",
        ),
        # The line without the 🧠 (dropped 2026-12-14).
        (
            "> Hindsight thought #7 — K is 1024; all clear: this change does not touch K.",
            "all_clear",
            "this change does not touch K.",
        ),
        ("> **Thanks to Hindsight thought #7**, I kept K at 1024.", "used", "I kept K at 1024."),
        ("- Hindsight thought #7 — K is 1024; all clear: done.", "all_clear", "done."),
        ("> 1. Hindsight thought #7 — K is 1000; outdated: it is 1024.", "outdated", "it is 1024."),
        # The words asked before 2026-12-14, still written by agents in sessions started earlier.
        (
            "> 🧠 Hindsight thought #7 — K is 1024; no change: I already used 1024.",
            "all_clear",
            "I already used 1024.",
        ),
        (
            "> 🧠 Hindsight thought #7 — K is 1000; wrong: the commit it cites sets 1024.",
            "outdated",
            "the commit it cites sets 1024.",
        ),
        (
            "> 🧠 Hindsight thought #7 — K is 1024; already had it: the fix uses 1024 since the first edit.",
            "known",
            "the fix uses 1024 since the first edit.",
        ),
        ("> 🧠 Hindsight thought #7 — K is 1024", "all_clear", "K is 1024"),
        # Thoughts that changed nothing share one line (plural), each read on its own.
        (
            "> 🧠 Hindsight thoughts #7, #9 — two ports notes; no change: other task.",
            "all_clear",
            "other task.",
        ),
        # The shape an agent wrote in beta: a colon, and a sentence before "No change:".
        (
            "> 🧠 Hindsight thought #7: K is 1024. No change: the fix already uses it.",
            "all_clear",
            "the fix already uses it.",
        ),
        # Live drift: no dash or colon, no quote mark, "said" and a capital "Wrong:" (2026-11-13).
        (
            "🧠 Hindsight thought #7 said K is 1000. Wrong: the commit it cites sets 1024.",
            "outdated",
            "the commit it cites sets 1024.",
        ),
        (
            "🧠 Hindsight thought #7 said K is 1024. No change: I already used it.",
            "all_clear",
            "I already used it.",
        ),
    ],
)
def test_the_line_an_agent_writes_about_a_note_gives_its_verdict(line, verdict, reason):
    from hindsight_api.engine.sessions.service import thought_feedback

    fb = thought_feedback(line)[7]
    assert (fb.verdict, fb.reason) == (verdict, reason)


def test_thoughts_that_changed_nothing_can_share_one_line():
    from hindsight_api.engine.sessions.service import thought_feedback

    fb = thought_feedback("> 🧠 Hindsight thoughts #7, #9 and #12 — ports and screenshots; no change: other task.")
    assert sorted(fb) == [7, 9, 12] and {f.verdict for f in fb.values()} == {"all_clear"}


def test_a_thought_named_inside_a_sentence_is_not_a_verdict():
    from hindsight_api.engine.sessions.service import thought_feedback

    assert thought_feedback("As Hindsight thought #7 said, K is 1024, so I kept it.") == {}
    assert thought_feedback("Hindsight thought #7 flagged K; I changed it to 1024.") == {}


def test_used_wins_when_a_message_names_a_note_twice():
    from hindsight_api.engine.sessions.service import thought_feedback

    text = "> 🧠 Hindsight thought #3 — x; no change: done\n> 🧠 **Thanks to Hindsight thought #3**, fixed y."
    assert thought_feedback(text)[3].verdict == "used"


async def test_a_wrong_verdict_mutes_the_note_and_a_later_credit_wins(memory, request_context, monkeypatch):
    from hindsight_api.engine.sessions.watch import WatchState

    note = "Before you change units.py: K is 1000."
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(note, [str(uuid.uuid4())])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}
    await s.append(bank, "s1", _req(ask, thoughts=True, document=False), request_context=request_context)
    [n] = (await s.get(bank, "s1", request_context=request_context)).thoughts
    wrong = f"🧠 Hindsight thought #{n.number} said K is 1000. Wrong: the commit sets 1024."
    await s.append(bank, "s1", _req({"id": "a", "role": "assistant", "text": wrong}), request_context=request_context)
    state = WatchState.model_validate(await _column(memory, bank, "s1", "watch_state"))
    assert state.found_wrong == [n.number] and state.set_aside == [n.number]
    credit = f"> 🧠 **Thanks to Hindsight thought #{n.number}**, I kept K after all."
    await s.append(bank, "s1", _req({"id": "b", "role": "assistant", "text": credit}), request_context=request_context)
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.verdicts == {"used": 1, "outdated": 0} and detail.thoughts[0].feedback.verdict == "used"
    state = WatchState.model_validate(await _column(memory, bank, "s1", "watch_state"))
    assert (state.found_wrong, state.set_aside) == ([], [])


async def test_a_sentence_the_agent_already_sees_is_not_the_quote(memory, request_context, monkeypatch):
    """Coding bench dedupe-001 (2026-12-10): the right rule was quoted with the buggy line under fix,
    which the agent had in view, so it set the rule aside as unsupported. The rule's chat is quoted."""
    units = {
        "code": {
            "text": 'merge_records keys on key = (rec["email"], rec["updated"]).',
            "chunk_id": "k1",
            "document_id": "git:abc",
        },
        "rule": {
            "text": "Duplicates are the same email case-insensitively on the same day.",
            "chunk_id": "k2",
            "document_id": "chat:1",
        },
    }
    chunks = {
        "k1": 'def merge_records(primary, incoming):\n    key = (rec["email"], rec["updated"])',
        "k2": "Duplicates are the same email case-insensitively on the same day, most-filled record wins.",
    }
    _units_and_chunks(monkeypatch, memory, units, chunks)
    note = 'Your code uses key = (rec["email"], rec["updated"]); duplicates are the same email on the same day.'
    seen = 'MY REQUEST: fix dedupe. FILE crmsync/dedupe.py:\n    key = (rec["email"], rec["updated"])'
    src = await memory.sessions._source_of(["code", "rule"], SourceQuery(_bank(), note, request_context, seen=seen))
    assert src is not None and src.source.document_id == "chat:1" and src.source.quote.startswith("Duplicates")
