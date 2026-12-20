"""Live Hermes tool calls must keep their original identity across a lost response."""

import pytest
import test_sessions

server = test_sessions.server


def _tool_transcript(call_ids):
    calls = [{"id": key, "type": "function", "function": {"name": "terminal", "arguments": "{}"}} for key in call_ids]
    return [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Checking.", "tool_calls": calls},
        *[{"role": "tool", "tool_call_id": key, "content": f"transcript {key}"} for key in call_ids],
        {"role": "assistant", "content": "Done."},
    ]


def test_unconfirmed_tool_is_scoped_to_its_turn_even_without_a_transcript(provider, server, monkeypatch):
    instance, fake = test_sessions._session_provider(provider, server)
    instance.on_turn_start(1, "first")
    attempts = test_sessions._lose_responses(monkeypatch, failures=1)
    instance.on_tool_result("terminal", {}, "first result", tool_call_id="c1")
    instance.sync_turn("first", "done")
    instance.on_turn_start(2, "second")
    instance.on_tool_result("terminal", {}, "second result", tool_call_id="c1")
    instance.sync_turn("second", "done")
    instance.shutdown()

    first, _, second_live, second = attempts[1:]
    assert first["messages"][1:3] == attempts[0]["messages"]
    assert second_live["messages"][1]["content"] == "second result"
    assert second_live["messages"][1]["id"] != attempts[0]["messages"][1]["id"]
    assert [m["content"] for m in second["messages"]] == ["second", "done"]
    assert not fake.retains


def _assert_one_pair_per_call(bodies, call_ids):
    unique = {m["id"]: m for body in bodies for m in body["messages"]}
    assert sorted(c["id"] for m in unique.values() for c in m.get("tool_calls", [])) == call_ids
    assert sorted(m["tool_call_id"] for m in unique.values() if m["role"] == "tool") == call_ids


def _assert_assistant_text(final, mixed):
    (assistant,) = [m for m in final if m.get("content") == "Checking."]
    assert [c["id"] for c in assistant.get("tool_calls", [])] == (["c3"] if mixed else [])
    assert final[-1]["content"] == "Done."


@pytest.mark.parametrize("scenario", [(False, False), (True, False), (False, True), (True, True)])
def test_lost_tool_reply_replays_the_original_messages(provider, server, monkeypatch, scenario):
    stored, mixed = scenario
    instance, fake = test_sessions._session_provider(provider, server)
    instance.on_turn_start(1, "hello")
    if mixed:
        instance.on_tool_result("terminal", {}, "confirmed", tool_call_id="c0")
    uncertain = ["c1", "c2"] if mixed else ["c1"]
    attempts = test_sessions._lose_responses(monkeypatch, stored=stored, failures=len(uncertain))
    for key in uncertain:
        instance.on_tool_result("terminal", {"url": f"https://example.org/{key}"}, f"live {key}", tool_call_id=key)
    call_ids = ["c0", "c1", "c2", "c3"] if mixed else ["c1"]
    instance.sync_turn("hello", "Done.", messages=_tool_transcript(call_ids))
    instance.shutdown()

    final = server.bodies[-1]["messages"]
    for attempt in attempts[: len(uncertain)]:
        for original in attempt["messages"]:
            assert final.count(original) == 1  # Including sanitized arguments, result and timestamp.
    _assert_one_pair_per_call(server.bodies, call_ids)
    _assert_assistant_text(final, mixed)
    assert not fake.retains
