"""Session saves must preserve custom speaker labels starting with the first append."""

import json

import pytest
import test_sessions

server = test_sessions.server


def _provider(provider, server, **config):
    return provider(
        {
            "sessions_api": True,
            "api_url": server.url,
            "bank_id": "team",
            "retain_user_prefix": "Alice",
            "retain_assistant_prefix": "Atlas",
            **config,
        }
    )


@pytest.mark.parametrize("live", [False, True])
def test_session_labels_are_present_on_first_delivery(provider, server, live):
    instance, fake = _provider(provider, server, thoughts=live)
    instance.on_turn_start(1, "Tea.")
    instance.sync_turn("Tea.", "Done.")
    instance.shutdown()

    first = server.bodies[0]["messages"][0]
    user, assistant = server.bodies[-1]["messages"]
    assert first["id"] == user["id"]
    assert first["content"] == user["content"] == "Alice: Tea."
    assert assistant["content"] == "Atlas: Done."
    assert not fake.retains


def test_labels_leave_live_tools_and_empty_assistant_messages_alone(provider, server):
    instance, _ = _provider(provider, server, thoughts=True)
    instance.on_turn_start(1, "Read.")
    instance.on_tool_result("terminal", {}, "ok", tool_call_id="live")
    messages = test_sessions._transcript({"role": "user", "content": "Read."})
    instance.sync_turn("Read.", "Done.", messages=messages)
    instance.shutdown()

    _, live, final = server.bodies
    assert [m["content"] for m in live["messages"]] == ["", "ok"]
    user, call, result, answer = final["messages"]
    assert user["content"] == "Alice: Read."
    assert call["content"] == ""
    assert json.loads(call["tool_calls"][0]["function"]["arguments"]) == {"url": "https://a.example"}
    assert result["content"] == "page text"
    assert answer["content"] == "Atlas: Done."


def test_session_labels_keep_bot_attribution_and_multipart_content(provider, server):
    instance, _ = _provider(provider, server, thoughts=True)
    author = {"name": "CI Agent", "is_bot": True}
    instance.on_turn_start(1, "Build.", turn_author=author)
    parts = [{"type": "image_url", "image_url": {}}, {"type": "text", "text": "OK"}, {"type": "text", "text": "More"}]
    messages = [{"role": "user", "content": "Build."}, {"role": "assistant", "content": parts}]
    instance.sync_turn("Build.", "OK", messages=messages, turn_author=author)
    instance.shutdown()

    prompt, final = server.bodies
    assert prompt["messages"][0]["content"] == final["messages"][0]["content"] == "CI Agent: Build."
    assert final["messages"][1]["content"] == [parts[0], {"type": "text", "text": "Atlas: OK"}, parts[2]]
    assert parts[1]["text"] == "OK"


def test_only_custom_labels_are_added_and_retries_keep_them_once(provider, server, monkeypatch):
    instance, _ = _provider(provider, server, retain_assistant_prefix="Assistant")
    attempts = test_sessions._lose_responses(monkeypatch, stored=True, failures=1)
    instance.sync_turn("Tea.", "Done.")
    instance.shutdown()
    assert attempts[0] == attempts[1]
    assert [m["content"] for m in attempts[0]["messages"]] == ["Alice: Tea.", "Done."]


def test_thoughts_only_session_does_not_apply_retain_labels(provider, server):
    instance, fake = _provider(provider, server, thoughts=True, auto_retain=False)
    instance.on_turn_start(1, "Tea.")
    instance.sync_turn("Tea.", "Done.")
    instance.shutdown()
    prompt, final = server.bodies
    assert prompt["session"]["document"] is False
    assert prompt["messages"][0]["content"] == "Tea."
    assert [m["content"] for m in final["messages"]] == ["Tea.", "Done."]
    assert not fake.retains
