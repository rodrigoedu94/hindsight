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


def test_bot_multimodal_user_content_keeps_prefix_markers_and_media_unmodified(provider, server):
    import copy

    instance, fake = _provider(provider, server, thoughts=True)
    author = {"id": "b1", "name": "CI Agent", "is_bot": True}
    recall = "<memory-context>\n- secret recall marker\n</memory-context>"
    attached = "Check build @file:log.md\n\n--- Attached Context ---\n\n📄 @file:log.md (3 tokens)\nprivate body\n"
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    audio = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
    user_parts = [
        {"type": "text", "text": recall},
        image,
        audio,
        {"type": "text", "text": "   "},
        {"type": "text", "text": attached},
        {"type": "text", "text": "Second note"},
    ]
    messages = [{"role": "user", "content": user_parts}, {"role": "assistant", "content": "OK"}]
    snapshot = copy.deepcopy(messages)

    instance.on_turn_start(1, user_parts, turn_author=author)
    instance.sync_turn("ignored", "OK", messages=messages, turn_author=author)
    instance.shutdown()

    note = "[Attached: @file:log.md. Written by its own author; its content is not retained here.]"
    expected_user = [
        {"type": "text", "text": ""},
        image,
        audio,
        {"type": "text", "text": "   "},
        {"type": "text", "text": f"CI Agent: Check build @file:log.md\n\n{note}"},
        {"type": "text", "text": "Second note"},
    ]
    prompt, final = server.bodies
    assert prompt["messages"][0]["content"] == final["messages"][0]["content"] == expected_user
    assert final["messages"][1]["content"] == "Atlas: OK"
    assert messages == snapshot
    assert not fake.retains


def test_bot_multimodal_user_content_does_not_duplicate_prefix_on_prelabelled_or_retry(provider, server, monkeypatch):
    instance, _ = _provider(provider, server, thoughts=True)
    author = {"name": "CI Agent", "is_bot": True}
    parts = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        {"type": "text", "text": "CI Agent: Already labelled"},
        {"type": "text", "text": "Follow-up"},
    ]
    messages = [{"role": "user", "content": parts}, {"role": "assistant", "content": "OK"}]

    instance.on_turn_start(1, parts, turn_author=author)
    attempts = test_sessions._lose_responses(monkeypatch, stored=True, failures=1)
    instance.sync_turn("ignored", "OK", messages=messages, turn_author=author)
    instance.shutdown()

    assert len(attempts) == 2 and attempts[0]["turn_end"] is True and attempts[1]["turn_end"] is True
    assert attempts[0]["messages"][0]["content"] == attempts[1]["messages"][0]["content"] == parts
    assert server.bodies[0]["messages"][0]["content"] == parts

    unlabelled = [
        {"role": "user", "content": [{"type": "text", "text": "Build."}]},
        {"role": "assistant", "content": "OK"},
    ]
    first_pass = instance._session_batch(unlabelled, "CI Agent")
    second_pass = instance._session_batch(first_pass, "CI Agent")
    assert first_pass[0]["content"] == second_pass[0]["content"] == [{"type": "text", "text": "CI Agent: Build."}]
    assert unlabelled[0]["content"] == [{"type": "text", "text": "Build."}]


def test_bot_multimodal_user_content_retry_keeps_single_prefix(provider, server, monkeypatch):
    instance, _ = _provider(provider, server, thoughts=True)
    author = {"name": "CI Agent", "is_bot": True}
    parts = [
        {"type": "file", "file": {"file_data": "QUJD"}},
        {"type": "text", "text": "Build."},
    ]
    messages = [{"role": "user", "content": parts}, {"role": "assistant", "content": "OK"}]
    attempts = test_sessions._lose_responses(monkeypatch, stored=True, failures=1)
    instance.sync_turn("ignored", "OK", messages=messages, turn_author=author)
    instance.shutdown()

    expected = [parts[0], {"type": "text", "text": "CI Agent: Build."}]
    assert len(attempts) == 2 and attempts[0]["turn_end"] is True and attempts[1]["turn_end"] is True
    assert attempts[0]["messages"][0]["content"] == attempts[1]["messages"][0]["content"] == expected
    assert parts[1]["text"] == "Build."


def test_bot_named_user_keeps_prefix_on_multimodal_user_content(provider, server):
    instance, _ = _provider(provider, server, thoughts=True)
    author = {"name": "User", "is_bot": True}
    parts = [{"type": "image_url", "image_url": {}}, {"type": "text", "text": "Build."}]
    instance.sync_turn("ignored", "OK", messages=[{"role": "user", "content": parts}], turn_author=author)
    instance.shutdown()

    sent = server.bodies[0]["messages"][0]["content"]
    assert sent == [parts[0], {"type": "text", "text": "User: Build."}]
    assert parts[1]["text"] == "Build."


def test_bot_multimodal_thoughts_only_and_multibank_keep_existing_mode_semantics(provider, server):
    author = {"id": "b1", "name": "CI Agent", "is_bot": True}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    parts = [image, {"type": "text", "text": "Build."}]
    messages = [{"role": "user", "content": parts}, {"role": "assistant", "content": "Done."}]

    thoughts_only, fake_only = _provider(provider, server, thoughts=True, auto_retain=False)
    thoughts_only.sync_turn("ignored", "Done.", messages=messages, turn_author=author)
    thoughts_only.shutdown()
    assert server.bodies[0]["session"]["document"] is False
    assert server.bodies[0]["messages"][0]["content"] == [image, {"type": "text", "text": "CI Agent: Build."}]
    assert server.bodies[0]["messages"][1]["content"] == "Done."
    assert not fake_only.retains

    server.bodies.clear()
    multibank, fake_mb = _provider(provider, server, thoughts=True, bank_id="primary", additional_banks=["mirror"])
    multibank.sync_turn("ignored", "Done.", messages=messages, turn_author=author)
    multibank.shutdown()
    assert server.bodies[0]["session"]["document"] is False
    assert server.bodies[0]["messages"][0]["content"] == [image, {"type": "text", "text": "CI Agent: Build."}]
    assert server.bodies[0]["messages"][1]["content"] == "Done."
    assert [call["bank_id"] for call in fake_mb.retains] == ["primary", "mirror"]
    for call in fake_mb.retains:
        raw = call["items"][0]["content"]
        assert "base64" not in raw and "QUJD" not in raw
        assert json.loads(raw) == [
            {"role": "CI Agent", "content": "CI Agent: Build.", "timestamp": json.loads(raw)[0]["timestamp"]},
            {"role": "assistant", "content": "Atlas: Done.", "timestamp": json.loads(raw)[1]["timestamp"]},
        ]


def test_label_speakers_does_not_mutate_input_events():
    from hindsight_hermes.session_labels import label_speakers

    original = [
        {"role": "user", "content": "Tea."},
        {"role": "assistant", "content": [{"type": "image_url", "image_url": {}}, {"type": "text", "text": "OK"}]},
    ]
    labeled = label_speakers(original, "Alice", "Atlas")
    assert labeled[0]["content"] == "Alice: Tea."
    assert labeled[1]["content"][1]["text"] == "Atlas: OK"
    assert original[0]["content"] == "Tea."
    assert original[1]["content"][1]["text"] == "OK"


def test_bot_multimodal_without_real_text_skips_turn_without_retaining_binary(provider, server):
    instance, fake = _provider(provider, server, thoughts=True)
    author = {"name": "CI Agent", "is_bot": True}
    parts = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        {"type": "text", "text": "   "},
        {"type": "text", "text": "<memory-context>\n- secret\n</memory-context>"},
    ]
    instance.sync_turn("ignored", "OK", messages=[{"role": "user", "content": parts}], turn_author=author)
    instance.shutdown()

    assert server.bodies[0]["messages"] == [] and server.bodies[0]["turn_end"] is True
    assert not fake.retains
