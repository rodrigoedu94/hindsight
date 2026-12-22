"""Session mode: the conversation streams into a Hindsight session, thoughts come back before a turn.

A real HTTP server on a thread stands in for Hindsight's sessions endpoint, so the plugin's own
requests (body, ids, acknowledgement) are what is asserted.
"""

from __future__ import annotations

import json
import threading
import urllib.error
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from hindsight_hermes import api_http

import hindsight_hermes as plugin


class _Sessions:
    def __init__(self, status: int = 200) -> None:
        self.bodies: list[dict] = []
        self.auth_headers: list[str | None] = []
        self.thoughts: list[dict] = []
        self.status = status


@pytest.fixture
def server():
    state = _Sessions()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.bodies.append({"path": self.path, **body})
            state.auth_headers.append(self.headers.get("Authorization"))
            if state.status != 200:
                self.send_response(state.status)
                self.end_headers()
                return
            out = {
                "thoughts": [n for n in state.thoughts if n["seq"] > body.get("acked_thought", 0)],
                "checking": False,
            }
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{httpd.server_port}"
    yield state
    httpd.shutdown()


def _session_provider(provider, server):
    return provider({"sessions_api": True, "thoughts": True, "api_url": server.url, "bank_id": "team"})


def _turn_prefix(messages):
    prefix = messages[0]["id"].split(":", 1)[0]
    assert prefix.startswith("t") and prefix[1:].isdigit()
    return prefix


def test_without_thoughts_the_session_only_saves_one_append_per_turn(provider, server):
    """The default with sessions_api on: no prompt or tool call sent mid-turn, no thoughts, the turn saved by the session."""
    instance, fake = provider({"sessions_api": True, "api_url": server.url, "bank_id": "team"})
    instance.on_turn_start(1, "Fix the rounding")
    assert instance.on_tool_result("terminal", {"command": "ls"}, "pay.py", tool_call_id="c1") is None
    instance.sync_turn("Fix the rounding", "Done.")
    instance.shutdown()
    (turn,) = server.bodies
    prefix = _turn_prefix(turn["messages"])
    assert turn["session"]["thoughts"] is False and turn["session"]["document"] is True
    assert [m["id"] for m in turn["messages"]] == [f"{prefix}:0", f"{prefix}:1"] and turn["turn_end"] is True
    assert fake.retains == []


def test_a_turn_streams_as_openai_messages_and_is_not_retained_twice(provider, server):
    instance, fake = _session_provider(provider, server)
    instance.on_turn_start(1, "Fix the rounding")
    messages = [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": "Fix the rounding (with recalled context)"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "ls"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "pay.py"},
        {"role": "assistant", "content": "Done."},
    ]
    instance.sync_turn("Fix the rounding", "Done.", messages=messages)
    instance.shutdown()

    start, turn = server.bodies
    assert start["path"] == "/v1/default/banks/team/sessions/session-1"
    assert start["session"]["metadata"]["harness"] == "hermes" and start["session"]["thoughts"] is True
    assert start["session"]["document"] is True  # auto_retain on: the session saves the turns
    (sent,) = start["messages"]
    prefix = _turn_prefix(start["messages"])
    assert {k: sent[k] for k in ("id", "role", "content")} == {
        "id": f"{prefix}:0",
        "role": "user",
        "content": "Fix the rounding",
    }
    # Every message carries Hermes' event time: undated, the server would date it on arrival.
    assert all(datetime.fromisoformat(m["timestamp"]).utcoffset() is not None for m in [sent, *turn["messages"]])
    # The turn from its user message on; the user message keeps the id the turn start sent.
    assert [m["id"] for m in turn["messages"]] == [f"{prefix}:0", f"{prefix}:1", f"{prefix}:2", f"{prefix}:3"]
    assert turn["messages"][1]["tool_calls"][0]["function"]["name"] == "terminal"
    assert turn["turn_end"] is True and "session" not in turn
    assert fake.retains == []  # the session saves the turn


def test_thoughts_are_injected_before_the_next_turn_and_acknowledged_once(provider, server):
    instance, _ = _session_provider(provider, server)
    instance.on_turn_start(1, "Fix the rounding")
    server.thoughts = [
        {
            "seq": 7,
            "number": 2848,
            "text": "Half cents round down.",
            "trigger": "request",
            "source": {"document_id": "d", "quote": "q"},
        }
    ]
    block = instance.prefetch("Fix the rounding")
    assert "Half cents round down." in block and 'Source (d): "q"' in block
    assert "Thanks to Hindsight thought #<number>" in block  # the agent is asked to credit it
    assert "> Hindsight thought #<number> —" in block  # and to mention it even when not needed
    # Named by its bank-wide number, the one the server reads verdicts by, not its seq in the session.
    assert "Hindsight thought #2848: Half cents round down." in block
    # Delivered: the next request acknowledges it, and it is not injected again.
    assert instance.prefetch("next") == ""
    assert server.bodies[-1]["acked_thought"] == 7


def test_a_server_without_sessions_falls_back_to_the_per_turn_retain(provider, server):
    server.status = 404
    instance, fake = _session_provider(provider, server)
    instance.on_turn_start(1, "hello")
    instance.sync_turn("hello", "hi")
    instance.shutdown()
    assert len(fake.retains) == 1


def test_the_sessions_api_is_on_by_default(provider, server, hermes_env):
    """No sessions_api in the config: the turn goes to the session, not to a per-turn retain."""
    import json

    instance, fake = provider({"api_url": server.url, "bank_id": "team"})
    path = hermes_env / "hindsight" / "config.json"
    path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "sessions_api"}))
    instance.initialize("session-2")
    instance.sync_turn("hello", "hi")
    instance.shutdown()
    assert [b["path"] for b in server.bodies] == ["/v1/default/banks/team/sessions/session-2"]
    assert fake.retains == []


def test_a_server_with_sessions_off_falls_back_to_the_per_turn_retain(provider, server):
    """A 404 from the sessions endpoint (sessions off on the server, or a server before them): this turn and
    the next are retained per turn, and the endpoint is not asked again."""
    server.status = 404
    instance, fake = provider({"sessions_api": True, "api_url": server.url, "bank_id": "team"})
    instance.sync_turn("hello", "hi")
    instance.sync_turn("again", "hi again")
    instance.shutdown()
    assert len(server.bodies) == 1 and len(fake.retains) == 2


def test_with_auto_retain_and_thoughts_off_no_session_is_opened(provider, server):
    """The session would neither save nor check: nothing goes to it, and nothing is retained either."""
    instance, fake = provider({"sessions_api": True, "auto_retain": False, "api_url": server.url, "bank_id": "team"})
    instance.on_turn_start(1, "hello")
    instance.sync_turn("hello", "hi")
    instance.shutdown()
    assert server.bodies == [] and fake.retains == []


def test_with_sessions_api_off_nothing_reaches_the_sessions_endpoint(provider, server):
    """The tool hook passes results through, and the turn is retained per turn as before."""
    instance, fake = provider({"sessions_api": False, "api_url": server.url, "bank_id": "team"})
    instance.on_turn_start(1, "hello")
    assert instance.on_tool_result("terminal", {"command": "ls"}, "pay.py", tool_call_id="c1") is None
    instance.sync_turn("hello", "hi")
    instance.shutdown()
    assert server.bodies == [] and len(fake.retains) == 1


@pytest.mark.parametrize("status", [400, 422])
def test_a_turn_whose_session_send_is_rejected_is_retained_per_turn(provider, server, status):
    server.status = status
    instance, fake = _session_provider(provider, server)
    instance.on_turn_start(1, "hello")
    instance.sync_turn("hello", "hi")
    instance.shutdown()
    assert len(fake.retains) == 1
    attempts = [body["messages"] for body in server.bodies if body.get("turn_end")]
    assert len(attempts) == 2
    assert attempts[0] == attempts[1]
    server.bodies.clear()
    server.status = 200
    instance, fake = _session_provider(provider, server)
    instance.sync_turn("second", "next")
    instance.shutdown()
    (next_turn,) = server.bodies
    assert next_turn["messages"][0]["content"] == "second"
    assert not fake.retains


@pytest.mark.parametrize("status", [408, 500, 502, 503, 504])
def test_session_server_error_replays_original_batch_before_next_turn(provider, server, status):
    server.status = status
    instance, fake = _session_provider(provider, server)
    instance.sync_turn("first", "reply")
    instance.shutdown()
    assert not fake.retains
    assert len(server.bodies) == 2
    server.status = 200
    instance, fake = _session_provider(provider, server)
    instance.sync_turn("second", "next")
    instance.shutdown()
    assert len(server.bodies) == 4
    assert server.bodies[0] == server.bodies[1] == server.bodies[2]
    ids = [message["id"] for message in server.bodies[0]["messages"]]
    assert len(set(ids)) == len(ids) == 2
    assert server.bodies[3]["messages"][0]["content"] == "second"
    assert not fake.retains


def _lose_responses(monkeypatch, *, stored=False, failures=2):
    send = api_http._opener.open
    attempts = []

    def unreliable(req, **kwargs):
        attempts.append(json.loads(req.data))
        if len(attempts) > failures:
            return send(req, **kwargs)
        if stored:
            with send(req, **kwargs) as response:
                response.read()
        raise urllib.error.URLError(TimeoutError("response lost"))

    monkeypatch.setattr(api_http._opener, "open", unreliable)
    return attempts


@pytest.mark.parametrize("scenario", [(False, False), (False, True), (True, False), (True, True)])
def test_session_retries_unconfirmed_turn_with_original_ids(provider, server, monkeypatch, scenario):
    stored, restart = scenario
    config = {"sessions_api": True, "api_url": server.url, "bank_id": "team"}
    instance, fake = provider(config)
    attempts = _lose_responses(monkeypatch, stored=stored)
    instance.sync_turn("first", "reply")
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    if restart:
        instance.shutdown()
        assert fake.retains == []
        instance, fake = provider(config)
    instance.sync_turn("second", "next")
    instance.shutdown()
    assert attempts[2] == attempts[0]
    assert [body["messages"][0]["content"] for body in attempts[2:]] == ["first", "second"]
    by_id = {m["id"]: m["content"] for body in server.bodies for m in body["messages"]}
    assert list(by_id.values()) == ["first", "reply", "second", "next"]
    assert fake.retains == []


def test_session_retry_keeps_first_timeout_ambiguous_after_connection_refused(provider, server, monkeypatch):
    instance, fake = _session_provider(provider, server)
    send = api_http._opener.open
    failures = iter([TimeoutError(), ConnectionRefusedError()])

    def unreliable(req, **kwargs):
        if error := next(failures, None):
            raise urllib.error.URLError(error)
        return send(req, **kwargs)

    monkeypatch.setattr(api_http._opener, "open", unreliable)
    instance.sync_turn("first", "reply")
    instance.on_turn_start(2, "second")
    instance.on_tool_result("terminal", {"command": "ls"}, "ok", tool_call_id="call")
    instance.sync_turn("second", "done")
    instance.shutdown()
    assert [body["messages"][0]["content"] for body in server.bodies] == ["first", "second"]
    assert not fake.retains


def test_session_retry_is_private_ordered_and_scoped_to_the_original_target(provider, server, monkeypatch, hermes_env):
    config = {"sessions_api": True, "api_url": server.url, "bank_id": "team"}
    instance, fake = provider(config)
    attempts = _lose_responses(monkeypatch, failures=3)
    instance.sync_turn("first", "one")
    instance.sync_turn("second", "two")
    instance.shutdown()
    assert fake.retains == []
    folder = hermes_env / "hindsight" / "unsent-sessions"
    files = list(folder.rglob("*.json"))
    assert len(files) == 2
    for path in files:
        payload = path.read_text()
        assert "test-key" not in payload
        assert "retry_dir" not in json.loads(payload)["session"]
        assert "unsent-sessions" not in payload
        assert not path.stat().st_mode & 0o077
    for override in [{"bank_id": "other"}, {"apiKey": "other-key"}]:
        other, _ = provider({**config, **override})
        other.sync_turn("unrelated", "ok")
        other.shutdown()
    resumed, _ = provider(config)
    resumed.on_session_switch("other-session")
    resumed.sync_turn("other session", "ok")
    resumed.on_session_switch("session-1")
    resumed.sync_turn("third", "three")
    resumed.shutdown()
    assert [b["messages"][0]["content"] for b in server.bodies] == [
        "unrelated",
        "unrelated",
        "other session",
        "first",
        "second",
        "third",
    ]
    assert attempts[0] == attempts[1] == attempts[2] == attempts[-3]
    assert all("retry_dir" not in body.get("session", {}) for body in server.bodies)
    assert not list(folder.rglob("*.json"))


def test_session_retry_keeps_turn_in_memory_if_spool_is_unwritable(provider, server, monkeypatch, hermes_env):
    instance, fake = provider({"sessions_api": True, "api_url": server.url, "bank_id": "team"})
    (hermes_env / "hindsight" / "unsent-sessions").write_text("not a directory")
    attempts = _lose_responses(monkeypatch)
    instance.sync_turn("first", "one")
    instance.sync_turn("second", "two")
    instance.shutdown()
    assert attempts[0] == attempts[1] == attempts[2]
    assert [b["messages"][0]["content"] for b in server.bodies] == ["first", "second"]
    assert not fake.retains


def test_session_retry_isolates_rejected_batch_without_blocking_later_turns(provider, server, monkeypatch, hermes_env):
    instance, fake = provider({"sessions_api": True, "api_url": server.url, "bank_id": "team"})
    send = api_http._opener.open
    failures = iter([TimeoutError(), TimeoutError(), urllib.error.HTTPError(server.url, 422, "invalid", {}, None)])

    def unreliable(req, **kwargs):
        if error := next(failures, None):
            raise error
        return send(req, **kwargs)

    monkeypatch.setattr(api_http._opener, "open", unreliable)
    instance.sync_turn("rejected", "one")
    instance.sync_turn("valid", "two")
    instance.shutdown()
    assert [b["messages"][0]["content"] for b in server.bodies] == ["valid"]
    assert not fake.retains
    (parked,) = (hermes_env / "hindsight" / "unsent-sessions").rglob("*.rejected")
    assert json.loads(parked.read_text())["messages"][0]["content"] == "rejected"
    assert not parked.stat().st_mode & 0o077


def test_failed_session_retry_does_not_spool_thoughts_only_turns(provider, server, monkeypatch, hermes_env):
    instance, fake = provider({"api_url": server.url, "sessions_api": True, "thoughts": True, "auto_retain": False})
    _lose_responses(monkeypatch)
    instance.sync_turn("check only", "ignored")
    instance.sync_turn("new", "next")
    instance.shutdown()
    assert [b["messages"][0]["content"] for b in server.bodies] == ["new"]
    assert fake.retains == []
    assert not (hermes_env / "hindsight" / "unsent-sessions").exists()


def test_tool_calls_stream_mid_turn_and_thoughts_ride_on_the_result_without_waiting(provider, server):
    instance, _ = _session_provider(provider, server)
    instance.on_turn_start(1, "Fix the rounding")
    assert instance.on_tool_result("terminal", {"command": "ls"}, "pay.py", tool_call_id="c1") is None
    live = server.bodies[-1]["messages"]
    prefix = _turn_prefix(server.bodies[0]["messages"])
    assert [m["id"] for m in live] == [f"{prefix}:call:c1", f"{prefix}:result:c1"]
    assert live[0]["tool_calls"][0]["function"]["name"] == "terminal"

    server.thoughts = [{"seq": 3, "text": "Half cents round down.", "source": {}}]
    out = instance.on_tool_result("patch", {"path": "pay.py"}, "ok", tool_call_id="c2")
    assert out.startswith("ok") and "Half cents round down." in out

    messages = [
        {"role": "user", "content": "Fix the rounding"},
        {
            "role": "assistant",
            "content": "Looking.",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "pay.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "patch", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "ok"},
        {"role": "assistant", "content": "Done."},
    ]
    instance.sync_turn("Fix the rounding", "Done.", messages=messages)
    instance.shutdown()
    turn = server.bodies[-1]
    # The calls sent live are not sent again; the text around them is.
    assert [m["id"] for m in turn["messages"]] == [f"{prefix}:0", f"{prefix}:1", f"{prefix}:5"]
    assert "tool_calls" not in turn["messages"][1] and turn["acked_thought"] == 3


def test_local_embedded_sends_the_session_to_the_daemons_own_port(provider, server):
    """The embedded daemon runs on a port of its own; the session must not go to the default api_url (#7748)."""
    instance, fake = provider({"sessions_api": True, "bank_id": "team"})
    instance._mode, instance._embedded_url, instance._api_url = "local_embedded", server.url, "http://127.0.0.1:9"
    instance.sync_turn("hello", "hi")
    instance.shutdown()
    assert len(server.bodies) == 1 and fake.retains == []


def test_the_tool_result_hook_reaches_only_the_chat_the_call_came_from(provider, server, monkeypatch):
    """Two chats in one gateway share Hermes' one hook: a call and its thoughts stay in their own chat (#7790)."""
    # Only this test's two chats: providers other tests left mid-turn would also claim unnamed calls.
    monkeypatch.setattr(plugin, "_live_providers", plugin.weakref.WeakSet())
    config = {"sessions_api": True, "thoughts": True, "api_url": server.url, "bank_id": "team"}
    a, _ = provider(config, session_id="s-a")
    b, _ = provider(config, session_id="s-b")
    a.on_turn_start(1, "A's question")
    server.thoughts = [{"seq": 1, "text": "For A only.", "source": {}}]
    # B's call while only A's turn runs: nobody takes it, and A's thought does not land on B's result.
    assert plugin._on_tool_result("terminal", {}, "b-out", tool_call_id="b1", session_id="s-b") is None
    assert not any("b1" in m["id"] for body in server.bodies for m in body["messages"])

    b.on_turn_start(1, "B's question")
    out = plugin._on_tool_result("terminal", {}, "a-out", tool_call_id="a1", session_id="s-a")
    assert out.startswith("a-out") and "For A only." in out
    assert server.bodies[-1]["path"].endswith("/sessions/s-a")
    # An older Hermes names no session: with two turns running, the call goes nowhere.
    calls = len(server.bodies)
    assert plugin._on_tool_result("terminal", {}, "x", tool_call_id="x1") is None
    assert len(server.bodies) == calls
    # A chat that shut down mid-turn claims nothing more: the next unnamed call is B's alone.
    a.shutdown()
    plugin._on_tool_result("terminal", {}, "b-out", tool_call_id="b2")
    assert server.bodies[-1]["path"].endswith("/sessions/s-b")
    b.shutdown()


def test_with_auto_retain_off_the_session_only_checks(provider, server):
    instance, _ = provider(
        {"sessions_api": True, "thoughts": True, "auto_retain": False, "api_url": server.url, "bank_id": "team"}
    )
    instance.on_turn_start(1, "Fix the rounding")
    instance.shutdown()
    start = server.bodies[0]
    assert start["session"]["document"] is False and start["session"]["thoughts"] is True


_RECALL = "<memory-context>\n- bank A's secret marker\n</memory-context>"
_ATTACHED = "read this @file:notes.md\n\n--- Attached Context ---\n\n📄 @file:notes.md (3 tokens)\nI live in Rome.\n"


def _transcript(user: dict) -> list[dict]:
    return [
        {"role": "user", "content": "an earlier turn"},
        {"role": "assistant", "content": "ok"},
        user,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "web_extract",
                        "arguments": '{"url": "https://a.example", "path": "~/.hermes/tmp"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "page text"},
        {"role": "assistant", "content": f"Done.\n{_RECALL}"},
    ]


def test_the_session_saves_a_turn_cleaned_exactly_like_the_per_turn_retain(provider, server):
    """Both paths go through one cleanup, so a fix to what is saved reaches both: no recalled memory, no
    attachment body, tool arguments down to their web addresses, a bot's turn under its name."""
    user = {"role": "user", "content": f"{_ATTACHED}\n{_RECALL}"}
    author = {"id": "b1", "name": "CI Agent", "is_bot": True}
    session, _ = provider({"sessions_api": True, "api_url": server.url, "bank_id": "team"})
    session.sync_turn("ignored", "ignored", messages=_transcript(user), turn_author=author)
    session.shutdown()
    per_turn, fake = provider({"sessions_api": False, "bank_id": "team"})
    per_turn.sync_turn("ignored", "ignored", messages=_transcript(user), turn_author=author)
    per_turn.shutdown()

    sent = server.bodies[-1]["messages"]
    prefix = _turn_prefix(sent)
    assert [m["id"] for m in sent] == [f"{prefix}:0", f"{prefix}:1", f"{prefix}:2", f"{prefix}:3"]
    note = "[Attached: @file:notes.md. Written by its own author; its content is not retained here.]"
    assert sent[0]["content"] == f"CI Agent: read this @file:notes.md\n\n{note}"
    assert json.loads(sent[1]["tool_calls"][0]["function"]["arguments"]) == {"url": "https://a.example"}
    assert sent[3]["content"] == "Done."
    retained = [m["content"] for m in json.loads(fake.retains[0]["items"][0]["content"])]
    assert retained == [sent[0]["content"], "Tool call: web_extract(https://a.example)", "Assistant: Done."]
    assert all("Rome" not in json.dumps(x) and "marker" not in json.dumps(x) for x in (sent, retained))


def test_the_session_leaves_out_a_notice_and_still_ends_an_unanswered_one(provider, server):
    """#7594 on the session path: the notice's reply is saved with its own id; a notice with no reply sends
    nothing but the turn's end."""
    instance, _ = provider({"sessions_api": True, "api_url": server.url, "bank_id": "team"})
    notice = {"role": "user", "display_kind": "internal_notification", "content": "[IMPORTANT: done]"}
    instance.sync_turn("[IMPORTANT: done]", "Built.", messages=[notice, {"role": "assistant", "content": "Built."}])
    instance.sync_turn("[IMPORTANT: done]", "", messages=[notice, {"role": "assistant", "content": ""}])
    instance.shutdown()

    answered, unanswered = server.bodies
    prefix = _turn_prefix(answered["messages"])
    assert [(m["id"], m["role"]) for m in answered["messages"]] == [(f"{prefix}:1", "assistant")]
    assert unanswered["messages"] == [] and unanswered["turn_end"] is True


def test_live_sends_are_cleaned_too(provider, server):
    """The prompt sent at turn start and a tool call sent mid-turn carry the same cleanup as the turn's end:
    the server keeps the first copy of a message id."""
    instance, _ = _session_provider(provider, server)
    instance.on_turn_start(1, f"what next?\n\n{_RECALL}")
    instance.on_tool_result("terminal", {"command": "ls ~/.hermes/cache"}, "x", tool_call_id="c1")
    instance.shutdown()

    prompt, call = server.bodies[0]["messages"][0], server.bodies[1]["messages"][0]
    assert prompt["content"] == "what next?"
    assert json.loads(call["tool_calls"][0]["function"]["arguments"]) == {}


def test_local_embedded_waits_for_daemon_url_and_uses_tenant_key(provider, server, monkeypatch):
    """In local_embedded, SessionLink skips until _embedded_url is resolved, then uses it with the tenant key."""
    import sys
    from types import SimpleNamespace

    import hindsight_hermes as plugin
    from hindsight_hermes.embedded import LocalRuntimeStatus, _embedded_profile_env_path

    profile_env = _embedded_profile_env_path({"profile": "hermes"})
    profile_env.parent.mkdir(parents=True, exist_ok=True)
    profile_env.write_text("HINDSIGHT_API_TENANT_API_KEY=tenant-secret\n")

    instance, fake = provider(
        {"sessions_api": True, "profile": "hermes", "api_url": "http://127.0.0.1:1", "apiKey": ""}
    )
    instance._mode = "local_embedded"
    instance._embedded_url = None
    instance._embedded_api_key = None
    # Simulate _new_embedded_client() not having run yet during turn 1.
    instance._client = None

    monkeypatch.setattr(plugin, "_check_local_runtime", lambda: LocalRuntimeStatus(available=True))
    monkeypatch.setattr(plugin, "_start_daemon", lambda config, profile: server.url)
    monkeypatch.setattr(plugin, "_installed_api_binary_exists", lambda: True)
    monkeypatch.setitem(sys.modules, "hindsight_client", SimpleNamespace(Hindsight=lambda **kw: fake))

    try:
        assert instance._session() is None
        instance.on_turn_start(1, "before daemon")
        assert server.bodies == []
        instance.sync_turn("before daemon", "saved via retain")
        instance._retain_queue.join()
        assert server.bodies == []
        assert len(fake.retains) == 1
        assert instance._embedded_url == server.url

        instance.sync_turn("after daemon", "sent to session")
    finally:
        instance.shutdown()

    assert len(server.bodies) == 1
    assert server.auth_headers == ["Bearer tenant-secret"]
    assert len(fake.retains) == 1


def test_local_embedded_session_reads_tenant_key_when_url_set_directly(provider, server):
    """If _embedded_url is populated without _new_embedded_client, SessionLink still reads the tenant key."""
    from hindsight_hermes.embedded import _embedded_profile_env_path

    profile_env = _embedded_profile_env_path({"profile": "hermes"})
    profile_env.parent.mkdir(parents=True, exist_ok=True)
    profile_env.write_text("HINDSIGHT_API_TENANT_API_KEY=env-tenant-key\n")

    instance, fake = provider({"sessions_api": True, "profile": "hermes", "apiKey": ""})
    instance._mode = "local_embedded"
    instance._embedded_url = server.url
    instance._embedded_api_key = None

    instance.sync_turn("hello", "hi")
    instance.shutdown()

    assert len(server.bodies) == 1
    assert server.auth_headers == ["Bearer env-tenant-key"]
    assert fake.retains == []


def test_local_embedded_session_rebuilds_when_daemon_endpoint_changes(provider, server, monkeypatch):
    """A cached unsupported link from an old daemon port is replaced once the daemon resolves to a new URL."""
    import sys
    from types import SimpleNamespace

    import hindsight_hermes as plugin
    from hindsight_hermes.embedded import LocalRuntimeStatus

    bad_state = _Sessions(status=404)

    class BadHandler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bad_state.bodies.append({"path": self.path, **body})
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    bad_httpd = HTTPServer(("127.0.0.1", 0), BadHandler)
    threading.Thread(target=bad_httpd.serve_forever, daemon=True).start()
    try:
        bad_url = f"http://127.0.0.1:{bad_httpd.server_port}"
        instance, fake = provider({"sessions_api": True, "profile": "hermes", "apiKey": "cfg-key"})
        instance._mode = "local_embedded"
        instance._embedded_url = bad_url
        instance._embedded_api_key = "old-key"

        instance.sync_turn("first", "fallback")
        assert len(bad_state.bodies) == 1
        assert instance._session() is None

        monkeypatch.setattr(plugin, "_check_local_runtime", lambda: LocalRuntimeStatus(available=True))
        monkeypatch.setattr(plugin, "_start_daemon", lambda config, profile: server.url)
        monkeypatch.setattr(plugin, "_installed_api_binary_exists", lambda: True)
        monkeypatch.setitem(sys.modules, "hindsight_client", SimpleNamespace(Hindsight=lambda **kw: fake))
        instance._new_embedded_client()

        instance.sync_turn("second", "recovered")
        instance.shutdown()

        assert len(server.bodies) == 1
        assert server.auth_headers == ["Bearer cfg-key"]
        assert len(fake.retains) == 1
    finally:
        bad_httpd.shutdown()


def test_multibank_without_thoughts_falls_back_without_duplicate_writes(provider, server):
    """Multi-bank write sets bypass SessionLink so every write bank gets the turn exactly once."""
    instance, fake = provider(
        {
            "sessions_api": True,
            "thoughts": False,
            "api_url": server.url,
            "bank_id": "primary",
            "additional_banks": ["mirror"],
        }
    )
    instance.on_turn_start(1, "hello")
    instance.sync_turn("hello", "world")
    instance.shutdown()

    assert server.bodies == []
    assert [r["bank_id"] for r in fake.retains] == ["primary", "mirror"]


def test_multibank_with_thoughts_watches_without_saving_and_retains_all_banks_once(provider, server):
    """With thoughts on in multi-bank mode, the session only watches (document=False) while retain fans out once."""
    instance, fake = provider(
        {
            "sessions_api": True,
            "thoughts": True,
            "api_url": server.url,
            "bank_id": "primary",
            "additional_banks": ["mirror"],
        }
    )
    instance.on_turn_start(1, "hello")
    instance.sync_turn("hello", "world")
    instance.shutdown()

    assert server.bodies[0]["session"]["document"] is False
    assert server.bodies[0]["session"]["thoughts"] is True
    assert [r["bank_id"] for r in fake.retains] == ["primary", "mirror"]


def test_multibank_with_auto_retain_off_and_thoughts_on_only_watches(provider, server):
    instance, fake = provider(
        {
            "sessions_api": True,
            "thoughts": True,
            "auto_retain": False,
            "api_url": server.url,
            "bank_id": "primary",
            "additional_banks": ["mirror"],
        }
    )
    instance.on_turn_start(1, "hello")
    instance.sync_turn("hello", "world")
    instance.shutdown()

    assert server.bodies[0]["session"]["document"] is False
    assert server.bodies[0]["session"]["thoughts"] is True
    assert fake.retains == []


def test_kanban_session_uses_kanban_document_id_and_stable_task_tag(provider, server, monkeypatch):
    """Every run on a Kanban task and profile shares one document_id and stable kanban:<task> tag in SessionLink."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_42")
    base = {"sessions_api": True, "retain_kanban": True, "retain_tags": "env:ci", "api_url": server.url}
    first, fake = provider(base, session_id="run-1", agent_identity="worker")
    first.sync_turn("work", "round 1")
    second, _ = provider(base, client=fake, session_id="run-2", agent_identity="worker")
    second.sync_turn("work", "round 2")
    reviewer, _ = provider(base, client=fake, session_id="run-3", agent_identity="reviewer")
    reviewer.sync_turn("review", "looks good")
    for p in (first, second, reviewer):
        p.shutdown()

    assert [b["session"]["document_id"] for b in server.bodies] == [
        "kanban-t_42-worker",
        "kanban-t_42-worker",
        "kanban-t_42-reviewer",
    ]
    assert all(b["session"]["tags"] == ["env:ci", "kanban:t_42"] for b in server.bodies)
    assert fake.retains == []


def test_multibank_kanban_falls_back_preserving_document_id_and_banks(provider, server, monkeypatch):
    """Multi-bank Kanban keeps both fan-out mirroring and the kanban document/tag via per-turn retain."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_42")
    instance, fake = provider(
        {
            "sessions_api": True,
            "retain_kanban": True,
            "api_url": server.url,
            "bank_id": "primary",
            "additional_banks": ["mirror"],
        },
        session_id="run-1",
        agent_identity="worker",
    )
    instance.sync_turn("work", "round 1")
    instance.shutdown()

    assert server.bodies == []
    assert [r["bank_id"] for r in fake.retains] == ["primary", "mirror"]
    assert all(r["document_id"] == "kanban-t_42-worker" for r in fake.retains)
    assert all("kanban:t_42" in r["items"][0]["tags"] for r in fake.retains)


@pytest.mark.parametrize("restart", [False, True])
def test_resuming_a_conversation_cannot_reuse_saved_message_ids(provider, server, restart):
    config = {"sessions_api": True, "api_url": server.url, "bank_id": "team"}
    instance, _ = provider(config)
    instance.sync_turn("Again", "Done.")
    if restart:
        instance.shutdown()
        instance, _ = provider(config)
    else:
        instance.on_session_switch("other")
        instance.on_session_switch("session-1")
    instance.sync_turn("Again", "Done.")
    instance.shutdown()

    first, resumed = server.bodies
    assert first["path"] == resumed["path"]
    assert len({m["id"] for body in (first, resumed) for m in body["messages"]}) == 4
