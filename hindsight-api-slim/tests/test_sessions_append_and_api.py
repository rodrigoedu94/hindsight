"""Sessions: feature flag, append protocol, turn metadata, HTTP validation, and MCP tools."""

import json
import uuid
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import httpx
import pytest

from hindsight_api.engine.sessions.models import SessionAppendRequest, SessionMessage
from tests.session_regression_helpers import complete_stub_retain, use_queue
from tests.session_test_helpers import (
    _bank,
    _column,
    _env,
    _lines,
    _record_retains,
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


def test_sessions_are_on_by_default(monkeypatch):
    from hindsight_api.config import HindsightConfig

    monkeypatch.delenv("HINDSIGHT_API_ENABLE_SESSIONS")
    assert HindsightConfig.from_env().enable_sessions is True


async def test_sessions_turned_off_routes_answer_404_and_mcp_tools_refuse(memory, monkeypatch):
    from hindsight_api.api import create_app
    from hindsight_api.config import clear_config_cache
    from hindsight_api.mcp_tools import MCPToolsConfig, _list_sessions, _ToolError

    monkeypatch.setenv("HINDSIGHT_API_ENABLE_SESSIONS", "false")
    clear_config_cache()
    transport = httpx.ASGITransport(app=create_app(memory, initialize_memory=False))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await c.get(f"/v1/default/banks/{_bank()}/sessions")
        assert r.status_code == 404 and "not enabled" in r.json()["detail"]
        assert (await c.get("/v1/version")).json()["features"]["sessions"] is False
    with pytest.raises(_ToolError, match="not enabled"):
        await _list_sessions(memory, MCPToolsConfig(bank_id_resolver=_bank), _bank(), None, None, None, 10)


async def test_a_first_append_that_loses_a_deadlock_creating_its_bank_is_retried(memory, request_context, monkeypatch):
    """A session's first append creates the bank; that transaction can lose a deadlock to another bank's
    index DDL (#5830) and is redone whole instead of answering 500."""
    use_queue(memory, monkeypatch)
    import asyncpg

    real = memory._ensure_bank_exists
    calls = 0

    async def deadlock_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise asyncpg.exceptions.DeadlockDetectedError("deadlock detected")
        return await real(*args, **kwargs)

    monkeypatch.setattr(memory, "_ensure_bank_exists", deadlock_once)
    bank = _bank()
    await memory.sessions.append(
        bank, "s1", _req({"id": "a", "role": "user", "text": "hi"}), request_context=request_context
    )
    assert calls == 2
    assert await _turns(memory, bank, "s1", request_context) == [("user", "hi")]


async def test_openai_style_messages_are_stored_as_typed_turns_and_a_turn_end_counts_once(
    memory, api_client, monkeypatch
):
    """A client sends the messages it keeps as they are: content parts, tool calls with their arguments
    as a JSON string, tool messages, extra keys it does not know about. Each is one turn, read back
    typed by its role; the tool's output is kept."""
    use_queue(memory, monkeypatch)
    bank = _bank()
    url = f"/v1/default/banks/{bank}/sessions/s1"
    body = {
        "messages": [
            {
                "id": "m1",
                "role": "user",
                "content": [{"type": "text", "text": "Fix the rounding of half cents"}],
                "name": "dan",
            },
            {
                "id": "m2",
                "role": "assistant",
                "content": "Looking at it.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": '{"command": "ls"}'},
                    },
                    {"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": "not json"}},
                ],
            },
            {"id": "m3", "role": "tool", "tool_call_id": "c1", "content": "pay.py"},
        ],
        "turn_end": True,
    }
    assert (await api_client.post(url, json=body)).status_code == 200
    turns = (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1/turns")).json()
    at = [t.pop("at") for t in turns["items"]]
    assert len(set(at)) == 1 and not turns["more"]
    assert turns["items"] == [
        {"seq": 1, "id": "m1", "role": "user", "content": "Fix the rounding of half cents"},
        {
            "seq": 2,
            "id": "m2",
            "role": "assistant",
            "content": "Looking at it.",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "ls"}'}},
                {"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": "not json"}},
            ],
            "model_call": None,
        },
        {"seq": 3, "id": "m3", "role": "tool", "content": "pay.py", "tool_call_id": "c1", "is_error": False},
    ]
    # Retried whole, then a turn end alone: nothing new happened, so it is the same turn end.
    await api_client.post(url, json=body)
    await api_client.post(url, json={"turn_end": True})
    assert await _column(memory, bank, "s1", "turns_since_save") == 1
    assert await _column(memory, bank, "s1", "last_turn_end") == "m3"
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).json()["message_count"] == 3
    # A new message, then its turn end: a second turn.
    await api_client.post(
        url, json={"messages": [{"id": "m4", "role": "assistant", "content": "Done."}], "turn_end": True}
    )
    assert await _column(memory, bank, "s1", "turns_since_save") == 2


async def test_a_message_carrying_a_nul_is_stored_without_it(memory, request_context):
    """jsonb rejects U+0000: a message with one used to fail the whole append (a 500)."""
    bank = _bank()
    s = memory.sessions
    await s.append(
        bank,
        "s1",
        _req(
            {"id": "u", "role": "user", "text": "bin\x00ary"},
            {"id": "r", "role": "tool", "kind": "tool_result", "call_id": "x", "text": "bin\x00ary"},
            thoughts=True,
        ),
        request_context=request_context,
    )
    assert await _turns(memory, bank, "s1", request_context) == [("user", "binary"), ("tool", "binary")]


async def test_the_files_the_client_sends_are_kept_and_shown(memory, request_context, api_client):
    """Names and line counts only, never code; the latest list replaces the last."""
    bank, s = _bank(), memory.sessions
    files = [{"path": "pay/rounding.py", "added": 3, "removed": 1}]
    await s.append(
        bank,
        "s1",
        _req({"kind": "state", "data": {"files": files}}, thoughts=True, document=False),
        request_context=request_context,
    )
    detail = (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).json()
    assert detail["files"] == files
    await s.append(
        bank,
        "s1",
        _req({"kind": "state", "data": {"files": [{"path": "pay/other.py", "added": 1}]}}),
        request_context=request_context,
    )
    detail = await s.get(bank, "s1", request_context=request_context)
    assert [(f.path, f.added, f.removed) for f in detail.files] == [("pay/other.py", 1, 0)]
    # A session that is not watched keeps no files.
    await s.append(
        bank, "s2", _req({"kind": "state", "data": {"files": files}}, document=False), request_context=request_context
    )
    assert (await s.get(bank, "s2", request_context=request_context)).files == []


@pytest.mark.parametrize(
    ("query", "expected"),
    [("2147483648", ["order-#2147483648"]), ("#2147483648", ["order-#2147483648"]), ("9" * 4301, [])],
    ids=["overflow", "hash", "long"],
)
async def test_large_numbers_still_search_session_ids(api_client, query, expected):
    base = f"/v1/default/banks/{_bank()}/sessions"
    message = _req({"id": "1", "role": "user", "text": "hi"}, document=False)
    session = quote("order-#2147483648")
    created = await api_client.post(f"{base}/{session}", json=message.model_dump(mode="json"))
    assert created.status_code == 200
    response = await api_client.get(base, params={"q": query})
    assert response.status_code == 200
    assert [row["session_id"] for row in response.json()["items"]] == expected


async def test_delete_removes_the_session(memory, request_context, api_client):
    bank = _bank()
    await memory.sessions.append(
        bank, "s1", _req({"id": "1", "role": "user", "text": "hi"}), request_context=request_context
    )
    r = await api_client.delete(f"/v1/default/banks/{bank}/sessions/s1")
    assert r.status_code == 200
    assert (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).status_code == 404
    # Its turns went with it: a new session under the same id starts empty.
    await memory.sessions.append(
        bank, "s1", _req({"id": "2", "role": "user", "text": "again"}), request_context=request_context
    )
    assert await _turns(memory, bank, "s1", request_context) == [("user", "again")]
    assert (await api_client.delete(f"/v1/default/banks/{bank}/sessions/s1")).status_code == 200
    assert (await api_client.delete(f"/v1/default/banks/{bank}/sessions/s1")).status_code == 404


async def test_every_session_endpoint_is_validated_and_a_tag_scoped_caller_is_refused(memory, api_client, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from hindsight_api.engine.search.tags import TagGroupLeaf
    from hindsight_api.extensions import ValidationResult

    seen: list[str] = []

    async def record(ctx):
        seen.append(str(ctx.operation))
        return ValidationResult.accept()

    validator = MagicMock()
    validator.validate_bank_read = AsyncMock(side_effect=record)
    validator.validate_bank_write = AsyncMock(side_effect=record)
    validator.validate_create_bank = AsyncMock(return_value=ValidationResult.accept())
    validator.resolve_tag_scope = AsyncMock(return_value=None)
    validator.resolve_write_tag_scope = AsyncMock(return_value=None)
    monkeypatch.setattr(memory, "_operation_validator", validator)

    async def no_retain(bank_id, contents, **kwargs):
        return await complete_stub_retain(memory, bank_id, contents, kwargs["operation_id"])

    monkeypatch.setattr(memory, "submit_async_retain", no_retain)
    base = f"/v1/default/banks/{_bank()}/sessions"
    assert (
        await api_client.post(f"{base}/s1", json={"messages": [{"id": "1", "role": "user", "content": "hi"}]})
    ).status_code == 200
    assert (await api_client.get(base)).status_code == 200
    assert (await api_client.get(f"{base}/s1")).status_code == 200
    assert (await api_client.get(f"{base}/s1/turns")).status_code == 200
    assert (await api_client.get(f"{base}/search", params={"q": "hi"})).status_code == 200
    assert (await api_client.patch(f"{base}/s1", json={"thoughts": True})).status_code == 200
    assert seen == [
        "append_session",
        "list_sessions",
        "get_session",
        "get_session",
        "search_sessions",
        "update_session",
    ]
    # A caller confined to some tags would see the whole bank through the watcher's notes.
    validator.resolve_tag_scope = AsyncMock(return_value=[TagGroupLeaf(tags=["user:dan"], match="any_strict")])
    refused = await api_client.post(f"{base}/s1", json={"messages": [{"id": "2", "role": "user", "content": "x"}]})
    assert refused.status_code == 403 and "tag-scoped caller" in refused.json()["detail"]
    assert (await api_client.get(f"{base}/s1")).status_code == 403


async def test_flags_come_from_the_bank_and_change_with_patch(memory, request_context, monkeypatch, api_client):
    use_queue(memory, monkeypatch)
    submitted = _record_retains(memory, monkeypatch)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "first", _req({"id": "0", "role": "user", "text": "make the bank"}), request_context=request_context
    )
    _env(monkeypatch, "HINDSIGHT_API_SESSION_IDLE_MS", "0")
    r = await api_client.patch(
        f"/v1/default/banks/{bank}/config", json={"updates": {"session_document": False, "session_thoughts": True}}
    )
    assert r.status_code == 200
    await s.append(bank, "s1", _req({"id": "1", "role": "user", "text": "hello"}), request_context=request_context)
    summary = (await api_client.get(f"/v1/default/banks/{bank}/sessions/s1")).json()
    flags = ("document", "thoughts", "drop_saved_turns", "index_tool_output")
    assert [summary["settings"][f] for f in flags] == [False, True, False, True]
    # An existing session keeps the flags it was created with.
    assert (await s.get(bank, "first", request_context=request_context)).settings.document
    # PATCH changes only what it names; turning `document` on saves the turns kept so far.
    r = await api_client.patch(f"/v1/default/banks/{bank}/sessions/s1", json={"document": True, "thoughts": False})
    assert r.status_code == 200 and [r.json()["settings"][f] for f in flags] == [True, False, False, True]
    assert len(submitted) == 1 and _lines(submitted[0]["contents"][0])[1:] == [("user", "hello")]
    # The options an append carries change the flags too.
    await s.append(bank, "s1", _req(index_tool_output=False), request_context=request_context)
    assert not (await s.get(bank, "s1", request_context=request_context)).settings.index_tool_output
    assert (
        await api_client.patch(f"/v1/default/banks/{bank}/sessions/nope", json={"thoughts": True})
    ).status_code == 404


@pytest.mark.parametrize("multi_bank", [True, False])
async def test_mcp_session_tools_list_search_and_read_within_hatchery_limits(memory, request_context, multi_bank):
    from fastmcp import FastMCP

    from hindsight_api.api.mcp import _get_mcp_tools
    from hindsight_api.mcp_tools import MCPToolsConfig, register_mcp_tools

    bank, s = _bank(), memory.sessions
    long_output = "x" * 40_000
    await s.append(
        bank,
        "s1",
        _req(
            {"id": "1", "role": "user", "text": "Why is the deploy slow?"},
            {"id": "2", "role": "tool", "kind": "tool_result", "call_id": "c", "text": long_output},
            {"id": "3", "role": "assistant", "text": "The deploy waits on the cache warmup."},
        ),
        request_context=request_context,
    )
    mcp = FastMCP("test")
    register_mcp_tools(
        mcp,
        memory,
        MCPToolsConfig(
            bank_id_resolver=lambda: bank,
            include_bank_id_param=multi_bank,
            tools={"list_sessions", "search_sessions", "get_session"},
        ),
    )
    tools = _get_mcp_tools(mcp)
    assert set(tools) == {"list_sessions", "search_sessions", "get_session"}
    assert ("bank_id" in tools["get_session"].parameters["properties"]) is multi_bank

    async def use_tool(name: str, **args) -> dict:
        result = await tools[name].fn(**args)
        return json.loads(result) if multi_bank else result

    listed = await use_tool("list_sessions", limit=500)
    assert [x["session_id"] for x in listed["sessions"]] == ["s1"] and listed["next_cursor"] is None
    found = await use_tool("search_sessions", query="deploy warmup", role="assistant")
    assert [(h["session_id"], h["seq"]) for h in found["hits"]] == [("s1", 3)]
    read = await use_tool("get_session", session_id="s1", limit=500)
    assert [t["seq"] for t in read["turns"]] == [1, 2, 3] and not read["more"] and read["truncated"]
    # The long output is cut to the budget left; the turn after it still gets its minimum share.
    assert read["turns"][1]["truncated"] and len(read["turns"][1]["content"]) < 32768
    assert read["turns"][2]["content"] == "The deploy waits on the cache warmup."
    assert "not found" in (await use_tool("get_session", session_id="nope"))["error"]
    # A bad date or cursor is the caller's mistake, named in the error, never silently ignored.
    bad_date = await use_tool("list_sessions", start_date="last tuesday")
    assert bad_date["error"].startswith("start_date: Invalid timestamp format 'last tuesday'")
    bad_end = await use_tool("search_sessions", query="deploy", end_date="2026-13-45")
    assert bad_end["error"].startswith("end_date: Invalid timestamp format")
    bad_cursor = await use_tool("list_sessions", cursor="page-2")
    assert bad_cursor["error"] == "cursor: 'page-2' is not a cursor; pass the next_cursor of the previous page"


async def test_a_turn_keeps_the_time_the_client_says_it_was_said(memory, request_context):
    """A tool call and its output sent in one append would both be stamped on arrival, and the tool
    would show as taking no time; with the client's clock each keeps its own. Never in the future."""
    bank, s = _bank(), memory.sessions
    said = datetime.now(timezone.utc) - timedelta(minutes=5)
    later = datetime.now(timezone.utc) + timedelta(days=1)
    await s.append(
        bank,
        "s1",
        SessionAppendRequest(
            messages=[
                SessionMessage(id="1", role="user", content="list files", timestamp=said),
                SessionMessage(id="2", role="assistant", content="done", timestamp=later),
                SessionMessage(id="3", role="assistant", content="no clock"),
            ]
        ),
        request_context=request_context,
    )
    page = await s.read_turns(bank, "s1", request_context=request_context)
    first, future, plain = page.items
    assert abs((first.at - said).total_seconds()) < 0.001
    assert future.at < later and abs((future.at - plain.at).total_seconds()) < 5


async def test_a_turn_is_open_until_its_turn_end(memory, request_context):
    bank, s = _bank(), memory.sessions
    await s.append(bank, "s1", _req({"id": "1", "role": "user", "text": "fix it"}), request_context=request_context)
    assert (await s.get(bank, "s1", request_context=request_context)).turn_open
    await s.append(bank, "s1", _req({"kind": "turn_end"}), request_context=request_context)
    assert not (await s.get(bank, "s1", request_context=request_context)).turn_open
    await s.append(bank, "s1", _req({"id": "2", "role": "user", "text": "and this"}), request_context=request_context)
    assert (await s.get(bank, "s1", request_context=request_context)).turn_open


async def test_an_assistant_turn_keeps_the_model_call_that_wrote_it(memory, request_context):
    """Token usage comes with the message, as the client's transcript records it; it is kept, not summed."""
    from hindsight_api.engine.sessions.models import ModelCall

    bank, s = _bank(), memory.sessions
    call = ModelCall(id="msg_1", model="m", input_tokens=4, output_tokens=120, cache_read_tokens=900)
    await s.append(
        bank,
        "s1",
        SessionAppendRequest(
            messages=[
                SessionMessage(id="1", role="user", content="hi"),
                SessionMessage(id="2", role="assistant", content="hello", model_call=call),
            ]
        ),
        request_context=request_context,
    )
    page = await s.read_turns(bank, "s1", request_context=request_context)
    assert page.items[1].model_call == call and not hasattr(page.items[0], "model_call")


async def test_a_session_cannot_be_named_search_since_that_path_is_the_search_route(memory, api_client):
    url = f"/v1/default/banks/{_bank()}/sessions/search"
    r = await api_client.post(url, json={"messages": [{"id": "a", "role": "user", "content": "hi"}]})
    assert r.status_code == 400 and "reserved" in r.json()["detail"]


async def test_an_append_sent_again_stores_nothing_twice_and_leaves_the_watcher_state_alone(memory, request_context):
    """A retry after a lost response: the turn store finds the messages by id. The session row is
    written on every append; its watcher state only when it changed."""
    bank = f"retry-{uuid.uuid4().hex[:8]}"
    s = memory.sessions
    batch = _req({"id": "a", "role": "user", "text": "hi"}, {"id": "b", "role": "assistant", "text": "hello"})
    await s.append(bank, "s1", batch, request_context=request_context)
    state = await _column(memory, bank, "s1", "watch_state")
    await s.append(bank, "s1", batch, request_context=request_context)
    assert await _turns(memory, bank, "s1", request_context) == [("user", "hi"), ("assistant", "hello")]
    assert (await s.get(bank, "s1", request_context=request_context)).message_count == 2
    assert await _column(memory, bank, "s1", "watch_state") == state
