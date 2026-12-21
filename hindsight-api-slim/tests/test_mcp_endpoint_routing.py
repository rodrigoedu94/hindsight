"""Integration test for MCP endpoint routing.

This test verifies that /mcp/ and /mcp/{bank_id}/ expose different tool sets,
and that URLs with or without trailing slashes both work (no 307 redirect).
"""

import json
from unittest.mock import patch

import httpx
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client


@pytest.mark.asyncio
async def test_mcp_endpoint_routing_integration(memory):
    """Test that multi-bank and single-bank endpoints expose different tools using StreamableHTTP.

    This is a regression test for issue #317 where /mcp/{bank_id}/ was incorrectly
    exposing all tools (including list_banks) and bank_id parameters.
    """
    from hindsight_api.api import create_app

    # Create app with MCP enabled
    app = create_app(memory, mcp_api_enabled=True, initialize_memory=False)

    # Use the app's lifespan context to properly initialize MCP servers
    async with app.router.lifespan_context(app):
        # Create an HTTPX client that routes to our ASGI app
        from httpx import ASGITransport

        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http_client:
            # Test 1: Multi-bank endpoint /mcp/
            async with streamable_http_client("http://test/mcp/", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    multi_result = await session.list_tools()

                    multi_tools = {t.name for t in multi_result.tools}

                    # Multi-bank should have all tools including bank management and mental models
                    assert "retain" in multi_tools
                    assert "recall" in multi_tools
                    assert "reflect" in multi_tools
                    assert "list_banks" in multi_tools, "Multi-bank should expose list_banks"
                    assert "create_bank" in multi_tools, "Multi-bank should expose create_bank"
                    assert "list_mental_models" in multi_tools, "Multi-bank should expose list_mental_models"
                    assert "create_mental_model" in multi_tools, "Multi-bank should expose create_mental_model"
                    assert "get_mental_model" in multi_tools, "Multi-bank should expose get_mental_model"
                    assert "update_mental_model" in multi_tools, "Multi-bank should expose update_mental_model"
                    assert "delete_mental_model" in multi_tools, "Multi-bank should expose delete_mental_model"
                    assert "refresh_mental_model" in multi_tools, "Multi-bank should expose refresh_mental_model"

                    # Multi-bank retain should have bank_id parameter
                    retain_tool = next((t for t in multi_result.tools if t.name == "retain"), None)
                    assert retain_tool is not None
                    multi_params = set(retain_tool.inputSchema.get("properties", {}).keys())
                    assert "bank_id" in multi_params, "Multi-bank retain should have bank_id parameter"

            # Test 2: Single-bank endpoint /mcp/test-bank/
            async with streamable_http_client("http://test/mcp/test-bank/", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    single_result = await session.list_tools()

                    single_tools = {t.name for t in single_result.tools}

                    # Single-bank should have scoped tools including mental models (no bank management)
                    assert "retain" in single_tools
                    assert "recall" in single_tools
                    assert "reflect" in single_tools
                    assert "list_mental_models" in single_tools, "Single-bank should expose list_mental_models"
                    assert "create_mental_model" in single_tools, "Single-bank should expose create_mental_model"
                    assert "list_banks" not in single_tools, "Single-bank should NOT expose list_banks"
                    assert "create_bank" not in single_tools, "Single-bank should NOT expose create_bank"

                    # Single-bank retain should NOT have bank_id parameter
                    retain_tool = next((t for t in single_result.tools if t.name == "retain"), None)
                    assert retain_tool is not None
                    single_params = set(retain_tool.inputSchema.get("properties", {}).keys())
                    assert "bank_id" not in single_params, "Single-bank retain should NOT have bank_id parameter"


@pytest.mark.asyncio
async def test_mcp_no_trailing_slash_works(memory):
    """Test that /mcp (no trailing slash) discovers tools without 307 redirect.

    Starlette's Mount class redirects /mcp to /mcp/ with a 307 Temporary Redirect.
    Many MCP clients don't follow POST redirects, causing 0 tools to be discovered.
    MCPMiddleware wraps the app directly (no Mount), so the redirect never happens.
    """
    from hindsight_api.api import create_app

    app = create_app(memory, mcp_api_enabled=True, initialize_memory=False)

    async with app.router.lifespan_context(app):
        from httpx import ASGITransport

        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http_client:
            # /mcp (no slash) should work the same as /mcp/
            async with streamable_http_client("http://test/mcp", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.list_tools()

                    tools = {t.name for t in result.tools}
                    assert len(tools) >= 11, f"Expected at least 11 tools from /mcp, got {len(tools)}: {tools}"
                    assert "retain" in tools
                    assert "recall" in tools
                    assert "list_banks" in tools

            # /mcp/my-bank (single-bank, no slash) should also work
            async with streamable_http_client("http://test/mcp/my-bank", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.list_tools()

                    tools = {t.name for t in result.tools}
                    assert "retain" in tools
                    assert "list_banks" not in tools, "Single-bank /mcp/my-bank should NOT expose list_banks"


@pytest.mark.asyncio
async def test_mcp_tool_execution_through_client(memory):
    """Test that tools can be called (not just discovered) through the MCP client.

    This verifies the full pipeline: HTTP → middleware → FastMCP → tool → engine → response.
    Previous tests only checked tool discovery (list_tools), not actual execution.
    """
    from httpx import ASGITransport

    from hindsight_api.api import create_app

    app = create_app(memory, mcp_api_enabled=True, initialize_memory=False)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http_client:
            async with streamable_http_client("http://test/mcp/", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()

                    # Execute list_banks tool
                    result = await session.call_tool("list_banks", arguments={})
                    assert result is not None
                    assert len(result.content) > 0
                    # The result text should be valid JSON with a "banks" key
                    import json

                    response_text = result.content[0].text
                    parsed = json.loads(response_text)
                    assert "banks" in parsed


@pytest.mark.asyncio
async def test_mcp_mental_model_validation_through_client(memory):
    """Test that input validation works through the real MCP transport.

    Verifies that invalid inputs return error messages without crashing,
    and that the engine is never called with invalid data.
    """
    from httpx import ASGITransport

    from hindsight_api.api import create_app

    app = create_app(memory, mcp_api_enabled=True, initialize_memory=False)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http_client:
            async with streamable_http_client("http://test/mcp/", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()

                    # Test: empty name should return validation error
                    import json

                    result = await session.call_tool(
                        "create_mental_model",
                        arguments={"name": "", "source_query": "test query"},
                    )
                    assert result is not None
                    parsed = json.loads(result.content[0].text)
                    assert "error" in parsed
                    assert "name cannot be empty" in parsed["error"]

                    # Test: max_tokens out of range should return validation error
                    result = await session.call_tool(
                        "create_mental_model",
                        arguments={"name": "Test", "source_query": "test query", "max_tokens": 0},
                    )
                    parsed = json.loads(result.content[0].text)
                    assert "error" in parsed
                    assert "max_tokens must be between 256 and 8192" in parsed["error"]


@pytest.mark.asyncio
async def test_mcp_bank_named_sse_routes_to_single_bank(memory):
    """Test that a bank named 'sse' routes to single-bank mode.

    Regression test: the old MCP_ENDPOINTS blocklist prevented banks named 'sse'
    or 'messages' from being accessed via path routing. They fell through to
    multi-bank mode instead.
    """
    from httpx import ASGITransport

    from hindsight_api.api import create_app

    app = create_app(memory, mcp_api_enabled=True, initialize_memory=False)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http_client:
            async with streamable_http_client("http://test/mcp/sse/", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.list_tools()
                    tools = {t.name for t in result.tools}

                    # Should be single-bank mode (no bank management tools)
                    assert "retain" in tools
                    assert "recall" in tools
                    assert "list_banks" not in tools, "Bank 'sse' should route to single-bank mode"
                    assert "create_bank" not in tools

                    # retain should NOT have bank_id parameter (single-bank mode)
                    retain_tool = next(t for t in result.tools if t.name == "retain")
                    params = set(retain_tool.inputSchema.get("properties", {}).keys())
                    assert "bank_id" not in params


@pytest.mark.asyncio
async def test_mcp_bank_named_messages_routes_to_single_bank(memory):
    """Test that a bank named 'messages' routes to single-bank mode.

    Same regression test as test_mcp_bank_named_sse_routes_to_single_bank but for 'messages'.
    """
    from httpx import ASGITransport

    from hindsight_api.api import create_app

    app = create_app(memory, mcp_api_enabled=True, initialize_memory=False)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http_client:
            async with streamable_http_client("http://test/mcp/messages/", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.list_tools()
                    tools = {t.name for t in result.tools}

                    assert "retain" in tools
                    assert "list_banks" not in tools, "Bank 'messages' should route to single-bank mode"


@pytest.mark.asyncio
async def test_mcp_tool_execution_with_different_mcp_and_tenant_tokens(memory):
    """Test that MCP tool calls work when MCP_AUTH_TOKEN and TENANT_API_KEY differ.

    Regression test for https://github.com/vectorize-io/hindsight/issues/627
    When both HINDSIGHT_API_MCP_AUTH_TOKEN and ApiKeyTenantExtension are configured
    with different values, tool calls should succeed because MCP transport auth
    already validated the token — the tenant extension should not re-validate.
    """
    from httpx import ASGITransport

    from hindsight_api.api import create_app
    from hindsight_api.extensions.builtin.tenant import ApiKeyTenantExtension

    mcp_token = "mcp-secret-token"
    tenant_key = "tenant-secret-key"

    # Configure ApiKeyTenantExtension with a different key than the MCP token
    tenant_ext = ApiKeyTenantExtension({"api_key": tenant_key})
    memory._tenant_extension = tenant_ext

    # Patch MCP_AUTH_TOKEN so the MCP middleware uses legacy auth
    with patch("hindsight_api.api.mcp.MCP_AUTH_TOKEN", mcp_token):
        app = create_app(memory, mcp_api_enabled=True, initialize_memory=False)

        async with app.router.lifespan_context(app):
            # Pass auth header via the httpx client (streamable_http_client doesn't accept headers)
            async with httpx.AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": f"Bearer {mcp_token}"},
            ) as http_client:
                async with streamable_http_client("http://test/mcp/", http_client=http_client) as (
                    read_stream,
                    write_stream,
                    _,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()

                        # list_tools should work
                        tools_result = await session.list_tools()
                        tool_names = {t.name for t in tools_result.tools}
                        assert "get_bank" in tool_names

                        # Tool execution should work (this was failing before the fix)
                        result = await session.call_tool("list_banks", arguments={})
                        assert result is not None
                        assert len(result.content) > 0
                        parsed = json.loads(result.content[0].text)
                        assert "banks" in parsed
                        assert "error" not in parsed, f"Tool call failed with: {parsed.get('error')}"


@pytest.mark.asyncio
async def test_mcp_rejects_wrong_mcp_token_even_if_matches_tenant_key(memory):
    """Test that an invalid MCP token is rejected even if it matches the tenant key.

    When MCP_AUTH_TOKEN is set, the MCP middleware should validate against that token,
    not the tenant API key.
    """
    from httpx import ASGITransport

    from hindsight_api.api import create_app
    from hindsight_api.extensions.builtin.tenant import ApiKeyTenantExtension

    mcp_token = "mcp-secret-token"
    tenant_key = "tenant-secret-key"

    tenant_ext = ApiKeyTenantExtension({"api_key": tenant_key})
    memory._tenant_extension = tenant_ext

    with patch("hindsight_api.api.mcp.MCP_AUTH_TOKEN", mcp_token):
        app = create_app(memory, mcp_api_enabled=True, initialize_memory=False)

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http_client:
                # Try connecting with the tenant key (wrong for MCP auth)
                response = await http_client.post(
                    "http://test/mcp/",
                    headers={
                        "Authorization": f"Bearer {tenant_key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                )
                assert response.status_code == 401


def _make_test_middleware(target_app):
    """Build an MCPMiddleware wired to a stub ASGI target_app with mocked memory."""
    from unittest.mock import AsyncMock, MagicMock

    from hindsight_api.api.mcp import MCPMiddleware

    fake_memory = MagicMock()
    fake_memory._tenant_extension.authenticate_mcp = AsyncMock(return_value=None)
    fake_memory.resolve_bank_alias = AsyncMock(side_effect=lambda bank_id, request_context=None: bank_id)
    return MCPMiddleware(app=AsyncMock(), memory=fake_memory, multi_bank_app=target_app, single_bank_app=target_app)


class _StrictASGISend:
    """Mirror uvicorn's ASGI HTTP send state machine for regression tests."""

    def __init__(self) -> None:
        self.sent_messages: list[dict] = []
        self._started = False
        self._completed = False

    def _validate_message_type(self, msg_type: str) -> None:
        if self._completed:
            raise RuntimeError(f"Unexpected ASGI message {msg_type!r} sent, after response already completed.")
        expected = "http.response.body" if self._started else "http.response.start"
        if msg_type != expected:
            raise RuntimeError(f"Expected ASGI message {expected!r}, but got {msg_type!r}.")

    async def __call__(self, message: dict) -> None:
        msg_type = message["type"]
        self._validate_message_type(msg_type)
        self._started = True
        if msg_type == "http.response.body" and not message.get("more_body", False):
            self._completed = True
        self.sent_messages.append(message)


@pytest.mark.asyncio
async def test_mcp_send_wrapper_discards_duplicate_response_after_completion(caplog):
    """Regression test for LIN-722 / HINDSIGHT-ORACLE-E.

    mcp 1.x sends 202 before writer.send and can attempt a second 500 response
    after ClosedResourceError. send_wrapper must discard the duplicate start and
    its body messages instead of forwarding them to uvicorn.
    """
    import logging
    from unittest.mock import AsyncMock

    async def target_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 202, "headers": []})
        await send({"type": "http.response.body", "body": b"data: /messages", "more_body": False})
        await send({"type": "http.response.start", "status": 500, "headers": []})
        await send({"type": "http.response.body", "body": b"Internal Server Error", "more_body": False})

    middleware = _make_test_middleware(target_app)
    strict_send = _StrictASGISend()
    scope = {"type": "http", "method": "POST", "path": "/mcp/test-bank/", "headers": []}
    with caplog.at_level(logging.WARNING, logger="hindsight_api.api.mcp"):
        await middleware(scope, AsyncMock(), strict_send)

    assert [m["type"] for m in strict_send.sent_messages] == ["http.response.start", "http.response.body"]
    assert strict_send.sent_messages[0]["status"] == 202
    assert strict_send.sent_messages[1]["body"] == b"data: /messages"
    assert any(
        "status=500" in r.getMessage()
        and "bank_id='test-bank'" in r.getMessage()
        and "path='/mcp/test-bank/'" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("send_initial_chunk", [True, False])
async def test_mcp_send_wrapper_discards_duplicate_start_before_streaming_completes(caplog, send_initial_chunk):
    """Duplicate http.response.start while first response is still open must be discarded."""
    import logging
    from unittest.mock import AsyncMock

    async def target_app(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream; charset=utf-8")],
            }
        )
        if send_initial_chunk:
            await send(
                {
                    "type": "http.response.body",
                    "body": b"event: endpoint\ndata: /messages\n\n",
                    "more_body": True,
                }
            )
        await send(
            {
                "type": "http.response.start",
                "status": 500,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": b"Internal Server Error", "more_body": False})

    middleware = _make_test_middleware(target_app)
    strict_send = _StrictASGISend()
    scope = {"type": "http", "method": "POST", "path": "/mcp/test-bank/", "headers": []}
    with caplog.at_level(logging.WARNING, logger="hindsight_api.api.mcp"):
        await middleware(scope, AsyncMock(), strict_send)

    expected_types = ["http.response.start", "http.response.body"] if send_initial_chunk else ["http.response.start"]
    assert [m["type"] for m in strict_send.sent_messages] == [*expected_types, "http.response.body"]
    assert strict_send.sent_messages[-1] == {"type": "http.response.body", "body": b"", "more_body": False}
    assert strict_send.sent_messages[0]["status"] == 200
    if send_initial_chunk:
        assert strict_send.sent_messages[1]["body"] == b"event: endpoint\ndata: /test-bank/messages\n\n"
        assert strict_send.sent_messages[1]["more_body"] is True
    assert any("status=500" in r.getMessage() and "bank_id='test-bank'" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_mcp_send_wrapper_preserves_sse_completion_and_discards_post_completion_messages(caplog):
    """Multi-chunk SSE finalizes via ASGI default more_body=False; stray messages after completion are dropped."""
    import logging
    from unittest.mock import AsyncMock

    async def target_app(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        await send({"type": "http.response.body", "body": b"data: /messages\n\n", "more_body": True})
        # Omitted more_body defaults to False per ASGI spec and completes the first response.
        await send({"type": "http.response.body", "body": b"data: /messages?done=1\n\n"})
        # Stray messages after completion (without a duplicate start) must be discarded.
        await send({"type": "http.response.body", "body": b"data: /messages?stray=1\n\n", "more_body": False})
        await send({"type": "http.response.body", "body": b"stray-2", "more_body": False})
        await send({"type": "http.response.trailers", "headers": []})

    middleware = _make_test_middleware(target_app)
    strict_send = _StrictASGISend()
    scope = {"type": "http", "method": "POST", "path": "/mcp/test-bank/", "headers": []}
    with caplog.at_level(logging.WARNING, logger="hindsight_api.api.mcp"):
        await middleware(scope, AsyncMock(), strict_send)

    assert [m["type"] for m in strict_send.sent_messages] == [
        "http.response.start",
        "http.response.body",
        "http.response.body",
    ]
    assert strict_send.sent_messages[1]["body"] == b"data: /test-bank/messages\n\n"
    assert strict_send.sent_messages[2]["body"] == b"data: /test-bank/messages?done=1\n\n"
    mcp_records = [r for r in caplog.records if r.name == "hindsight_api.api.mcp"]
    assert len(mcp_records) == 1
    warning_msg = mcp_records[0].getMessage()
    assert "'http.response.body'" in warning_msg
    assert "bank_id='test-bank'" in warning_msg
    assert "path='/mcp/test-bank/'" in warning_msg


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "headers", "expected_substrings"),
    [
        (
            "/mcp/",
            [(b"x-bank-id", b"forged\nbank")],
            (r"bank_id='forged\nbank'", "path='/mcp/'"),
        ),
        (
            "/mcp/injected\r\npath",
            [],
            (r"bank_id='injected\r\npath'", r"path='/mcp/injected\r\npath'"),
        ),
    ],
)
async def test_mcp_send_wrapper_escapes_control_chars_in_warning_logs(caplog, path, headers, expected_substrings):
    """Client-controlled bank_id and path must be escaped via %r to prevent log forging."""
    import logging
    from unittest.mock import AsyncMock

    async def target_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 202, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})
        await send({"type": "http.response.start", "status": 500, "headers": []})
        await send({"type": "http.response.body", "body": b"err", "more_body": False})

    middleware = _make_test_middleware(target_app)
    strict_send = _StrictASGISend()
    scope = {"type": "http", "method": "POST", "path": path, "headers": headers}
    with caplog.at_level(logging.WARNING, logger="hindsight_api.api.mcp"):
        await middleware(scope, AsyncMock(), strict_send)

    mcp_records = [r for r in caplog.records if r.name == "hindsight_api.api.mcp"]
    assert len(mcp_records) == 1
    warning_msg = mcp_records[0].getMessage()
    assert "\n" not in warning_msg
    assert "\r" not in warning_msg
    for expected in expected_substrings:
        assert expected in warning_msg


@pytest.mark.asyncio
async def test_mcp_send_wrapper_preserves_announced_trailers():
    from unittest.mock import AsyncMock

    messages = [
        {"type": "http.response.start", "status": 200, "headers": [], "trailers": True},
        {"type": "http.response.body", "body": b"response"},
        {"type": "http.response.trailers", "headers": [(b"checksum", b"abc")], "more_trailers": True},
        {"type": "http.response.trailers", "headers": [(b"sent", b"yes")]},
    ]

    async def target_app(scope, receive, send):
        for message in messages:
            await send(message)
        await send({"type": "http.response.body", "body": b"stray"})

    send = AsyncMock()
    middleware = _make_test_middleware(target_app)
    scope = {"type": "http", "method": "POST", "path": "/mcp/test-bank/", "headers": []}
    await middleware(scope, AsyncMock(), send)
    assert [call.args[0] for call in send.await_args_list] == messages


@pytest.mark.asyncio
async def test_mcp_send_wrapper_closes_announced_sse_trailers_on_duplicate_start():
    from unittest.mock import AsyncMock

    start = {
        "type": "http.response.start",
        "status": 200,
        "headers": [(b"content-type", b"text/event-stream")],
        "trailers": True,
    }

    async def target_app(scope, receive, send):
        await send(start)
        await send({"type": "http.response.start", "status": 500})
        await send({"type": "http.response.body", "body": b"internal error"})

    send = AsyncMock()
    middleware = _make_test_middleware(target_app)
    scope = {"type": "http", "method": "POST", "path": "/mcp/test-bank/", "headers": []}
    await middleware(scope, AsyncMock(), send)
    assert [call.args[0] for call in send.await_args_list] == [
        start,
        {"type": "http.response.body", "body": b"", "more_body": False},
        {"type": "http.response.trailers", "headers": []},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("partial_trailers", [False, True])
async def test_mcp_send_wrapper_closes_pending_trailers_after_stray_body(partial_trailers):
    from unittest.mock import AsyncMock

    messages = [
        {"type": "http.response.start", "status": 200, "headers": [], "trailers": True},
        {"type": "http.response.body", "body": b"response"},
    ]
    if partial_trailers:
        messages.append({"type": "http.response.trailers", "headers": [(b"sent", b"yes")], "more_trailers": True})

    async def target_app(scope, receive, send):
        for message in messages:
            await send(message)
        await send({"type": "http.response.body", "body": b"unexpected"})
        await send({"type": "http.response.trailers", "headers": [(b"late", b"value")]})
        await send({"type": "http.response.body", "body": b"extra"})

    send = AsyncMock()
    middleware = _make_test_middleware(target_app)
    scope = {"type": "http", "method": "POST", "path": "/mcp/test-bank/", "headers": []}
    await middleware(scope, AsyncMock(), send)
    assert [call.args[0] for call in send.await_args_list] == [
        *messages,
        {"type": "http.response.trailers", "headers": []},
    ]
