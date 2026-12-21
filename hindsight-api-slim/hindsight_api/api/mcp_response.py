"""ASGI response handling for the MCP 1.x HTTP transport."""

import logging
from dataclasses import dataclass, field

from starlette.types import Message, Send

logger = logging.getLogger("hindsight_api.api.mcp")


@dataclass
class MCPResponse:
    """Forward one response per request, including its SSE frames and optional trailers."""

    send: Send
    bank_id: str | None
    request_path: str
    sse_messages_prefix: str | None
    started: bool = field(default=False, init=False)
    is_sse: bool = field(default=False, init=False)
    body_finished: bool = field(default=False, init=False)
    trailers_pending: bool = field(default=False, init=False)
    discarding: bool = field(default=False, init=False)

    async def __call__(self, message: Message) -> None:
        if self.discarding:
            return
        if message["type"] == "http.response.start":
            await self._start(message)
        elif self.body_finished:
            await self._after_body(message)
        elif message["type"] == "http.response.body":
            self.body_finished = self.started and not message.get("more_body", False)
            await self.send(self._rewrite_endpoint(message))
        else:
            await self.send(message)

    async def _start(self, message: Message) -> None:
        if self.started:
            await self._discard_duplicate(message)
            return
        self.started = True
        self.trailers_pending = message.get("trailers", False)
        self.is_sse = any(
            name.lower() == b"content-type" and value.partition(b";")[0].strip().lower() == b"text/event-stream"
            for name, value in message.get("headers", [])
        )
        await self.send(message)

    async def _discard_duplicate(self, message: Message) -> None:
        # FastMCP <4 pins MCP 1.x, which can try a 500 after ClosedResourceError
        # even though the 202 or SSE response already started. MCP 2.x handles it.
        self.discarding = True
        logger.warning(
            "Discarding duplicate ASGI http.response.start (status=%s, bank_id=%r, path=%r)",
            message.get("status"),
            self.bank_id,
            self.request_path,
        )
        if self.is_sse and not self.body_finished:
            await self.send({"type": "http.response.body", "body": b"", "more_body": False})
            self.body_finished = True
        await self._close_trailers()

    async def _close_trailers(self) -> None:
        if self.trailers_pending and self.body_finished:
            self.trailers_pending = False
            await self.send({"type": "http.response.trailers", "headers": []})

    async def _after_body(self, message: Message) -> None:
        if self.trailers_pending and message["type"] == "http.response.trailers":
            self.trailers_pending = message.get("more_trailers", False)
            await self.send(message)
            return
        self.discarding = True
        logger.warning(
            "Discarding unexpected ASGI %r after response completion (bank_id=%r, path=%r)",
            message["type"],
            self.bank_id,
            self.request_path,
        )
        await self._close_trailers()

    def _rewrite_endpoint(self, message: Message) -> Message:
        if not self.is_sse or not self.sse_messages_prefix:
            return message
        body = message.get("body", b"")
        if b"data: /messages" not in body:
            return message
        return {**message, "body": body.replace(b"data: /messages", f"data: {self.sse_messages_prefix}".encode())}
