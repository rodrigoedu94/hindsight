"""Hermes' conversation as a live Hindsight session (``POST .../sessions/{id}``).

Hermes hands its memory provider the turn as OpenAI-style messages, which is the format the
session API takes, so the messages go through as they are, each with an id the provider derives
from the turn. Hindsight then saves each turn into memory (no per-turn retain from this side) and,
with the live session on, writes thoughts back when memory records a decision the turn goes against.
The provider hands those thoughts to the agent with the context it injects before each turn.

Plain request/response over stdlib HTTP: it runs on Hermes' sync worker threads, and works against
any server version (an older one answers 404 and the provider falls back to its per-turn retain).
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, Field

from . import api_http
from .session_retry import SessionRetries, delivery_refused

logger = logging.getLogger(__name__)


@dataclass
class SessionThought:
    seq: int
    text: str
    # The bank-wide number the server matches the agent's verdict line by (seq only counts within the
    # session, so naming a thought by it credited the wrong thought or none). 0 from a server before numbers.
    number: int = 0
    quote: str = ""
    document_id: str = ""


@dataclass
class AppendResult:
    supported: bool
    thoughts: list[SessionThought] = field(default_factory=list)
    checking: bool = False


class SessionOptions(BaseModel):
    """How the session is set up (the API's ``session`` field), sent until the first append succeeds."""

    document_id: str
    # The server's names: ``thoughts`` turns the watcher on, ``document`` saves the turns into memory.
    # This sent ``live`` / ``retain`` before, which the server never knew: no Hermes session got a
    # thought, and ``auto_retain: false`` still saved every turn.
    thoughts: bool = False
    document: bool = True
    # Local to Hermes. Never include the retry path in the API payload or its on-disk replay.
    retry_dir: Path | None = Field(default=None, exclude=True, repr=False)
    metadata: dict[str, str] = {}
    context: str | None = None
    strategy: str | None = None
    tags: list[str] | None = None
    observation_scopes: str | list[list[str]] | None = None


class _AppendBody(BaseModel):
    # OpenAI-style messages, passed through as Hermes built them.
    messages: list[dict[str, Any]]
    acked_thought: int
    turn_end: bool | None = None
    session: SessionOptions | None = None


class _ThoughtSource(BaseModel):
    quote: str = ""
    document_id: str = ""


class _Thought(BaseModel):
    seq: int
    number: int = 0  # absent on a server before bank-wide thought numbers
    text: str = ""
    source: _ThoughtSource | None = None


class _AppendReply(BaseModel):
    thoughts: list[_Thought] = []
    checking: bool = False


class SessionLink:
    """One Hermes session's link to its Hindsight session. Thoughts are handed over until acknowledged:
    ``take_thoughts`` returns the ones not delivered yet, and the next request acknowledges them."""

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        bank_id: str,
        session_id: str,
        options: SessionOptions,
        timeout: float = 10.0,
    ) -> None:
        self._url = (
            f"{api_url.rstrip('/')}/v1/default/banks/{quote(bank_id, safe='')}/sessions/{quote(session_id, safe='')}"
        )
        self._api_key = api_key
        self._options: SessionOptions | None = options  # sent until the first append succeeds
        self._timeout = timeout
        self._acked = 0
        self._pending: list[SessionThought] = []
        self._lock = threading.Lock()
        self._turn_lock = threading.Lock()
        self._retries = SessionRetries(options.retry_dir if options.document else None, self._url, api_key)
        # Per turn and target. Confirmed calls need only their keys, uncertain ones keep the exact pair.
        self._live_calls: dict[str, list[dict[str, Any]]] = {}
        self.supported = True

    def start_turn(self) -> None:
        self._live_calls = {}

    def append_tool(self, call_id: str, messages: list[dict[str, Any]], *, timeout: float) -> None:
        live = self._live_calls
        if self._retries or call_id in live:
            return
        data = self._body(messages, False)
        live[call_id] = messages
        try:
            self._post(data, timeout)
        except Exception as exc:
            if delivery_refused(exc):
                live.pop(call_id, None)  # Let the transcript supply a definitively rejected call.
            raise
        live[call_id] = []

    def remaining_messages(self, transcript: list[dict[str, Any]], turn: int) -> list[dict[str, Any]]:
        return turn_messages(transcript, turn, set(self._live_calls))

    def _include_unconfirmed_tools(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        live, self._live_calls = self._live_calls, {}
        if not messages:
            return messages  # A skipped turn sends only its end marker.
        # Replay in live order after the prompt and before the final transcript. The original
        # messages are already cleaned and stamped, even when the transcript has since changed.
        pending = [message for pair in live.values() for message in pair]
        start = 1 if messages[0]["role"] == "user" else 0
        return messages[:start] + pending + messages[start:]

    def append(
        self, messages: list[dict[str, Any]] | None = None, *, turn_end: bool = False, timeout: float | None = None
    ) -> AppendResult:
        if self._retries:
            # The turn's final transcript includes any prompt and tools we did not send live.
            raise RuntimeError("a previous session turn is awaiting confirmation")
        return self._post(self._body(messages, turn_end), timeout)

    def _body(self, messages: list[dict[str, Any]] | None, turn_end: bool) -> bytes:
        body = _AppendBody(
            messages=messages or [], acked_thought=self._acked, turn_end=turn_end or None, session=self._options
        )
        return body.model_dump_json(exclude_none=True).encode()

    def finish_turn(self, messages: list[dict[str, Any]]) -> bool:
        with self._turn_lock:
            messages = self._include_unconfirmed_tools(messages)
            try:
                return self._retries.submit(lambda: self._body(messages, True), lambda data: self._post(data).supported)
            except ValueError:
                logger.warning("Hindsight session: could not encode the turn, using per-turn retain")
                return False

    def _post(self, data: bytes, timeout: float | None = None) -> AppendResult:
        req = urllib.request.Request(self._url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        request_timeout = self._timeout if timeout is None else timeout
        try:
            with api_http.open_request(req, api_key=self._api_key, timeout=request_timeout) as resp:
                reply = _AppendReply.model_validate_json(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            if e.code in (404, 405):
                # A server without sessions: the provider goes back to its own per-turn retain.
                self.supported = False
                return AppendResult(supported=False)
            raise
        self._options = None
        return self._receive(reply)

    def _receive(self, reply: _AppendReply) -> AppendResult:
        thoughts = [
            SessionThought(
                seq=n.seq,
                text=n.text,
                number=n.number,
                quote=n.source.quote if n.source else "",
                document_id=n.source.document_id if n.source else "",
            )
            for n in reply.thoughts
        ]
        with self._lock:
            known = {n.seq for n in self._pending}
            self._pending += [n for n in thoughts if n.seq not in known]
        return AppendResult(supported=True, thoughts=thoughts, checking=reply.checking)

    def take_thoughts(self) -> list[SessionThought]:
        """The thoughts not handed over yet: asks the session once (never waits for a running check; a
        thought not back yet reaches the agent on a later tool result or turn). A ``wait_s`` that polled
        while a check ran was dropped: it only delayed replies for a thought that rarely came in time."""
        self.append()
        return self.pop_thoughts()

    def pop_thoughts(self) -> list[SessionThought]:
        """The thoughts earlier requests brought back and not handed over yet, without asking again."""
        with self._lock:
            thoughts, self._pending = self._pending, []
        if thoughts:
            self._acked = max(self._acked, *(n.seq for n in thoughts))
        return thoughts


# The same lines the coding-agents plugin asks for. Until 2026-12-18 Hermes asked for its own
# "From Hindsight memory (live session #N)" and "Hindsight note (live session #N)", from before
# notes were renamed thoughts; the server still reads those for older plugin versions.
THOUGHT_CREDIT = "> **Thanks to Hindsight thought #<number>**,"
# Every thought is mentioned, so the user sees Hindsight at work even when it had nothing to add; the
# server counts both lines (the session's verdicts).
THOUGHT_DISMISS = "> Hindsight thought #<number> —"


def thoughts_block(thoughts: list[SessionThought]) -> str:
    """The thoughts as the context block the agent reads before its turn."""
    lines = [
        "# Hindsight live session",
        "Thoughts from this project's memory about what you are doing now. Check the quoted source before acting on one.",
        # The same credit the plugin's recall asks for, so the user sees memory at work.
        "Tell the user about every thought, one line each, naming it by its number: one that shaped what you do, starting with "
        f'"{THOUGHT_CREDIT} <what it told you>"; one you did not need, starting with '
        f'"{THOUGHT_DISMISS} <what it said>; all clear: <why>". '
        "Never use the first line for a thought you did not use.",
    ]
    for n in thoughts:
        lines.append(f"\n- Hindsight thought #{n.number or n.seq}: {n.text}")
        if n.quote:
            lines.append(f'  Source ({n.document_id}): "{n.quote}"')
    return "\n".join(lines)


def tool_call_messages(turn: int | str, call_id: str, name: str, args: Any, result: Any) -> list[dict[str, Any]]:
    """One tool call and its result, sent as soon as the tool returns so the live session sees it mid-turn."""
    return [
        {
            "id": f"t{turn}:call:{call_id}",
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": args or {}}}],
        },
        {"id": f"t{turn}:result:{call_id}", "role": "tool", "tool_call_id": call_id, "content": str(result)},
    ]


def turn_messages(
    messages: list[dict[str, Any]], turn: int | str, sent_calls: set[str] | frozenset[str] = frozenset()
) -> list[dict[str, Any]]:
    """This turn's messages (from its user message on), each with an id derived from the turn and its
    place in it: sending a turn twice stores it once, and the user message gets the same id the turn
    start already sent it with. Tool calls in ``sent_calls`` went in live as they ran
    (``tool_call_messages``) and are left out, along with their results."""
    start = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=0)
    out = []
    for k, m in enumerate(messages[start:]):
        if m.get("role") not in ("user", "assistant", "tool", "system"):
            continue
        if m.get("role") == "tool" and m.get("tool_call_id") in sent_calls:
            continue
        if m.get("tool_calls"):
            calls = [c for c in m["tool_calls"] if c.get("id") not in sent_calls]
            if not calls and not m.get("content"):
                continue
            m = {**m, "tool_calls": calls} if calls else {k2: v for k2, v in m.items() if k2 != "tool_calls"}
        out.append({**m, "id": f"t{turn}:{k}"})
    return out
