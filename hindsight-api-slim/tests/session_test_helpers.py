"""Shared helpers for session test modules split out of test_sessions.py."""

import json
import uuid
from typing import Any

from hindsight_api.engine.llm_trace import current_trace_context
from hindsight_api.engine.response_models import LLMCallTrace, MemoryFact, ReflectResult, TokenUsage
from hindsight_api.engine.sessions.models import SessionAppendRequest, SessionMessage, SessionOptions, SessionState
from tests.session_regression_helpers import complete_stub_retain, set_env

_JSON_COLUMNS = {
    "checks",
    "watch_state",
    "save_plan",
    "settings",
    "metadata",
}


def disable_decision_model(request, monkeypatch) -> None:
    if "memory" in request.fixturenames:
        monkeypatch.setattr(request.getfixturevalue("memory"), "_reflect_decision_model", lambda: None)


def pin_sessions_enabled(monkeypatch):
    from hindsight_api.config import clear_config_cache

    monkeypatch.setenv("HINDSIGHT_API_ENABLE_SESSIONS", "true")
    clear_config_cache()
    yield
    clear_config_cache()


_env = set_env


def _bank() -> str:
    return f"sess-{uuid.uuid4().hex[:10]}"


def _req(*steps: dict, ack: int | None = None, **session) -> SessionAppendRequest:
    """One step per dict, for brevity (`text`; `tool`+`call_id`+`input`; `kind: tool_result`;
    `kind: state`; `kind: turn_end`), sent the way a client sends them: as OpenAI-style messages."""
    messages: list[SessionMessage] = []
    state, turn_end = None, False
    for e in steps:
        kind = e.get("kind", "message")
        if kind == "message":
            messages.append(SessionMessage(id=e["id"], role=e["role"], content=e["text"], timestamp=e.get("at")))
        elif kind == "tool_call":
            call = {"id": e["call_id"], "function": {"name": e["tool"], "arguments": json.dumps(e["input"])}}
            messages.append(SessionMessage(id=e["id"], role="assistant", tool_calls=[call]))
        elif kind == "tool_result":
            messages.append(
                SessionMessage(
                    id=e["id"],
                    role="tool",
                    tool_call_id=e["call_id"],
                    content=e["text"],
                    is_error=e.get("is_error", False),
                )
            )
        elif kind == "state":
            state = SessionState(**e["data"])
        elif kind == "turn_end":
            turn_end = True
    return SessionAppendRequest(
        messages=messages,
        state=state,
        turn_end=turn_end,
        acked_thought=ack,
        session=SessionOptions(**session) if session else None,
    )


def _edit(n: str, new_text: str) -> tuple[dict, dict, dict]:
    """An edit call, its result, and the agent saying what it did: that closes the batch of work, so
    the edit is checked with it."""
    return (
        {
            "id": f"e{n}",
            "role": "assistant",
            "kind": "tool_call",
            "tool": "Edit",
            "call_id": f"c{n}",
            "input": {"file_path": "p", "new_string": new_text},
        },
        {"id": f"r{n}", "role": "tool", "kind": "tool_result", "call_id": f"c{n}", "text": "ok"},
        {
            "id": f"s{n}",
            "role": "assistant",
            "text": f"I changed p ({n}) and will now run the whole test suite to check it.",
        },
    )


async def _column(memory, bank: str, session: str, column: str) -> Any:
    """One column of the session's row, JSON parsed (the tests' only look under the API)."""
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        value = await conn.fetchval(
            f"SELECT {column} FROM sessions WHERE bank_id = $1 AND session_id = $2", bank, session
        )
        return conn.parse_json(value) if column in _JSON_COLUMNS else value


async def _turns(memory, bank: str, session: str, request_context) -> list[tuple[str, str]]:
    """The session's stored turns, as (role, content)."""
    page = await memory.sessions.read_turns(bank, session, limit=1000, request_context=request_context)
    return [(t.role, t.content) for t in page.items]


async def _turn_seqs(memory, bank: str, session: str) -> list[tuple[int, str]]:
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        rows = await conn.fetch(
            "SELECT seq, role FROM session_turns WHERE bank_id = $1 AND session_id = $2 ORDER BY seq", bank, session
        )
    return [(r["seq"], r["role"]) for r in rows]


def _reflect_stub(answers: list[tuple[str, list[str]]], calls: list[dict]):
    """reflect_async that answers in order; each answer is (text, memory ids)."""

    async def reflect_async(**kwargs):
        # The trace the check bound around reflect: the real reflect's model calls land in it.
        trace = current_trace_context()
        calls.append({**kwargs, "trace_id": trace.trace_id if trace else None})
        text, ids = answers.pop(0) if answers else ("", [])
        return ReflectResult(
            text=text,
            abstained=not text,
            based_on={"observation": [MemoryFact(id=i, text="rule", fact_type="observation") for i in ids]},
            usage=TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110),
            llm_trace=[LLMCallTrace(scope="final", duration_ms=5, input_tokens=100, output_tokens=10)],
        )

    return reflect_async


def _record_retains(memory, monkeypatch) -> list[dict]:
    submitted: list[dict] = []

    async def submit_async_retain(bank_id, contents, **kwargs):
        submitted.append({"bank_id": bank_id, "contents": contents, **kwargs})
        return await complete_stub_retain(memory, bank_id, contents, kwargs["operation_id"])

    monkeypatch.setattr(memory, "submit_async_retain", submit_async_retain)
    return submitted


def _lines(item: dict) -> list[tuple[str, str]]:
    return [(t["role"], t["content"]) for t in (json.loads(line) for line in item["content"].split("\n"))]


def _units_and_chunks(monkeypatch, memory, units: dict[str, dict], chunks: dict[str, str]) -> list[str]:
    """Stub the memory and chunk lookups; returns the chunk ids read, in order."""
    read: list[str] = []

    async def get_memory_unit(bank_id, memory_id, request_context):
        return units.get(memory_id)

    async def get_chunk(chunk_id, *, request_context):
        read.append(chunk_id)
        return {"chunk_text": chunks[chunk_id]}

    async def no_documents(*_, **__):
        raise AssertionError("a note's source is read from its chunks, never a whole document")

    monkeypatch.setattr(memory, "get_memory_unit", get_memory_unit)
    monkeypatch.setattr(memory, "get_chunk", get_chunk)
    monkeypatch.setattr(memory, "get_document", no_documents)
    monkeypatch.setattr(memory, "recall_async", no_documents)
    return read
