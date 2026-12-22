"""Pure message, turn, settings, and thought-feedback transformations for live sessions."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, get_args

from pydantic import TypeAdapter

from ..llm_wrapper import sanitize_value
from ..token_encoding import count_tokens
from . import watch as W
from .models import (
    MAX_EVENT_TEXT,
    AssistantTurn,
    ContentPart,
    MomentRecord,
    SavedTurn,
    SessionMessage,
    SessionOptions,
    SessionSettings,
    SessionThought,
    SessionTurn,
    SessionUpdateRequest,
    ThoughtFeedback,
    ThoughtLog,
    Verdict,
)

CREDIT_RE = re.compile(
    r"From Hindsight memory \(live session (#\d+[^)]*)\)|Hindsight thought (#\d+(?:\s*(?:/|,|and)\s*#\d+)*)\*\*"
)
DISMISS_RE = re.compile(
    r"Hindsight note \(live session (#\d+[^)]*)\)"
    r"|🧠 Hindsight thoughts? (#\d+(?:\s*(?:/|,|and)\s*#\d+)*)(?!\d)\s*[—–:-]?"
    r"|^\s*>?\s*(?:[-*]\s+|\d+\.\s+)?Hindsight thoughts? (#\d+(?:\s*(?:/|,|and)\s*#\d+)*)(?!\d)\s*[—–:-]"
)
NOTE_NUMBER_RE = re.compile(r"#(\d+)")
NOTE_SEARCH_RE = re.compile(r"#?(\d+)")
_WRONG_RE = re.compile(r"[;.]\s*(?:outdated|wrong):\s*", re.I)
_NO_CHANGE_RE = re.compile(r"[;.]\s*(?:all clear|no change):\s*", re.I)
_KNOWN_RE = re.compile(r"[;.]\s*already had it:\s*", re.I)
MAX_FEEDBACK_REASON = 500

_ACTION_TARGET_KEYS = ("file_path", "path", "notebook_path", "command", "cmd", "pattern", "query", "url", "name", "id")
_ACTION_TARGET_CAP = 100
_SETTING_FIELDS = (
    "document",
    "thoughts",
    "drop_saved_turns",
    "index_tool_output",
    "tags",
    "context",
    "strategy",
    "observation_scopes",
)
VERDICTS: tuple[str, ...] = get_args(Verdict)
_TURN: TypeAdapter[SessionTurn] = TypeAdapter(SessionTurn)


def _match_note_numbers(match: re.Match[str]) -> list[int]:
    group = next(g for g in match.groups() if g)
    return [int(n) for n in NOTE_NUMBER_RE.findall(group)]


def _parse_dismiss_feedback(rest: str) -> ThoughtFeedback:
    if wrong := _WRONG_RE.search(rest):
        return ThoughtFeedback(verdict="outdated", reason=rest[wrong.end() :].strip()[:MAX_FEEDBACK_REASON])
    if known := _KNOWN_RE.search(rest):
        return ThoughtFeedback(verdict="known", reason=rest[known.end() :].strip()[:MAX_FEEDBACK_REASON])
    no_change = _NO_CHANGE_RE.search(rest)
    why = rest[no_change.end() :] if no_change else rest
    return ThoughtFeedback(verdict="all_clear", reason=why.strip(" ,—:*-")[:MAX_FEEDBACK_REASON])


def _apply_credit_matches(line: str, out: dict[int, ThoughtFeedback]) -> None:
    for match in CREDIT_RE.finditer(line):
        reason = line[match.end() :].strip(" ,—:*-")[:MAX_FEEDBACK_REASON]
        for number in _match_note_numbers(match):
            out[number] = ThoughtFeedback(verdict="used", reason=reason)


def _apply_dismiss_matches(line: str, out: dict[int, ThoughtFeedback]) -> None:
    for match in DISMISS_RE.finditer(line):
        feedback = _parse_dismiss_feedback(line[match.end() :])
        for number in _match_note_numbers(match):
            out.setdefault(number, feedback)


def thought_feedback(text: str) -> dict[int, ThoughtFeedback]:
    """The verdict and reason an agent's message gives each note it names, by note number."""
    out: dict[int, ThoughtFeedback] = {}
    for line in text.splitlines():
        _apply_credit_matches(line, out)
        _apply_dismiss_matches(line, out)
    return out


def _text_of(content: str | list[ContentPart] | None) -> str:
    if isinstance(content, list):
        content = "\n".join(p.text for p in content if p.type == "text" and p.text)
    return content or ""


def _arguments(raw: str | dict[str, Any]) -> dict[str, Any]:
    """OpenAI sends a tool's arguments as a JSON string; anything that is not an object is kept whole."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    return parsed if isinstance(parsed, dict) else {"arguments": raw[:MAX_EVENT_TEXT]}


def _events_of(m: SessionMessage) -> list[W.Event]:
    """A message as the watcher reads it: what was said, each tool call, each tool result."""
    text = _text_of(m.content)[:MAX_EVENT_TEXT]
    if m.role == "tool":
        return [
            W.Event(kind="tool_result", role="tool", call_id=m.tool_call_id or "", text=text, is_error=bool(m.is_error))
        ]
    out: list[W.Event] = []
    if text.strip():
        out.append(W.Event(kind="message", role=m.role, text=text))
    for call in m.tool_calls or []:
        out.append(
            W.Event(
                kind="tool_call",
                role="assistant",
                tool=call.function.name,
                call_id=call.id,
                input=_arguments(call.function.arguments),
            )
        )
    return out


def default_document_id(session_id: str) -> str:
    return f"session:{session_id}"


def _settings_of(
    opts: SessionOptions | SessionUpdateRequest | None, stored: Any = None, defaults: SessionSettings | None = None
) -> SessionSettings:
    """Merge append or PATCH options over stored settings or bank defaults."""
    current = SessionSettings.model_validate(stored) if stored else (defaults or SessionSettings())
    if opts is None:
        return current
    update = {k: v for k in _SETTING_FIELDS if (v := getattr(opts, k, None)) is not None}
    return current.model_copy(update=update)


def _action_line(tool: str, data: dict[str, Any]) -> str:
    target = ""
    for key in _ACTION_TARGET_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            target = value.strip().split("\n")[0]
            break
    if len(target) > _ACTION_TARGET_CAP:
        target = f"{target[:_ACTION_TARGET_CAP]}…"
    return f"{tool} {target}".strip()


def _without_note_lines(text: str) -> str:
    """Strip lines where the agent cites a Hindsight note before saving to the document."""
    if "Hindsight" not in text:
        return text
    return "\n".join(line for line in text.split("\n") if not (CREDIT_RE.search(line) or DISMISS_RE.search(line)))


def _attach_role_fields(raw: dict[str, Any], m: SessionMessage) -> None:
    if m.role == "assistant":
        if m.tool_calls:
            raw["tool_calls"] = [c.model_dump() for c in m.tool_calls]
        if m.model_call:
            raw["model_call"] = m.model_call.model_dump()
        return
    if m.role == "tool":
        raw["tool_call_id"] = m.tool_call_id or ""
        raw["is_error"] = m.is_error


def _turn_of(m: SessionMessage, seq: int, at: datetime) -> SessionTurn | None:
    """Convert a message to a sanitized turn, or None for system messages."""
    if m.role == "system":
        return None
    when = min(m.timestamp, at) if m.timestamp else at
    raw: dict[str, Any] = {"role": m.role, "seq": seq, "id": m.id, "at": when, "content": _text_of(m.content)}
    _attach_role_fields(raw, m)
    return _TURN.validate_python(sanitize_value(raw))


def _stored_tokens(t: SessionTurn) -> int:
    """What a turn keeps, in tokens: its text, and each tool call's name and arguments (the
    ``on_session_turns_appended`` figure)."""
    n = count_tokens(t.content) if t.content else 0
    for c in t.tool_calls if isinstance(t, AssistantTurn) else []:
        args = c.function.arguments
        n += count_tokens(c.function.name + (args if isinstance(args, str) else json.dumps(args)))
    return n


def _saved_lines(t: SessionTurn) -> list[SavedTurn]:
    """Format a turn as saved document lines (speech plus one compact line per tool call)."""
    at = t.at.isoformat()
    if t.role == "tool":
        return []
    text = _without_note_lines(t.content) if t.role == "assistant" else t.content
    out = [SavedTurn(role=t.role, content=text, timestamp=at)] if text.strip() else []
    if t.role == "assistant":
        for call in t.tool_calls:
            out.append(
                SavedTurn(
                    role="action",
                    content=_action_line(call.function.name, _arguments(call.function.arguments)),
                    timestamp=at,
                )
            )
    return out


def _seen_at(m: W.Moment) -> datetime | None:
    return datetime.fromisoformat(m.seen_at) if m.seen_at else None


def _thoughts_after(notes: list[ThoughtLog], after: int) -> list[SessionThought]:
    return [SessionThought(seq=n.seq, number=n.number, text=n.text, source=n.source) for n in notes if n.seq > after]


def _checked(outcomes: dict[str, int]) -> int:
    """How many moments were checked (the rest were skipped or set aside before a check)."""
    return sum(v for k, v in outcomes.items() if not k.startswith(("skipped", "not checked")))


def _is_used_feedback(feedback: ThoughtFeedback | None) -> bool:
    return feedback is not None and feedback.verdict == "used"


def _update_set_aside_lists(
    state: W.WatchState, note_number: int, before: ThoughtFeedback | None, fb: ThoughtFeedback
) -> None:
    if fb.verdict == "used":
        state.set_aside = [x for x in state.set_aside if x != note_number]
        return
    if before is None:
        state.set_aside = [*state.set_aside, note_number][-W.SET_ASIDE_KEPT :]


def _apply_note_feedback(state: W.WatchState, verdicts: dict[str, int], note: ThoughtLog, fb: ThoughtFeedback) -> None:
    if _is_used_feedback(note.feedback):
        return
    before = note.feedback
    note.feedback = fb
    if before is not None:
        verdicts[before.verdict] = max(0, verdicts.get(before.verdict, 0) - 1)
    verdicts[fb.verdict] = verdicts.get(fb.verdict, 0) + 1
    _update_set_aside_lists(state, note.number, before, fb)


def apply_feedback(
    state: W.WatchState, verdicts: dict[str, int], notes: list[ThoughtLog], feedback: dict[int, ThoughtFeedback]
) -> None:
    """Apply agent verdicts to session thoughts and update verdict counters and set-aside lists."""
    by_number = {n.number: n for n in notes}
    for number, fb in feedback.items():
        note = by_number.get(number)
        if note is not None:
            _apply_note_feedback(state, verdicts, note, fb)


def passed_moment_records(passed: list[W.Passed], at: datetime) -> list[MomentRecord]:
    return [
        MomentRecord(
            at=at,
            seen_at=datetime.fromisoformat(p.at) if p.at else at,
            trigger=p.trigger,
            moment=W.moment_label(p.trigger, p.text),
            steps=W.moment_steps(p.trigger, p.text),
            turn_seq=p.seq or None,
            from_seq=p.from_seq or None,
            outcome=f"not checked: {p.reason}",
        )
        for p in passed
    ]


def skipped_moment_record(moment: W.Moment, skip: str, at: datetime) -> MomentRecord:
    return MomentRecord(
        at=at,
        seen_at=_seen_at(moment),
        trigger=moment.trigger,
        moment=W.moment_label(moment.trigger, moment.text),
        steps=W.moment_steps(moment.trigger, moment.text),
        turn_seq=moment.seq or None,
        from_seq=moment.from_seq or None,
        outcome=f"skipped: {skip}",
    )
