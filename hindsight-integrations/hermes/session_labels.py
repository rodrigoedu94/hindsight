"""Custom speaker labels for cleaned Hermes session messages."""

from typing import Any


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _label_content(content: Any, label: str) -> Any:
    if _has_text(content):
        return f"{label}: {content}"
    if isinstance(content, list):
        for index, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "text":
                continue
            text = part.get("text")
            if _has_text(text):
                labeled = {**part, "text": f"{label}: {text}"}
                return [*content[:index], labeled, *content[index + 1 :]]
    return content


def label_speakers(
    messages: list[dict[str, Any]], user_prefix: str | None, assistant_prefix: str
) -> list[dict[str, Any]]:
    # The server already knows the generic roles. A bot's own name comes from the turn author.
    labels = {
        "user": user_prefix if user_prefix != "User" else None,
        "assistant": assistant_prefix if assistant_prefix != "Assistant" else None,
    }
    for message in messages:
        label = labels.get(message["role"])
        if label and "content" in message:
            message["content"] = _label_content(message["content"], label)
    return messages
