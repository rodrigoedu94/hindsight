"""Custom speaker labels for cleaned Hermes session messages."""

from typing import Any


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _prefix_text(text: str, label: str, *, skip_prefixed: bool) -> str:
    if skip_prefixed and text.lstrip().startswith(f"{label}: "):
        return text
    return f"{label}: {text}"


def _first_text_index(content: list[Any]) -> int | None:
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        if part.get("type") != "text":
            continue
        if _has_text(part.get("text")):
            return index
    return None


def _label_content(content: Any, label: str, *, skip_prefixed: bool = False) -> Any:
    if _has_text(content):
        return _prefix_text(content, label, skip_prefixed=skip_prefixed)
    if not isinstance(content, list):
        return content
    index = _first_text_index(content)
    if index is None:
        return content
    part = content[index]
    text = part["text"]
    labeled_text = _prefix_text(text, label, skip_prefixed=skip_prefixed)
    if labeled_text == text:
        return content
    return [*content[:index], {**part, "text": labeled_text}, *content[index + 1 :]]


def label_speakers(
    messages: list[dict[str, Any]], user_prefix: str | None, assistant_prefix: str
) -> list[dict[str, Any]]:
    # The server already knows the generic roles. A bot's own name comes from the turn author.
    labels = {
        "user": user_prefix if user_prefix != "User" else None,
        "assistant": assistant_prefix if assistant_prefix != "Assistant" else None,
    }
    out: list[dict[str, Any]] = []
    for message in messages:
        label = labels.get(message["role"])
        if label and "content" in message:
            content = message["content"]
            labeled = _label_content(content, label)
            out.append(message if labeled is content else {**message, "content": labeled})
        else:
            out.append(message)
    return out


def label_bot_multimodal(messages: list[dict[str, Any]], bot_label: str) -> list[dict[str, Any]]:
    # _clean_messages already prefixes string user rows; multimodal lists still need the bot name.
    out: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "user" and isinstance(content, list):
            labeled = _label_content(content, bot_label, skip_prefixed=True)
            out.append(message if labeled is content else {**message, "content": labeled})
        else:
            out.append(message)
    return out
