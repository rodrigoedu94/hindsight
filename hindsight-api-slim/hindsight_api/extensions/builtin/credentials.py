"""Opt-in validator for text retains."""

import json
import re
from bisect import bisect_right
from collections.abc import Iterator

from hindsight_api.config import get_config
from hindsight_api.engine.llm_wrapper import sanitize_text, sanitize_value
from hindsight_api.engine.memory_engine import _split_contents_into_async_children
from hindsight_api.engine.retain.grouping import document_ids, group_by_document
from hindsight_api.engine.retain.orchestrator import join_document_parts
from hindsight_api.engine.retain.types import RetainContentDict
from hindsight_api.extensions import (
    OperationValidationError,
    OperationValidatorExtension,
    RecallContext,
    ReflectContext,
    RetainContext,
    ValidationResult,
)
from hindsight_api.extensions.memory_defense import CREDENTIAL_PATTERNS

_START = r"(?<![A-Za-z0-9])"
_FIELD_NAME = (
    r"(?:password|passwd|senha|api[-_ ]?key|(?:access|refresh|auth)[-_ ]?token|token|(?:client[-_ ]?)?secret"
    r"|(?:secret|private)[-_ ]?access[-_ ]?key)"
)
_FIELD = re.compile(rf"{_START}(?:{_FIELD_NAME}|authorization)\s*$", re.IGNORECASE)
_SEPARATOR = r"""["']?\s*[:=]\s*"""
# Empty quoted shell segments can prefix a nonempty value in the same word.
_VALUE = r"""(?:(?:""|'')+(?![;|&()<>]|[.,](?:\s|$)))?(?:"[^"]|'[^']|[^\s"'])"""
_ASSIGNMENT = re.compile(rf"{_START}{_FIELD_NAME}{_SEPARATOR}{_VALUE}", re.IGNORECASE)
_AUTHORIZATION = re.compile(
    rf"""{_START}authorization{_SEPARATOR}["']?(?:Bearer|Basic)[ \t]+(?:["'][ \t]*)?[^\s"']""", re.IGNORECASE
)


def _text(value: object) -> str:
    return (sanitize_text(value) or "") if isinstance(value, str) else ""


def _sensitive_field(key: object, value: object) -> bool:
    field = key if isinstance(key, str) else ""
    credential_name = _FIELD.search(field) or _FIELD.search(_text(field))
    if credential_name and value not in (None, ""):
        return True
    return _sensitive(field) or _sensitive(value)


def _json_fields(pairs: list[tuple[str, object]]) -> list[dict[str, object]]:
    # Keep earlier values when a JSON object repeats a key.
    return [{key: value} for key, value in pairs]


_JSON = json.JSONDecoder(object_pairs_hook=_json_fields)
_RECORD_START = re.compile(r"[{\[]")
_AFTER_KEY = re.compile(r"\s*[:=]")
_QUOTED_BODY = re.compile(r'(?:[^"\\]|\\[\s\S])*+"')


def _string_literals(text: str, offset: int, stop: int) -> Iterator[tuple[int, int, str]]:
    # Bound the search for opening quotes, not the decoder. A quoted string
    # can extend past a bracketed number that also parses as a JSON array.
    while (start := text.find('"', offset, stop)) >= 0:
        try:
            decoded, offset = _JSON.raw_decode(text, start)
        except json.JSONDecodeError as error:
            # Shell escapes need not be valid JSON. Keep the raw contents
            # and their closing quote together, or the next assignment
            # could be mistaken for the inside of a string.
            if error.pos == start:
                return
            body = _QUOTED_BODY.match(text, start + 1)
            if not body:
                return
            offset = body.end()
            decoded = text[start + 1 : offset - 1]
        yield start, offset, decoded
        # A quote in prose (e.g. inches) can pair with the real opening quote.
        offset -= 1


def _follows_word_segment(text: str, left: int) -> bool:
    for i in range(left - 1, -1, -1):
        if text[i].isspace():
            return False
        if text[i] in '="':
            return True
    return False


def _literal_start(text: str, left: int) -> bool:
    # A suffix can be concatenated to the closing quote. The suffix does
    # not turn that quote into the opening of a new literal.
    before = text[max(0, left - 1) : left]
    return before.strip() in ("", ":", "=", "(", "[", ",")


def _inside_last_record(records: list[tuple[int, int]], start: int) -> bool:
    return bool(records) and start < records[-1][1]


def _inspect_literals(text: str, start: int, stop: int, records: list[tuple[int, int]]) -> bool:
    for left, right, value in _string_literals(text, start, stop):
        if _sensitive(value):
            return True
        # Inspect ambiguous pairs, but never use a closing quote a second
        # time to exempt the text between two values from the raw scan.
        if _inside_last_record(records, left):
            continue
        if _literal_start(text, left):
            records.append((left, right))
        elif _follows_word_segment(text, left):
            # A concatenated segment still owns its closing quote, even
            # when the segment itself must remain visible to the raw scan.
            records.append((right - 1, right))
    return False


def _quoted_key(text: str, span: tuple[int, int]) -> bool:
    left, right = span
    return text[left] == '"' and bool(_AFTER_KEY.match(text, right))


def _matches_outside_records(text: str, records: list[tuple[int, int]]) -> bool:
    # A URI can span a bracketed number. Search across records, but inspect
    # matches starting inside one only in its decoded fields, where escapes
    # and adjacent values cannot turn a host and an email into a credential.
    for pattern in (*CREDENTIAL_PATTERNS, _ASSIGNMENT, _AUTHORIZATION):
        offset = 0
        while match := pattern.search(text, offset):
            index = bisect_right(records, match.start(), key=lambda span: span[0]) - 1
            if index < 0 or match.start() >= records[index][1]:
                return True
            if _quoted_key(text, records[index]):
                return True
            offset = records[index][1]
    return False


def _sensitive_json(text: str) -> bool:
    # Records can follow prose or another record on the same line. Let the decoder
    # find the end, since even a line separator can occur inside a JSON string.
    offset = 0
    plain_start = 0
    records = []
    while start := _RECORD_START.search(text, offset):
        try:
            record, offset = _JSON.raw_decode(text, start.start())
        except json.JSONDecodeError:
            offset = start.end()
            continue
        if _sensitive(record):
            return True
        if _inspect_literals(text, plain_start, start.end(), records):
            return True
        if _inside_last_record(records, start.start()):
            offset = records[-1][1]
        else:
            records.append((start.start(), offset))
        plain_start = offset
    return _inspect_literals(text, plain_start, len(text), records) or _matches_outside_records(text, records)


def _decode_string(text: str) -> str | None:
    if not text.lstrip().startswith('"'):
        return None
    try:
        return _JSON.decode(text)
    except json.JSONDecodeError:
        return None


def _sensitive_text(text: str) -> bool:
    literal = _decode_string(text)
    return _sensitive(literal) if literal is not None else _sensitive_json(text)


def _sensitive(value: object) -> bool:
    if isinstance(value, str):
        text = _text(value)
        return _sensitive_text(value) or (text != value and _sensitive_text(text))
    if isinstance(value, dict):
        return any(_sensitive_field(key, item) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return any(map(_sensitive, value))
    return False


def _sensitive_document(parts: list[str]) -> bool:
    return _sensitive(join_document_parts(parts))


def _sensitive_anonymous_batch(contents: list[RetainContentDict]) -> bool:
    # The token budget can separate anonymous items from their named neighbours.
    # In a child with no explicit IDs, those items share one generated document.
    batches = _split_contents_into_async_children(contents, get_config().retain_batch_tokens)
    # Scan and store-owned writes can keep the entire anonymous document together.
    if len(batches) > 1:
        batches.append(contents)
    for batch in batches:
        if len(batch) < 2 or any(item.get("document_id") for item in batch):
            continue
        if _sensitive_document([item["content"] for item in batch]):
            return True
    return False


def _combined_matches(items: list[RetainContentDict]) -> bool:
    return len(items) > 1 and _sensitive_document([item.get("content") or "" for item in items])


def _sensitive_documents(ctx: RetainContext) -> bool:
    contents: list[RetainContentDict] = sanitize_value(ctx.contents)
    if ctx.document_id:
        contents = [{"document_id": ctx.document_id, **item} for item in contents]
    batch_ids = document_ids(contents)
    if batch_ids.has_shared_document:
        return any(_combined_matches(group.contents) for group in group_by_document(contents))
    if ctx.document_id:
        return _combined_matches(contents)
    return len(contents) - len(batch_ids.explicit) > 1 and _sensitive_anonymous_batch(contents)


class CredentialGuard(OperationValidatorExtension):
    """Reject recognized credentials before processing or enqueueing a retain group.

    Configure HINDSIGHT_API_OPERATION_VALIDATOR_EXTENSION with
    hindsight_api.extensions.builtin.credentials:CredentialGuard to opt in.
    This uses the single validator slot. Preserve any existing authorization checks.
    Retain audit events keep their metadata but omit both bodies, even on success.
    """

    omit_retain_audit_bodies = True

    def check_retain_input(self, value: object) -> None:
        try:
            if _sensitive(value):
                raise OperationValidationError("Credentials are not allowed in retain requests", 422)
        except (RecursionError, ValueError):
            raise OperationValidationError("Cannot inspect retain request", 422) from None

    async def validate_retain(self, ctx: RetainContext) -> ValidationResult:
        try:
            fields = (ctx.contents, ctx.document_id, ctx.document_tags, ctx.strategy)
            if not _sensitive(fields) and not _sensitive_documents(ctx):
                return ValidationResult.accept()
        except (RecursionError, ValueError):
            return ValidationResult.reject("Cannot inspect retain request", status_code=422)
        return ValidationResult.reject("Credentials are not allowed in retain requests", status_code=422)

    async def validate_recall(self, ctx: RecallContext) -> ValidationResult:
        return ValidationResult.accept()

    async def validate_reflect(self, ctx: ReflectContext) -> ValidationResult:
        return ValidationResult.accept()
