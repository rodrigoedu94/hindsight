"""Prepare incoming text and attachments for the retain endpoint."""

from typing import TYPE_CHECKING

from fastapi import HTTPException

from hindsight_api.config import ConfigLike
from hindsight_api.engine.retain.attachment_content import (
    CanonicalContent,
    Content,
    ContentValidationError,
    TextContentBlock,
    contains_placeholder_like,
    validate_and_canonicalize_content,
)
from hindsight_api.extensions.operation_validator import OperationValidatorExtension, validator_with_hook

if TYPE_CHECKING:
    from hindsight_api.api.http import MemoryItem


def referenced_documents(items: list["MemoryItem"]) -> set[str]:
    return {
        item.document_id
        for item in items
        if item.document_id and isinstance(item.content, str) and contains_placeholder_like(item.content)
    }


def _original_texts(content: Content) -> list[str]:
    if isinstance(content, str):
        return [content] if contains_placeholder_like(content) else []
    return [block.text for block in content if isinstance(block, TextContentBlock)]


def validate_original_text(items: list["MemoryItem"], validator: OperationValidatorExtension | None) -> None:
    validator = validator_with_hook(validator, "check_retain_input")
    if validator is None:
        return
    for item in items:
        for text in _original_texts(item.content):
            validator.check_retain_input(text)


def canonicalize_item_content(
    content: Content,
    *,
    item_index: int,
    config: ConfigLike,
    allowed_attachment_ids: "set[str] | None" = None,
) -> CanonicalContent:
    """Flatten a retain item's content to the canonical text the pipeline stores.

    A plain string passes through untouched, so nothing about the text-only path
    changes. A block list becomes one body with an atomic placeholder standing in
    for each attachment, plus the decoded attachments themselves — which the
    caller persists content-addressed before the retain is submitted.

    Raises ``HTTPException(400)`` for anything wrong with the caller's
    attachments: these are request errors, and the caller needs to know which item
    and which block to fix. What the *model* can read is deliberately not checked
    here — any well-formed media type is accepted and the provider's rejection is
    what fails the retain.
    """
    try:
        return validate_and_canonicalize_content(
            content,
            max_attachment_count=config.retain_attachment_max_count,
            max_attachment_size_bytes=config.retain_attachment_max_size_bytes,
            max_attachment_size_mb=config.retain_attachment_max_size_mb,
            allowed_attachment_ids=allowed_attachment_ids,
            path_prefix=f"items[{item_index}].content",
            attachment_limit_path=f"items[{item_index}]",
        )
    except ContentValidationError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
