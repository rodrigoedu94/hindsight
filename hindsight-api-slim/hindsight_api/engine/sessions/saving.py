"""Helpers for session save targeting, retain payload construction, and document ownership."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ...extensions import OperationValidationError
from ..llm_wrapper import sanitize_text, sanitize_value
from .models import SavedTurn, SessionSettings

BATCH_DOCUMENT_ID_PREFIX = "session-batch:"


@dataclass(frozen=True)
class SaveTarget:
    """Target document identity and retain update mode for one session save batch."""

    document_id: str
    base_document_id: str
    update_mode: Literal["append", "replace"]
    include_header: bool
    batch_operation_id: str | None = None


@dataclass(frozen=True)
class SaveItemContext:
    """Session-level fields attached to a retain item built from saved turns."""

    session_id: str
    settings: SessionSettings
    metadata: dict[str, Any]
    default_context: str


def batch_document_id(operation_id: str) -> str:
    """Use the stable save operation, even when two sessions share a custom document ID."""
    canonical_op_id = str(uuid.UUID(operation_id))
    return f"{BATCH_DOCUMENT_ID_PREFIX}{canonical_op_id}"


def _batch_operation_id(document_id: str) -> str | None:
    if not document_id.startswith(BATCH_DOCUMENT_ID_PREFIX):
        return None
    suffix = document_id[len(BATCH_DOCUMENT_ID_PREFIX) :]
    try:
        parsed = str(uuid.UUID(suffix))
    except ValueError:
        return None
    return suffix if parsed == suffix else None


def is_batch_document_id(document_id: str) -> bool:
    """Reserve the ID that retain will actually write after text sanitization."""
    return _batch_operation_id(sanitize_text(document_id) or "") is not None


def validate_save_ids(session_id: str, document_id: str) -> None:
    if sanitize_text(session_id) != session_id:
        raise OperationValidationError("session_id contains unsupported characters", status_code=422)
    if is_batch_document_id(document_id):
        raise OperationValidationError("document_id is reserved for an internal session batch", status_code=422)
    if sanitize_text(document_id) != document_id:
        raise OperationValidationError("document_id contains unsupported characters", status_code=422)


def resolve_save_target(
    base_document_id: str,
    *,
    saved_seq: int,
    operation_id: str,
    store_document_text: bool,
) -> SaveTarget:
    """Choose the retain target document and update mode for a session save batch.

    Banks with document text storage enabled keep append mode on the session's document.
    Banks with document text storage disabled cannot append because prior text is not stored,
    so each save plan targets its own opaque per-plan document in replace mode.
    Do the same for legacy sessions whose base ID names a reserved batch.
    """
    if store_document_text and not is_batch_document_id(base_document_id):
        return SaveTarget(
            document_id=base_document_id,
            base_document_id=base_document_id,
            update_mode="append",
            include_header=saved_seq == 0,
            batch_operation_id=None,
        )
    canonical_op_id = str(uuid.UUID(operation_id))
    return SaveTarget(
        document_id=batch_document_id(canonical_op_id),
        base_document_id=base_document_id,
        update_mode="replace",
        include_header=True,
        batch_operation_id=canonical_op_id,
    )


def _matches_batch(document_id: str, metadata: Mapping[str, Any], session_id: str, base_document_id: str) -> bool:
    operation_id = _batch_operation_id(document_id)
    if operation_id is None:
        return False
    expected = {
        "session_id": session_id,
        "session_document_id": sanitize_text(base_document_id),
        "session_batch_operation_id": operation_id,
    }
    return all(metadata.get(key) == value for key, value in expected.items())


def _matches_main_document(metadata: Any, session_id: str) -> bool:
    if metadata is None:
        return True
    return isinstance(metadata, Mapping) and metadata.get("session_id", session_id) == session_id


def is_session_unit(
    unit: Mapping[str, Any] | None,
    *,
    session_id: str,
    base_document_id: str,
) -> bool:
    """Main documents can predate session metadata. Batch documents always require provenance."""
    if not unit:
        return False
    if not session_id or not base_document_id:
        return False
    document_id = unit.get("document_id")
    if not isinstance(document_id, str):
        return False
    metadata = unit.get("metadata")
    if document_id == base_document_id and not is_batch_document_id(document_id):
        return _matches_main_document(metadata, session_id)
    return isinstance(metadata, Mapping) and _matches_batch(document_id, metadata, session_id, base_document_id)


async def is_session_memory(
    memory_id: str,
    get_unit: Callable[[str], Awaitable[Mapping[str, Any] | None]],
    session_id: str,
    base_document_id: str,
) -> bool:
    """An observation belongs to the session only if every source belongs to it."""
    unit = await get_unit(memory_id)
    if not unit:
        return False
    sources = unit.get("source_memory_ids")
    if not sources:
        return is_session_unit(unit, session_id=session_id, base_document_id=base_document_id)
    for source_id in sources:
        source = await get_unit(source_id)
        if not is_session_unit(source, session_id=session_id, base_document_id=base_document_id):
            return False
    return True


def _save_metadata(target: SaveTarget, context: SaveItemContext) -> dict[str, str]:
    metadata: dict[str, str] = {
        **{k: str(v) for k, v in sanitize_value(context.metadata).items()},
        "session_id": context.session_id,
    }
    if target.batch_operation_id is not None:
        metadata["session_document_id"] = target.base_document_id
        metadata["session_batch_operation_id"] = target.batch_operation_id
    return metadata


def build_save_retain_item(
    target: SaveTarget,
    lines: list[SavedTurn],
    context: SaveItemContext,
) -> dict[str, Any]:
    """Build the retain content item for a planned session save batch."""
    settings = context.settings
    item: dict[str, Any] = {
        "content": "\n".join(json.dumps(line.model_dump(), ensure_ascii=False) for line in lines),
        "context": settings.context or context.default_context,
        "document_id": target.document_id,
        "event_date": lines[0].timestamp,
        "update_mode": target.update_mode,
        "metadata": _save_metadata(target, context),
    }
    if settings.tags:
        item["tags"] = settings.tags
    if settings.observation_scopes is not None:
        item["observation_scopes"] = settings.observation_scopes
    return item
