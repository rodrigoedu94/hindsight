"""Helpers for session save targeting, retain payload construction, and document ownership."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from ...extensions import OperationValidationError
from ..db.oracle import OracleLiteralStr
from ..llm_wrapper import sanitize_text, sanitize_value
from ..schema import fq_table
from . import watch as W
from .models import SavedTurn, SessionOptions, SessionSettings, SessionTurn, ThoughtFeedback, ThoughtLog

BATCH_DOCUMENT_ID_PREFIX = "session-batch:"


@dataclass(frozen=True)
class SaveTarget:
    """Target document identity and retain update mode for one session save batch."""

    document_id: str
    base_document_id: str
    update_mode: Literal["append", "replace"]
    include_header: bool
    batch_operation_id: str | None = None

    def matches_pending_retain(self, metadata: Mapping[str, Any]) -> bool:
        # A queued per-batch replacement remains valid if text storage is enabled later.
        # A queued append cannot be resumed once the bank stops retaining text.
        return self.update_mode == "append" or metadata.get("document_id") == self.document_id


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


class RetainPending(RuntimeError):
    """A worker still owns the submitted retain. Keep the plan and revisit it later."""


async def _child_statuses(conn: Any, bank_id: str, operation_id: str, expected: int) -> set[str]:
    children = await conn.fetch(
        f"""
        SELECT status FROM {fq_table("async_operations")}
        WHERE bank_id = $1 AND operation_type = 'retain'
          AND result_metadata::jsonb @> $2::jsonb
        """,
        bank_id,
        json.dumps({"parent_operation_id": operation_id}),
    )
    if not children or len(children) != expected:
        raise RuntimeError(f"Session retain {operation_id} has incomplete child receipts")
    return {child["status"] for child in children}


def _check_incomplete_batch(operation_id: str, parent: str, children: set[str]) -> None:
    # Cancellation commits before the best-effort update of the parent. A
    # pending aggregate does not prove any child can still run.
    states = children | {parent}
    for status in ("failed", "cancelled"):
        if status in states:
            raise RuntimeError(
                f"Session retain {operation_id} is {status}. Retry the retain explicitly before resuming sync."
            )
    if states - {"pending", "processing", "completed"}:
        raise RuntimeError(f"Session retain {operation_id} has no verifiable child receipt")


@dataclass(frozen=True)
class _SaveReceipt:
    status: str
    child_statuses: set[str]
    metadata: list[dict[str, Any]]

    def verify_documents(self, target: SaveTarget, operation_id: str) -> None:
        # The bank's document-text policy may have changed after submission.
        allowed = (target.base_document_id, batch_document_id(operation_id))
        if any(item.get("document_id") not in allowed for item in self.metadata):
            raise RuntimeError(f"Session retain {operation_id} has not confirmed the planned document")


def _complete_batch_indices(metadata: list[dict[str, Any]]) -> bool:
    count = len(metadata)
    indices = set()
    for item in metadata:
        index = item.get("sub_batch_index")
        total = item.get("total_sub_batches")
        if type(index) is not int or type(total) is not int:
            return False
        indices.add((index, total))
    return indices == {(i, count) for i in range(1, count + 1)}


async def _surviving_receipts(conn: Any, bank_id: str, operation_id: str) -> _SaveReceipt:
    """Older versions allowed the parent to expire while a save was still open."""
    children = await conn.fetch(
        f"""
        SELECT status, result_metadata FROM {fq_table("async_operations")}
        WHERE bank_id = $1 AND operation_type = 'retain'
          AND result_metadata::jsonb @> $2::jsonb
        """,
        bank_id,
        json.dumps({"parent_operation_id": operation_id}),
    )
    if not children:
        raise RuntimeError(f"Session retain {operation_id} has no durable receipt")
    metadata = [conn.parse_json(child["result_metadata"]) or {} for child in children]
    if not _complete_batch_indices(metadata):
        raise RuntimeError(f"Session retain {operation_id} has incomplete child receipts")
    return _SaveReceipt("pending", {child["status"] for child in children}, metadata)


async def _batch_receipt(conn: Any, bank_id: str, operation_id: str) -> _SaveReceipt:
    row = await conn.fetchrow(
        f"""
        SELECT status, result_metadata FROM {fq_table("async_operations")}
        WHERE operation_id = $1 AND bank_id = $2 AND operation_type = 'batch_retain'
        """,
        uuid.UUID(operation_id),
        bank_id,
    )
    if row is None:
        return await _surviving_receipts(conn, bank_id, operation_id)
    metadata = conn.parse_json(row["result_metadata"]) or {}
    is_batch = metadata.get("is_parent") or "num_sub_batches" in metadata
    if row["status"] == "completed" and not is_batch:
        return _SaveReceipt("completed", {"completed"}, [metadata])
    statuses = await _child_statuses(conn, bank_id, operation_id, metadata.get("num_sub_batches", 1))
    return _SaveReceipt(row["status"], statuses, [metadata])


async def require_save_receipt(conn: Any, bank_id: str, operation_id: str, target: SaveTarget) -> None:
    """Only completed work may release turns, even after an explicit retry."""
    receipt = await _batch_receipt(conn, bank_id, operation_id)
    receipt.verify_documents(target, operation_id)
    # A cancelled parent can outlive its last successful child.
    if receipt.child_statuses == {"completed"}:
        return
    _check_incomplete_batch(operation_id, receipt.status, receipt.child_statuses)
    if not all(target.matches_pending_retain(item) for item in receipt.metadata):
        raise RuntimeError(f"Session retain {operation_id} has not confirmed the planned document")
    raise RetainPending(f"Session retain {operation_id} is waiting for its children")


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


def build_save_batch_item(
    target: SaveTarget,
    turns: list[SessionTurn],
    context: SaveItemContext,
    saved_lines: Callable[[SessionTurn], list[SavedTurn]],
) -> dict[str, Any] | None:
    """Build a retain item from turns for the resolved target, or None if no lines remain."""
    lines = [line for turn in turns for line in saved_lines(turn)]
    if not lines:
        return None
    if target.include_header:
        # Identify the source document once, using the conversation's own time.
        lines.insert(0, SavedTurn(role="system", content=f"REF-ID: {target.document_id}", timestamp=lines[0].timestamp))
    return build_save_retain_item(target, lines, context)


def is_oracle(conn: Any) -> bool:
    return getattr(conn, "backend_type", "postgresql") == "oracle"


def lit(conn: Any, value: str) -> str:
    return OracleLiteralStr(value) if is_oracle(conn) else value


def lit_opt(conn: Any, value: str | None) -> str | None:
    return OracleLiteralStr(value) if is_oracle(conn) and value is not None else value


def lit_pair(conn: Any, bank_id: str, session_id: str) -> tuple[str, str]:
    if not is_oracle(conn):
        return bank_id, session_id
    return OracleLiteralStr(bank_id), OracleLiteralStr(session_id)


def session_update_binds(conn: Any) -> tuple[str, str]:
    """Both CASE branches must be CLOBs on Oracle, even for a short or null bind."""
    return ("TO_CLOB($3)", "TO_CLOB($15)") if is_oracle(conn) else ("$3::jsonb", "$15")


def goal_match_sql(conn: Any) -> str:
    """Compare goals ignoring run numbers. Oracle REGEXP_REPLACE returns a CLOB for a CLOB input."""
    if is_oracle(conn):
        goal = "JSON_VALUE(watch_state, '$.goal' RETURNING CLOB)"
        return (
            f"DBMS_LOB.COMPARE(regexp_replace({goal}, '[0-9]+', '#'), regexp_replace(TO_CLOB($3), '[0-9]+', '#')) = 0"
        )
    return "regexp_replace(watch_state->>'goal', '[0-9]+', '#', 'g') = regexp_replace($3, '[0-9]+', '#', 'g')"


async def _validate_session_ids(conn: Any, session_id: str, document_id: str) -> None:
    """Only multibyte IDs can fit the API limits but overflow Oracle BYTE columns."""
    if not is_oracle(conn):
        return
    lengths = {"SESSION_ID": len(session_id.encode()), "DOCUMENT_ID": len(document_id.encode())}
    if lengths["SESSION_ID"] <= 256 and lengths["DOCUMENT_ID"] <= 512:
        return
    # The schema may have been created with CHAR semantics. Keep those IDs usable.
    rows = await conn.fetch(
        "SELECT column_name, data_length FROM all_tab_columns "
        "WHERE owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') AND table_name = 'SESSIONS' "
        "AND column_name IN ('SESSION_ID', 'DOCUMENT_ID') AND char_used = 'B'"
    )
    for row in rows:
        name, limit = row["column_name"], row["data_length"]
        if lengths[name] > limit:
            raise OperationValidationError(f"{name.lower()} exceeds the Oracle limit of {limit} bytes", status_code=422)


async def session_insert_ids(
    conn: Any,
    bank_id: str,
    session_id: str,
    opts: SessionOptions | None,
) -> tuple[str, str, str]:
    document_id = opts.document_id if opts and opts.document_id else f"session:{session_id}"
    validate_save_ids(session_id, document_id)
    await _validate_session_ids(conn, session_id, document_id)
    return lit(conn, bank_id), lit(conn, session_id), lit(conn, document_id)


def merge_turn_feedback(
    feedback: dict[int, ThoughtFeedback],
    turn: SessionTurn,
    parse: Callable[[str], Mapping[int, ThoughtFeedback]],
) -> None:
    """Only assistant text can credit a thought. A used verdict wins across the batch."""
    if turn.role != "assistant" or not turn.content:
        return
    for number, verdict in parse(turn.content).items():
        if number not in feedback or verdict.verdict == "used":
            feedback[number] = verdict


def read_watcher_steps(events: list[W.Event], state: W.WatchState, seq: int, at: str) -> list[W.Passed]:
    """Sanitize raw message events and feed resulting watcher steps into session state."""
    passed: list[W.Passed] = []
    for raw_event in events:
        event = W.Event.model_validate(sanitize_value(raw_event.model_dump()))
        if (step := W.step_of(event)) is not None:
            passed += W.read_step(state, step, seq=seq, at=at)
    return passed


def mark_delivered(notes: list[ThoughtLog], at: datetime) -> list[ThoughtLog]:
    handed = [note for note in notes if note.delivered_at is None]
    for note in handed:
        note.delivered_at = at
    return handed


async def next_thought_number(conn: Any, bank_id: str) -> int:
    # Lock the bank so two sessions cannot take the same number. Removing the session
    # with the highest number still allows reuse until the bank owns a counter.
    await conn.fetchval(f"SELECT bank_id FROM {fq_table('banks')} WHERE bank_id = $1 FOR UPDATE", bank_id)
    return int(
        await conn.fetchval(
            f"SELECT COALESCE(MAX(last_thought_number), 0) + 1 FROM {fq_table('sessions')} WHERE bank_id = $1", bank_id
        )
    )
