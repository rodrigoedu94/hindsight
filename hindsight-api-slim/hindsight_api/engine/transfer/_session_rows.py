"""Remap references from exported sessions to the restored documents and memory units."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any


def _remapped_document_id(row: dict, document_id_map: dict[str, str]) -> str | None:
    """The target's id for the document this row belongs to.

    Unchanged unless the import wrote the document under a fresh id (``new-id``).
    """
    document_id = row.get("document_id")
    if not isinstance(document_id, str):
        return None
    return document_id_map.get(document_id, document_id)


def _decode_json_object(value: Any) -> Any:
    """Accept decoded JSONB values and one or more serialized JSON layers."""
    for _ in range(3):
        if not isinstance(value, str):
            return value
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value
        value = decoded
    return value


def _remap_id_list(values: Any, id_map: dict[str, str]) -> list[Any] | None:
    """Return a copy of ``values`` with mapped string ids replaced, or ``None`` if unchanged."""
    if not isinstance(values, list) or not id_map:
        return None
    remapped = [id_map.get(v, v) if isinstance(v, str) else v for v in values]
    return remapped if remapped != values else None


def _remap_watch_state(row: dict, unit_id_map: dict[str, str] | None) -> None:
    """Rewrite ``watch_state.sent_memories`` on a restored session row when units were remapped."""
    if not unit_id_map:
        return
    watch_state = _decode_json_object(row.get("watch_state"))
    if not isinstance(watch_state, dict):
        return
    remapped = _remap_id_list(watch_state.get("sent_memories"), unit_id_map)
    if remapped is not None:
        watch_state["sent_memories"] = remapped
        row["watch_state"] = watch_state


def _imported_sessions(
    rows: Iterable[dict],
    document_id_map: dict[str, str],
    unit_id_map: dict[str, str] | None = None,
) -> Iterator[dict]:
    """Session rows as the copy should hold them: saving into the document the import wrote, with
    nothing in flight and any watcher memory references remapped to the replayed units.

    A planned save (``save_plan``) names a retain operation of the source bank, and a running check
    or a settle timer (``checking_since``, ``pending_since``) is the source worker's — like the
    in-flight operations in :func:`_finished_operations`, that work belongs to the bank that was
    exported. The copy plans its next save from its buffer afresh.
    """
    for row in rows:
        row["document_id"] = _remapped_document_id(row, document_id_map)
        row["save_plan"] = None
        row["checking_since"] = None
        row["pending_since"] = None
        _remap_watch_state(row, unit_id_map)
        yield row


def _remap_reference(entry: Any, key: str, id_map: dict[str, str]) -> bool:
    """Replace a known string reference and preserve unknown or malformed entries."""
    if not isinstance(entry, dict):
        return False
    source_id = entry.get(key)
    if not isinstance(source_id, str) or source_id not in id_map:
        return False
    entry[key] = id_map[source_id]
    return True


def _remap_trace_memory_ids(trace: Any, unit_id_map: dict[str, str]) -> bool:
    """Rewrite every memory reference, including repeated mentions of a unit."""
    memories = trace.get("memories") if isinstance(trace, dict) else None
    if not isinstance(memories, list):
        return False
    changed = False
    for entry in memories:
        if _remap_reference(entry, "id", unit_id_map):
            changed = True
    return changed


def _remap_session_moment_payload(
    payload: dict[str, Any],
    unit_id_map: dict[str, str],
    document_id_map: dict[str, str],
) -> bool:
    """Rewrite memory-unit and document references in a ``session_moments`` ``record`` or ``thought`` payload."""
    changed = False
    remapped_ids = _remap_id_list(payload.get("memory_ids"), unit_id_map)
    if remapped_ids is not None:
        payload["memory_ids"] = remapped_ids
        changed = True
    if _remap_trace_memory_ids(payload.get("trace"), unit_id_map):
        changed = True
    if _remap_reference(payload.get("source"), "document_id", document_id_map):
        changed = True
    return changed


def _imported_session_moments(
    rows: Iterable[dict],
    unit_id_map: dict[str, str],
    document_id_map: dict[str, str],
) -> Iterator[dict]:
    """Session moments with memory-unit and document references remapped to the replayed target ids."""
    if not (unit_id_map or document_id_map):
        yield from rows
        return
    for row in rows:
        for column in ("record", "thought"):
            payload = _decode_json_object(row.get(column))
            if isinstance(payload, dict) and _remap_session_moment_payload(payload, unit_id_map, document_id_map):
                row[column] = payload
        yield row
