"""Contract tests for session document IDs, append targets and ownership."""

import uuid
from typing import Any

import pytest

from hindsight_api.engine.sessions.saving import (
    BATCH_DOCUMENT_ID_PREFIX,
    batch_document_id,
    is_session_unit,
    resolve_save_target,
)


def test_batch_document_id_and_unit_ownership_rules() -> None:
    """Opaque batch IDs and provenance checks reject lookalike external documents and sibling sessions."""
    op1 = str(uuid.uuid4())
    op2 = str(uuid.uuid4())
    batch1 = batch_document_id(op1)
    assert batch1 == f"{BATCH_DOCUMENT_ID_PREFIX}{op1}"
    assert batch1 != batch_document_id(op2)
    with pytest.raises(ValueError):
        batch_document_id("not-a-uuid")

    assert is_session_unit({"document_id": "session:s1"}, session_id="s1", base_document_id="session:s1")
    assert is_session_unit(
        {"document_id": "session:s1", "metadata": {"session_id": "s1"}},
        session_id="s1",
        base_document_id="session:s1",
    )
    assert not is_session_unit(
        {"document_id": "session:s1", "metadata": {"session_id": "s2"}},
        session_id="s1",
        base_document_id="session:s1",
    )

    own_batch = {
        "document_id": batch1,
        "metadata": {"session_id": "s1", "session_document_id": "session:s1", "session_batch_operation_id": op1},
    }
    assert is_session_unit(own_batch, session_id="s1", base_document_id="session:s1")
    assert not is_session_unit(own_batch, session_id="s2", base_document_id="session:s1")
    assert not is_session_unit(own_batch, session_id="s1", base_document_id="custom:other")

    lookalikes: list[dict[str, Any] | None] = [
        {"document_id": batch1},
        {"document_id": batch1, "metadata": {"session_id": "s1"}},
        {
            "document_id": batch1,
            "metadata": {"session_id": "s1", "session_document_id": "session:s1", "session_batch_operation_id": op2},
        },
        {"document_id": "session:s1:turns:1-1", "metadata": {"session_id": "s1:turns:1-1"}},
        {"document_id": "chat:notes", "metadata": {"session_id": "s1"}},
        None,
    ]
    for unit in lookalikes:
        assert not is_session_unit(unit, session_id="s1", base_document_id="session:s1")


def test_legacy_main_document_accepts_null_metadata_but_batches_require_provenance() -> None:
    main = {"document_id": "chat:notes", "metadata": None}
    assert is_session_unit(main, session_id="s1", base_document_id="chat:notes")
    batch = batch_document_id(str(uuid.uuid4()))
    assert not is_session_unit({"document_id": batch, "metadata": None}, session_id="s1", base_document_id=batch)
    assert not is_session_unit({"document_id": batch}, session_id="s1", base_document_id=batch)


@pytest.mark.parametrize("contaminant", ["", "\x01", "\x00", "\x7f", "\ud800"])
def test_saved_batch_id_is_not_an_append_target_for_a_legacy_session(contaminant: str) -> None:
    existing = batch_document_id(str(uuid.uuid4())) + contaminant
    new_op = str(uuid.uuid4())
    target = resolve_save_target(existing, saved_seq=9, operation_id=new_op, store_document_text=True)
    assert target.document_id == batch_document_id(new_op)
    assert target.base_document_id == existing
    assert target.update_mode == "replace"
    assert target.include_header
