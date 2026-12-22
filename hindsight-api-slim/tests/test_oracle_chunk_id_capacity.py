"""Oracle must persist chunk keys after separator escaping, including session batch IDs."""

import uuid
from typing import Any

import pytest

from hindsight_api.engine.chunk_ids import build_chunk_id
from hindsight_api.engine.response_models import ID_MAX_BYTES
from tests.session_regression_helpers import BankSessions, TurnSpec, set_env


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_session_batch_with_escaped_bank_id(
    oracle_memory: Any, request_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    bank_id = uuid.uuid4().hex.ljust(ID_MAX_BYTES, "_")
    bank = BankSessions(oracle_memory, bank_id, request_context)
    try:
        await bank.set_document_text(False)
        await bank.save_turn(TurnSpec("s1", "m1", "Alice leads the Orion project in Berlin."))
        [document] = await bank.documents()
        chunk_id = build_chunk_id(bank_id, document["id"], 0)
        assert len(chunk_id) > 512
        chunks = await oracle_memory.list_document_chunks(
            bank_id=bank_id, document_id=document["id"], request_context=request_context
        )
        assert chunks["items"][0]["chunk_id"] == chunk_id
        await bank.assert_no_raw_text(document["id"])
        units = await bank.units(document["id"])
        assert units
        assert await bank.save_plan("s1") is None
    finally:
        await oracle_memory.delete_bank(bank_id, request_context=request_context)
