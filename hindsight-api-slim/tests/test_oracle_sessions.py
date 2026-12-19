"""The sessions tests (test_sessions.py) on Oracle 23ai: the same scenarios, the other SQL dialect.

Marked `oracle`, so they run only with ORACLE_TEST_DSN set (see conftest's oracle_memory).
"""

import uuid

import pytest

from hindsight_api.engine.sessions.models import SessionAppendRequest, SessionMessage, SessionOptions
from tests import test_sessions as pg
from tests.oracle_wave4_support import oracle_bank, oracle_engine  # noqa: F401

pytestmark = pytest.mark.oracle


@pytest.fixture
def memory(oracle_memory):
    return oracle_memory


test_append_takes_each_message_once_and_a_retry_stores_nothing_twice = (
    pg.test_append_takes_each_message_once_and_a_retry_stores_nothing_twice
)
test_a_note_is_delivered_until_acked_and_never_repeated = pg.test_a_note_is_delivered_until_acked_and_never_repeated
test_a_turn_end_saves_the_unsaved_turns_into_the_document = pg.test_a_turn_end_saves_the_unsaved_turns_into_the_document
test_a_save_that_died_after_submitting_resubmits_the_same_operation = (
    pg.test_a_save_that_died_after_submitting_resubmits_the_same_operation
)
test_an_idle_session_saves_what_is_unsaved_and_document_off_never_does = (
    pg.test_an_idle_session_saves_what_is_unsaved_and_document_off_never_does
)
test_sessions_are_bank_scoped_and_listed_newest_first = pg.test_sessions_are_bank_scoped_and_listed_newest_first
test_a_check_waits_for_the_session_to_settle_on_a_queue = pg.test_a_check_waits_for_the_session_to_settle_on_a_queue
test_http_routes = pg.test_http_routes
test_notes_are_numbered_across_the_bank_and_found_by_number = (
    pg.test_notes_are_numbered_across_the_bank_and_found_by_number
)
test_turns_are_read_by_seq_in_pages = pg.test_turns_are_read_by_seq_in_pages
test_search_finds_turns_by_their_words_with_hatchery_filters = (
    pg.test_search_finds_turns_by_their_words_with_hatchery_filters
)


@pytest.mark.asyncio
async def test_uuid_message_retry_preserves_the_id_and_turn_end(oracle_bank, request_context):
    engine, backend, bank = oracle_bank
    message_id = str(uuid.uuid4())
    content = str(uuid.uuid4()).upper()
    request = SessionAppendRequest(
        session=SessionOptions(document=False, thoughts=False),
        messages=[SessionMessage(id=message_id, role="user", content=content)],
        turn_end=True,
    )
    for _ in range(2):
        await engine.sessions.append(bank, "retry", request, request_context=request_context)
    page = await engine.sessions.read_turns(bank, "retry", request_context=request_context)
    assert [(t.id, t.content) for t in page.items] == [(message_id, content)]
    async with backend.acquire() as conn:
        assert await engine.sessions.turns.message_id_at(conn, bank, "retry", 1) == message_id
        row = await conn.fetchrow(
            "SELECT message_count, turns_since_save, last_turn_end FROM sessions WHERE bank_id=$1 AND session_id=$2",
            bank,
            "retry",
        )
        assert row and (row["message_count"], row["turns_since_save"], row["last_turn_end"]) == (1, 1, message_id)
