"""The sessions tests (test_sessions.py) on Oracle 23ai: the same scenarios, the other SQL dialect.

Marked `oracle`, so they run only with ORACLE_TEST_DSN set (see conftest's oracle_memory).
"""

import json
import uuid
from unittest.mock import AsyncMock

import pytest

from hindsight_api.config import get_config
from hindsight_api.engine.db.oracle import OracleLiteralStr
from hindsight_api.engine.memory_engine import MentalModelRefreshError
from hindsight_api.engine.sessions.models import MAX_EVENT_TEXT, SessionAppendRequest, SessionMessage, SessionOptions
from tests import test_mental_model_scheduled_refresh as refresh
from tests import test_session_sync_retry as sync_retry
from tests import test_sessions as pg
from tests import test_sessions_metering_and_activity as v14
from tests import test_sessions_watcher_checks as watcher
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
test_sync_backend_saves_short_session_without_a_followup = (
    sync_retry.test_sync_backend_saves_short_session_without_a_followup
)
test_sync_backend_drains_capped_batches = sync_retry.test_sync_backend_drains_capped_batches
test_retry_after_saved_turns_are_dropped = (
    pg.test_a_batch_resent_after_its_turns_were_saved_and_dropped_is_not_stored_again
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
    await _assert_turn_end_retry(oracle_bank, request_context, str(uuid.uuid4()))


@pytest.mark.asyncio
async def test_multibyte_turn_end_retry(oracle_bank, request_context):
    # 256 characters, 1024 bytes on AL32UTF8. The turn marker must fit the same id as the turn.
    await _assert_turn_end_retry(oracle_bank, request_context, "🌍" * 256)


async def _assert_turn_end_retry(oracle_bank, request_context, message_id):
    engine, backend, bank = oracle_bank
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


@pytest.mark.asyncio
async def test_retention_keeps_recent_and_unsaved_turns(oracle_bank, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from hindsight_api.engine import maintenance, retention

    engine, backend, bank = oracle_bank
    past = datetime.now(timezone.utc) - timedelta(days=10)
    cutoff = past + timedelta(days=3)
    async with backend.acquire() as conn:
        for sid, settings in [("saved", '{"document":true}'), ("off", '{"document":false}')]:
            await conn.execute(
                "INSERT INTO sessions (bank_id, session_id, document_id, settings, saved_seq) VALUES ($1,$2,$3,$4,1)",
                bank,
                sid,
                f"doc-{sid}",
                settings,
            )
            for seq in (1, 2, 3):
                stamp = past if seq < 3 else datetime.now(timezone.utc)
                await conn.execute(
                    "INSERT INTO session_turns (bank_id, session_id, seq, role, created_at, message_id) "
                    "VALUES ($1,$2,$3,'user',$4,$5)",
                    bank,
                    sid,
                    seq,
                    stamp,
                    f"m{seq}",
                )
                await conn.execute(
                    "INSERT INTO session_moments (bank_id, session_id, seq, at, record) VALUES ($1,$2,$3,$4,'{}')",
                    bank,
                    sid,
                    seq,
                    stamp,
                )

    monkeypatch.setattr(retention, "BATCH_SIZE", 2)
    loop = maintenance.MaintenanceLoop(engine)
    await loop._oracle_retention.purge("session_turns", "created_at", cutoff)
    await loop._oracle_retention.purge("session_moments", "at", cutoff)
    async with backend.acquire() as conn:
        rows = await conn.fetch(
            "SELECT session_id, seq FROM session_turns WHERE bank_id=$1 ORDER BY session_id, seq", bank
        )
        assert [(row["session_id"], row["seq"]) for row in rows] == [("off", 3), ("saved", 2), ("saved", 3)]
        rows = await conn.fetch("SELECT seq FROM session_moments WHERE bank_id=$1", bank)
        assert [r["seq"] for r in rows] == [3, 3]


async def _save_two_turns_per_bank(backend, banks, now):
    from datetime import timedelta

    own = {"long": 60, "forever": 0, "short": 2}
    async with backend.acquire() as conn:
        for name in banks:
            days = own.get(name)
            config = "{}" if days is None else json.dumps({"session_retention_days": days})
            await conn.execute(
                "INSERT INTO banks (bank_id, name, config) VALUES ($1,$2,$3)",
                OracleLiteralStr(banks[name]),
                name,
                config,
            )
            await conn.execute(
                "INSERT INTO sessions (bank_id, session_id, document_id, settings, saved_seq) VALUES ($1,'s','d',$2,1)",
                OracleLiteralStr(banks[name]),
                '{"document":true}',
            )
            for seq in (1, 2):
                await conn.execute(
                    "INSERT INTO session_turns (bank_id, session_id, seq, role, created_at, message_id) "
                    "VALUES ($1,'s',$2,'user',$3,$4)",
                    OracleLiteralStr(banks[name]),
                    seq,
                    now - timedelta(days=3 if name == "short" else 30),
                    f"m{seq}",
                )


async def _sweep_windows(engine, retention, now, tenant_keeps_sessions):
    from types import SimpleNamespace

    from hindsight_api.engine import retention as policy

    if not tenant_keeps_sessions:
        await retention._run_schema(get_config().database_schema, now, 7)
        return
    with pytest.MonkeyPatch.context() as patch:
        v14._tenant_keeps_sessions(engine, patch)
        patch.setattr(policy, "_get_raw_config", lambda: SimpleNamespace(session_retention_days=7))
        await retention.run(get_config())


async def _turns_kept_by_a_sweep(
    oracle_bank, *, bank_days: AsyncMock | None = None, tenant_keeps_sessions: bool = False
) -> dict[str, list[int]]:
    """Two turns per bank, both past the server's 7 days or the bank's own 2, and only the first saved.

    ``bank_days`` answers the sweep's first read of the banks' windows, taken before they got the ones they have.
    """
    from datetime import datetime, timezone

    from hindsight_api.engine import maintenance

    engine, backend, _ = oracle_bank
    # Its own sweep starts at a random moment, and each sweep skips the rows the other has locked.
    await engine._maintenance_loop.stop()
    now = datetime.now(timezone.utc)
    banks = {name: str(uuid.uuid4()) for name in ("long", "forever", "short", "server")}
    await _save_two_turns_per_bank(backend, banks, now)
    try:
        retention = maintenance.MaintenanceLoop(engine)._oracle_retention
        if bank_days is not None:
            bank_days.return_value = {banks[name]: days for name, days in bank_days.return_value.items()}
            retention._bank_days = bank_days
        await _sweep_windows(engine, retention, now, tenant_keeps_sessions)
        kept = {}
        async with backend.acquire() as conn:
            for name, bank in banks.items():
                rows = await conn.fetch(
                    "SELECT seq FROM session_turns WHERE bank_id=$1 ORDER BY seq", OracleLiteralStr(bank)
                )
                kept[name] = [r["seq"] for r in rows]
        return kept
    finally:
        async with backend.acquire() as conn:
            for bank in banks.values():
                for table in ("session_turns", "sessions", "banks"):
                    await conn.execute(f"DELETE FROM {table} WHERE bank_id=$1", OracleLiteralStr(bank))


@pytest.mark.asyncio
async def test_each_bank_keeps_its_sessions_for_its_own_retention(oracle_bank):
    kept = await _turns_kept_by_a_sweep(oracle_bank)
    assert kept == {"long": [1, 2], "forever": [1, 2], "short": [2], "server": [2]}

    kept = await _turns_kept_by_a_sweep(oracle_bank, tenant_keeps_sessions=True)
    assert kept == {"long": [1, 2], "forever": [1, 2], "short": [2], "server": [1, 2]}


@pytest.mark.asyncio
async def test_a_bank_created_while_the_sweep_runs_keeps_its_sessions(oracle_bank):
    # The short window waits for the next sweep. The longer ones are not cut to the server's.
    kept = await _turns_kept_by_a_sweep(oracle_bank, bank_days=AsyncMock(return_value={}))
    assert kept == {"long": [1, 2], "forever": [1, 2], "short": [1, 2], "server": [2]}


@pytest.mark.asyncio
async def test_a_window_extended_while_the_sweep_runs_is_kept(oracle_bank):
    read_first = AsyncMock(return_value=dict.fromkeys(("long", "forever", "short", "server"), 2))
    kept = await _turns_kept_by_a_sweep(oracle_bank, bank_days=read_first)
    assert kept == {"long": [1, 2], "forever": [1, 2], "short": [2], "server": [2]}


@pytest.mark.asyncio
async def test_pages_of_a_bank_named_with_a_uuid(oracle_bank, request_context):
    from hindsight_api.extensions import OperationValidationError

    engine, backend, _ = oracle_bank
    bank = str(uuid.uuid4())
    try:
        folder = await engine.create_page_folder(bank, "Folder", request_context=request_context)
        child = await engine.create_page_folder(bank, "Child", parent_id=folder["id"], request_context=request_context)
        page = await engine.create_page(bank, "Orders", "Orders?", "text", request_context=request_context)
        assert await engine.create_page(bank, "ORDERS", "Again?", "text", request_context=request_context) is None
        other = await engine.create_page(bank, "Refunds", "Refunds?", "text", request_context=request_context)
        with pytest.raises(OperationValidationError, match="already exists"):
            await engine.update_page_node(bank, other["id"], name="orders", request_context=request_context)
        with pytest.raises(ValueError, match="own subtree"):
            await engine.update_page_node(bank, folder["id"], parent_id=child["id"], request_context=request_context)
        nodes = await engine.list_page_nodes(bank, request_context=request_context)
        assert {n["id"] for n in nodes} == {folder["id"], child["id"], page["id"], other["id"]}
        async with backend.acquire() as conn, conn.transaction():
            # The row every tree writer locks: no row would mean no lock.
            assert await conn.fetchrow("SELECT bank_id FROM banks WHERE bank_id = $1 FOR NO KEY UPDATE", bank)
            assert await conn.fetchval("SELECT COUNT(*) FROM banks WHERE bank_id = ANY($1::text[])", [bank]) == 1
    finally:
        await engine.delete_bank(bank, request_context=request_context)


@pytest.mark.asyncio
async def test_statistics_are_left_to_the_database_when_the_user_is_not_the_owner(oracle_bank):
    from hindsight_api.engine.db._oracle_helpers import gather_oracle_table_stats

    _, backend, _ = oracle_bank
    async with backend.acquire() as conn:
        owner = await conn.fetchval("SELECT SYS_CONTEXT('USERENV','CURRENT_SCHEMA') FROM dual")
        await conn.execute("ALTER SESSION SET CURRENT_SCHEMA = SYS")
        try:
            await gather_oracle_table_stats(conn, ["dual"], timeout=30.0)
        finally:
            await conn.execute(f"ALTER SESSION SET CURRENT_SCHEMA = {owner}")
        await gather_oracle_table_stats(conn, ["session_turns"], timeout=30.0)


async def _insert_mental_model(backend, bank, mid) -> None:
    async with backend.acquire() as conn:
        await conn.execute(
            "INSERT INTO mental_models (id,bank_id,subtype,name,description,source_query,content) "
            "VALUES ($1,$2,'pinned','example','description','query','text')",
            OracleLiteralStr(mid),
            bank,
        )


@pytest.mark.asyncio
async def test_uuid_model_pause_records_failure(oracle_bank):
    engine, backend, bank = oracle_bank
    mid = str(uuid.uuid4())
    await _insert_mental_model(backend, bank, mid)
    await engine._pause_automatic_refresh(bank, mid)
    async with backend.acquire() as conn:
        assert (
            await conn.fetchval(
                "SELECT last_refresh_failed_at FROM mental_models WHERE id=$1 AND bank_id=$2",
                OracleLiteralStr(mid),
                bank,
            )
            is not None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "paused"), [(400, True), (503, False)])
async def test_the_last_failed_refresh_pauses_only_when_permanent(oracle_bank, monkeypatch, status, paused):
    engine, backend, bank = oracle_bank
    mid = f"mm-{uuid.uuid4().hex}"
    await _insert_mental_model(backend, bank, mid)

    async def fail(*args, **kwargs):
        raise refresh._reflect_tool_failure(refresh._ProviderStatusError(status))

    monkeypatch.setattr(engine, "_execute_mental_model_refresh", fail)
    task = {
        "type": "refresh_mental_model",
        "bank_id": bank,
        "mental_model_id": mid,
        "_retry_count": get_config().worker_max_retries,
    }
    with pytest.raises(MentalModelRefreshError):
        await engine.execute_task(task)
    assert await engine._automatic_refresh_paused(bank, mid) is paused


@pytest.mark.asyncio
async def test_session_search_number_boundaries(oracle_bank, request_context) -> None:
    engine, backend, bank = oracle_bank
    await pg._assert_session_number_search(engine, bank, request_context)

    # Only Oracle can store this number. Keep it out of the shared PostgreSQL data.
    async with backend.acquire() as conn, conn.transaction():
        await conn.execute(
            "UPDATE session_moments SET thought_number = $1 WHERE bank_id = $2 AND session_id = $3",
            9_999_999_999,
            bank,
            "last-note",
        )
    page = await engine.sessions.list(bank, q="#9999999999", request_context=request_context)
    assert (page.total, page.totals.thought_count) == (1, 1)
    assert [item.session_id for item in page.items] == ["last-note"]


@pytest.mark.asyncio
async def test_large_oracle_session_turns_round_trip(oracle_bank):
    from datetime import datetime, timezone

    from hindsight_api.engine.sessions.models import ToolTurn, UserTurn

    engine, backend, bank = oracle_bank
    sid = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    text = "🍇" * MAX_EVENT_TEXT
    turns = [
        UserTurn(id="m1", role="user", at=now, seq=1, content="short"),
        UserTurn(id="m2", role="user", at=now, seq=2, content=text),
        ToolTurn(id="m3", role="tool", at=now, seq=3, content=text, tool_call_id="c1"),
    ]
    async with backend.acquire() as conn, conn.transaction():
        await engine.sessions.turns.append(conn, bank, sid, turns, index_tool_output=False)
    page = await engine.sessions.turns.read(bank, sid, from_seq=1, to_seq=None, limit=10)
    assert page == turns


test_the_file_a_request_points_to_has_its_own_column_and_is_not_rewritten_with_the_state = (
    watcher.test_the_file_a_request_points_to_has_its_own_column_and_is_not_rewritten_with_the_state
)
test_activity_times_the_prompts_and_thoughts_of_the_bank_or_one_session = (
    v14.test_activity_times_the_prompts_and_thoughts_of_the_bank_or_one_session
)
