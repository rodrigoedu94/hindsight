import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import pytest_asyncio

from hindsight_api.engine.response_models import LLMCallTrace, ReflectResult, TokenUsage
from hindsight_api.engine.sessions.models import SessionAppendRequest, SessionMessage, SessionOptions
from hindsight_api.engine.sessions.turns import TurnSearch
from hindsight_api.extensions import OperationValidatorExtension, ValidationResult
from tests.session_regression_helpers import set_env as _env
from tests.session_regression_helpers import use_queue
from tests.session_test_helpers import (
    _bank,
    _edit,
    _record_retains,
    _reflect_stub,
    _req,
    _turn_seqs,
    disable_decision_model,
    pin_sessions_enabled,
)


@pytest.fixture(autouse=True)
def _no_decision_model(request, monkeypatch):
    """No decision model unless a test sets one: a written note then goes out, whatever the env says."""
    disable_decision_model(request, monkeypatch)


@pytest.fixture(autouse=True)
def _fresh_config(monkeypatch):
    """Sessions on (the default, pinned against a developer .env), and a fresh config after each test."""
    yield from pin_sessions_enabled(monkeypatch)


@pytest_asyncio.fixture
async def memory(memory, request_context, monkeypatch):
    made: list[str] = []
    new_bank = _bank

    def tracked_bank() -> str:
        made.append(new_bank())
        return made[-1]

    monkeypatch.setitem(globals(), "_bank", tracked_bank)
    yield memory
    monkeypatch.undo()
    for bank_id in made:
        await memory.delete_bank(bank_id, request_context=request_context)


async def test_a_new_session_with_the_same_request_still_hears_what_an_earlier_one_set_aside(
    memory, request_context, monkeypatch
):
    """Sessions are independent: what one set aside never mutes a note in another, same request or not."""
    bank, s = _bank(), memory.sessions
    note, memory_id = "Before you touch runs/: they are outside the cleanup rules.", str(uuid.uuid4())
    job = "You are running the scheduled job 'disk-guard'. Read JOB.md and do what it says. Write runs/1/summary.md."
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(note, [memory_id])], []))
    await s.append(
        bank,
        "run1",
        _req({"id": "1", "role": "user", "text": job}, thoughts=True, document=False),
        request_context=request_context,
    )
    [first] = (await s.get(bank, "run1", request_context=request_context)).thoughts
    aside = f"> 🧠 Hindsight thought #{first.number} — runs/ rules; no change: other task."
    await s.append(bank, "run1", _req({"id": "a", "role": "assistant", "text": aside}), request_context=request_context)

    calls: list[dict] = []
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([(note, [memory_id])], calls))
    await s.append(
        bank,
        "run2",
        _req({"id": "1", "role": "user", "text": job}, thoughts=True, document=False),
        request_context=request_context,
    )

    assert [t.text for t in (await s.get(bank, "run2", request_context=request_context)).thoughts] == [note]
    assert note not in calls[0]["context"], "the check is not told another session's set-aside notes"


async def test_retention_asks_a_store_that_keeps_turns_for_what_the_sql_would_delete(
    memory, request_context, monkeypatch
):
    """A bank whose turns its memories store keeps is out of reach of the SQL: the sweep asks the
    store, per bank, for each session's bound — its saved seq, or every turn when it keeps no
    document — and the same cutoff."""
    from datetime import datetime, timedelta, timezone

    from hindsight_api.engine import maintenance

    use_queue(memory, monkeypatch)
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "1")
    _record_retains(memory, monkeypatch)
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("", [])], []))
    bank, s = _bank(), memory.sessions
    ask = {"id": "1", "role": "user", "text": "Fix the rounding bug in pay/rounding.py please"}
    await s.append(
        bank, "saves", _req(ask, {"kind": "turn_end"}, thoughts=True, document=True), request_context=request_context
    )
    _env(monkeypatch, "HINDSIGHT_API_SESSION_SAVE_EVERY_TURNS", "10")
    await s.append(
        bank, "saves", _req({"id": "2", "role": "user", "text": "and the footer"}), request_context=request_context
    )
    await s.append(
        bank, "no-doc", _req({"id": "1", "role": "user", "text": "hi"}, document=False), request_context=request_context
    )

    asked: list[tuple[str, datetime, dict[str, int]]] = []

    class Store:  # the one call the sweep makes
        async def expire(self, bank_id, before, sessions):
            asked.append((bank_id, before, sessions))

    from hindsight_api.engine.memories import get_memories

    monkeypatch.setattr(
        type(get_memories()), "session_turn_store", lambda self, b: Store() if b == bank else None, raising=False
    )
    await maintenance.MaintenanceLoop(memory)._expire_store_turns(7)

    [(got_bank, before, sessions)] = asked
    assert got_bank == bank
    assert sessions == {"saves": 1, "no-doc": maintenance._EVERY_TURN}
    assert abs(before - (datetime.now(timezone.utc) - timedelta(days=7))) < timedelta(minutes=1)


def test_a_trace_step_carries_tokens_only_for_an_llm_call_reflect_billed():
    """Reflect's trace records 0 tokens for a decision-model call and a failed turn: the step says
    nothing (None) rather than "billed 0"."""
    from hindsight_api.engine.sessions.service import _trace_steps

    result = ReflectResult(
        text="",
        abstained=True,
        based_on={},
        usage=TokenUsage(input_tokens=940, output_tokens=65, total_tokens=1005),
        llm_trace=[
            LLMCallTrace(scope="round_query", duration_ms=3, started_at_ms=1, input_tokens=40, output_tokens=5),
            LLMCallTrace(scope="decision_prune", duration_ms=2, started_at_ms=2),
            LLMCallTrace(scope="agent_2_err", duration_ms=9, started_at_ms=3),
            LLMCallTrace(scope="closing_done", duration_ms=7, started_at_ms=4, input_tokens=900, output_tokens=60),
        ],
    )

    assert [(st.kind, st.input_tokens, st.output_tokens) for st in _trace_steps(result)] == [
        ("round_query", 40, 5),
        ("decision_prune", None, None),
        ("agent_2_err", None, None),
        ("closing_done", 900, 60),
    ]


def test_a_check_start_read_back_without_a_timezone_is_utc():
    # Oracle returns TIMESTAMP WITH TIME ZONE naive (in UTC): reading a session mid-check failed
    # with "can't subtract offset-naive and offset-aware datetimes".
    from hindsight_api.engine.sessions.service import _checking

    now = datetime.now(timezone.utc)
    assert _checking(False, now.replace(tzinfo=None))
    assert not _checking(False, (now - timedelta(days=1)).replace(tzinfo=None))
    assert _checking(False, now) and not _checking(False, None)


class _RecordingValidator(OperationValidatorExtension):
    """The session hooks a deployment meters by, recorded; every gate allows (the base's defaults)."""

    def __init__(self) -> None:
        super().__init__({})
        self.appended: list[Any] = []
        self.searched: list[Any] = []

    async def validate_retain(self, ctx):
        return ValidationResult.accept()

    async def validate_recall(self, ctx):
        return ValidationResult.accept()

    async def validate_reflect(self, ctx):
        return ValidationResult.accept()

    async def on_session_turns_appended(self, result) -> None:
        self.appended.append(result)

    async def on_session_search_complete(self, result) -> None:
        self.searched.append(result)


async def test_a_check_is_its_own_operation_to_the_validator(memory, request_context, monkeypatch):
    """The check runs with an internal context, so the validator is told what it is: `session_check`,
    not a caller's reflect, and a deployment can gate or meter it apart."""
    from hindsight_api.engine.sessions.service import SESSION_CHECK_OPERATION

    calls: list[dict] = []
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub([("", [])], calls))
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}, thoughts=True, document=False),
        request_context=request_context,
    )
    assert [c["_validator_operation"] for c in calls] == [SESSION_CHECK_OPERATION] == ["session_check"]
    # The model still sees a reflect: the LLM label (model choice, call names) is untouched.
    assert all("_operation_label" not in c for c in calls)


async def test_a_check_the_validator_refuses_is_skipped_not_failed(memory, request_context, monkeypatch):
    """A refused check (out of credit, say) is no failure: it is `skipped: <reason>`, not counted as
    checked, and the session goes on."""
    from hindsight_api.extensions import OperationValidationError

    async def refused(**kwargs):
        raise OperationValidationError("insufficient credits", 402)

    monkeypatch.setattr(memory, "reflect_async", refused)
    bank, s = _bank(), memory.sessions
    await s.append(
        bank,
        "s1",
        _req({"id": "1", "role": "user", "text": "Fix the rounding in pay/rounding.py"}, thoughts=True, document=False),
        request_context=request_context,
    )
    detail = await s.get(bank, "s1", request_context=request_context)
    assert detail.outcomes == {"skipped: insufficient credits": 1}
    assert detail.checked_count == 0 and detail.thoughts == []


async def test_the_validator_is_told_what_appended_turns_weigh(memory, request_context, monkeypatch):
    """After an append commits, on_session_turns_appended gets the new turns' range and their tokens:
    text plus each tool call's name and arguments. A retried append that adds nothing does not fire,
    and a system message (no turn) weighs nothing."""
    from hindsight_api.engine.sessions.models import ToolCall
    from hindsight_api.engine.token_encoding import count_tokens

    validator = _RecordingValidator()
    monkeypatch.setattr(memory, "_operation_validator", validator)
    bank, s = _bank(), memory.sessions
    call = ToolCall.model_validate(
        {"id": "t1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path": "a.py"}'}}
    )
    req = SessionAppendRequest(
        messages=[
            SessionMessage(id="0", role="system", content="you are a coding agent"),
            SessionMessage(id="1", role="user", content="fix the rounding bug"),
            SessionMessage(id="2", role="assistant", content="reading it", tool_calls=[call]),
        ],
        session=SessionOptions(document=False),
    )
    await s.append(bank, "s1", req, request_context=request_context)
    await s.append(bank, "s1", req, request_context=request_context)  # a retry: nothing new

    [got] = validator.appended
    want = count_tokens("fix the rounding bug") + count_tokens("reading it") + count_tokens('Read{"file_path": "a.py"}')
    assert (got.bank_id, got.session_id, got.turns, got.from_seq, got.to_seq) == (bank, "s1", 2, 1, 2)
    assert got.tokens == want and got.request_context is request_context


async def test_a_failing_append_hook_does_not_fail_the_append(memory, request_context, monkeypatch):
    validator = _RecordingValidator()

    async def boom(result):
        raise RuntimeError("meter down")

    validator.on_session_turns_appended = boom
    monkeypatch.setattr(memory, "_operation_validator", validator)
    bank, s = _bank(), memory.sessions
    await s.append(bank, "s1", _req({"id": "1", "role": "user", "text": "hi"}), request_context=request_context)
    assert [seq for seq, _ in await _turn_seqs(memory, bank, "s1")] == [1]


async def test_the_validator_is_told_a_session_search_ran(memory, request_context, monkeypatch):
    bank, s = _bank(), memory.sessions
    await s.append(
        bank, "s1", _req({"id": "1", "role": "user", "text": "the invoice rounding"}), request_context=request_context
    )
    validator = _RecordingValidator()
    monkeypatch.setattr(memory, "_operation_validator", validator)
    found = await s.search(bank, TurnSearch(query="rounding", limit=10), request_context=request_context)
    [got] = validator.searched
    assert (got.bank_id, got.query, got.result_count) == (bank, "rounding", len(found.hits)) and found.hits


async def _age_session_rows(memory, bank: str, days: int) -> None:
    # Backdates the bank's rows directly: no API sets when a turn was stored, and the sweep keys on it.
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        await conn.execute(
            f"UPDATE session_turns SET created_at = now() - interval '{days} days' WHERE bank_id = $1", bank
        )
        await conn.execute(f"UPDATE session_moments SET at = now() - interval '{days} days' WHERE bank_id = $1", bank)


async def test_a_bank_keeps_its_sessions_for_its_own_retention(memory, request_context):
    """session_retention_days is per bank: a bank that keeps 60 days keeps 30-day-old turns the
    server's 7 days would remove; a bank set to 0 keeps them forever; one set to 2 loses 3-day-old
    turns the server would keep; a bank with no value of its own follows the server."""
    from hindsight_api.engine.maintenance import MaintenanceLoop

    s = memory.sessions
    banks = {"long": _bank(), "forever": _bank(), "short": _bank(), "server": _bank()}
    for name, bank in banks.items():
        await s.append(
            bank, "s1", _req({"id": "1", "role": "user", "text": "hi"}, document=False), request_context=request_context
        )
    await memory.update_bank_config(banks["long"], {"session_retention_days": 60}, request_context=request_context)
    await memory.update_bank_config(banks["forever"], {"session_retention_days": 0}, request_context=request_context)
    await memory.update_bank_config(banks["short"], {"session_retention_days": 2}, request_context=request_context)
    for name in ("long", "forever", "server"):
        await _age_session_rows(memory, banks[name], 30)
    await _age_session_rows(memory, banks["short"], 3)

    await MaintenanceLoop(memory)._purge_expired_sessions("session_turns", "created_at", 7)

    kept = {name: bool(await _turn_seqs(memory, bank, "s1")) for name, bank in banks.items()}
    assert kept == {"long": True, "forever": True, "short": False, "server": False}


async def test_a_window_set_while_the_sweep_runs_is_kept(memory, request_context, monkeypatch):
    """The sweep reads the banks' windows once. A bank that sets or extends one after that read must
    not lose its turns to the old window; one that sets none still follows the server."""
    from hindsight_api.engine.maintenance import MaintenanceLoop

    s = memory.sessions
    forever, extended, reset, server = _bank(), _bank(), _bank(), _bank()
    for bank in (forever, extended, reset, server):
        await s.append(
            bank, "s1", _req({"id": "1", "role": "user", "text": "hi"}, document=False), request_context=request_context
        )
        await _age_session_rows(memory, bank, 30)
    await memory.update_bank_config(extended, {"session_retention_days": 2}, request_context=request_context)
    await memory.update_bank_config(reset, {"session_retention_days": None}, request_context=request_context)
    loop = MaintenanceLoop(memory)
    read = loop._bank_session_retention

    async def read_then_set(*args):
        own = await read(*args)
        for bank in (forever, extended, reset):
            await memory.update_bank_config(bank, {"session_retention_days": 0}, request_context=request_context)
        return own

    monkeypatch.setattr(loop, "_bank_session_retention", read_then_set)
    await loop._purge_expired_sessions("session_turns", "created_at", 7)

    kept = [bool(await _turn_seqs(memory, bank, "s1")) for bank in (forever, extended, reset, server)]
    assert kept == [True, True, True, False]


def _tenant_keeps_sessions(memory, monkeypatch):
    from unittest.mock import AsyncMock

    from hindsight_api.config import get_config
    from hindsight_api.extensions.tenant import Tenant
    from hindsight_api.schema_context import _current_schema

    tenant = Tenant(schema=get_config().database_schema, tenant_id="archive")

    async def overrides(context):
        assert context.internal and context.tenant_id == tenant.tenant_id
        assert _current_schema.get() == tenant.schema
        return {"session_retention_days": 0}

    monkeypatch.setattr(memory._tenant_extension, "list_tenants", AsyncMock(return_value=[tenant]))
    monkeypatch.setattr(memory._tenant_extension, "get_tenant_config", overrides)


async def test_bank_retention_applies_when_the_server_keeps_sessions_forever(memory, request_context, monkeypatch):
    """With the server at 0 (forever) a bank's own value still expires its turns, and the rest stay."""
    from hindsight_api.engine.maintenance import MaintenanceLoop

    s = memory.sessions
    own, other = _bank(), _bank()
    for bank in (own, other):
        await s.append(
            bank, "s1", _req({"id": "1", "role": "user", "text": "hi"}, document=False), request_context=request_context
        )
        await _age_session_rows(memory, bank, 30)
    await memory.update_bank_config(own, {"session_retention_days": 10}, request_context=request_context)

    await MaintenanceLoop(memory)._purge_expired_sessions("session_turns", "created_at", 0)

    assert await _turn_seqs(memory, own, "s1") == [] and await _turn_seqs(memory, other, "s1")

    _tenant_keeps_sessions(memory, monkeypatch)
    await MaintenanceLoop(memory)._purge_expired_sessions("session_turns", "created_at", 7)
    assert await _turn_seqs(memory, other, "s1")


async def test_a_negative_bank_retention_is_refused(memory, request_context):
    with pytest.raises(ValueError, match="session_retention_days"):
        await memory.update_bank_config(_bank(), {"session_retention_days": -1}, request_context=request_context)


async def test_a_store_that_keeps_turns_gets_each_banks_own_cutoff(memory, request_context, monkeypatch):
    """The memories store's turns follow the same per-bank windows: its own value, else the server's,
    and a bank kept forever is not asked at all."""
    from hindsight_api.engine import maintenance
    from hindsight_api.engine.memories import get_memories

    s = memory.sessions
    long, forever, server = _bank(), _bank(), _bank()
    for bank in (long, forever, server):
        await s.append(
            bank, "s1", _req({"id": "1", "role": "user", "text": "hi"}, document=False), request_context=request_context
        )
    await memory.update_bank_config(long, {"session_retention_days": 60}, request_context=request_context)
    await memory.update_bank_config(forever, {"session_retention_days": 0}, request_context=request_context)

    asked: dict[str, datetime] = {}

    class Store:
        async def expire(self, bank_id, before, sessions):
            asked[bank_id] = before

    loop = maintenance.MaintenanceLoop(memory)
    read = loop._bank_session_retention
    windows_read: list[set[str]] = []

    async def record(*args):
        own = await read(*args)
        windows_read.append(set(own))
        return own

    monkeypatch.setattr(loop, "_bank_session_retention", record)
    ours = {long, forever, server}
    monkeypatch.setattr(
        type(get_memories()), "session_turn_store", lambda self, b: Store() if b in ours else None, raising=False
    )
    await loop._expire_store_turns(7)

    assert sorted(windows_read, key=sorted) == sorted([{long}, {forever}, set()], key=sorted)
    now = datetime.now(timezone.utc)
    assert set(asked) == {long, server}
    assert abs(asked[long] - (now - timedelta(days=60))) < timedelta(minutes=1)
    assert abs(asked[server] - (now - timedelta(days=7))) < timedelta(minutes=1)

    _tenant_keeps_sessions(memory, monkeypatch)
    asked.clear()
    await loop._expire_store_turns(7)
    assert set(asked) == {long}


async def test_activity_times_the_prompts_and_thoughts_of_the_bank_or_one_session(
    memory, request_context, monkeypatch, api_client
):
    """The days chart reads one call: when each prompt (or, for one session, every turn) was said, and
    each thought with the agent's verdict."""
    bank = _bank()
    s = memory.sessions
    answers = [
        ("Before you change units.py: K is 1024.", [str(uuid.uuid4())]),
        ("Email is never masked.", [str(uuid.uuid4())]),
    ]
    monkeypatch.setattr(memory, "reflect_async", _reflect_stub(answers, []))
    await s.append(
        bank,
        "s1",
        _req({"id": "u", "role": "user", "text": "Fix the unit sizes in units.py"}, thoughts=True, document=False),
        request_context=request_context,
    )
    await s.append(bank, "s1", _req(*_edit("1", "mask(email)")), request_context=request_context)
    used, unneeded = [n.number for n in (await s.get(bank, "s1", request_context=request_context)).thoughts]
    reply = (
        f"> 🧠 **Thanks to Hindsight thought #{used}**, I kept K at 1024.\n"
        f"> 🧠 Hindsight thought #{unneeded} — email masking; no change: no email here."
    )
    await s.append(bank, "s1", _req({"id": "a", "role": "assistant", "text": reply}), request_context=request_context)
    await s.append(
        bank,
        "s2",
        _req({"id": "u", "role": "user", "text": "Deploy it"}, document=False),
        request_context=request_context,
    )

    url = f"/v1/default/banks/{bank}/sessions/activity"

    def total(buckets: list[dict]) -> int:
        return sum(b["count"] for b in buckets)

    def verdicts(buckets: list[dict]) -> dict[str | None, int]:
        out: dict[str | None, int] = {}
        for b in buckets:
            out[b["verdict"]] = out.get(b["verdict"], 0) + b["count"]
        return out

    bank_wide = (await api_client.get(url)).json()
    assert bank_wide["bucket_minutes"] == 5
    assert total(bank_wide["turns"]) == 2  # one prompt in each session; the agent's turns are not prompts
    assert verdicts(bank_wide["thoughts"]) == {"used": 1, "all_clear": 1}
    assert [b["at"] for b in bank_wide["turns"]] == sorted(b["at"] for b in bank_wide["turns"])
    # A bucket starts on its length's boundary, so a client can bin it into its own local days.
    assert all(datetime.fromisoformat(b["at"]).minute % 5 == 0 for b in bank_wide["turns"])

    one = (await api_client.get(url, params={"session_id": "s1", "role": "any", "bucket_minutes": 1})).json()
    all_turns = (await s.read_turns(bank, "s1", request_context=request_context)).items
    assert one["bucket_minutes"] == 1
    assert total(one["turns"]) == len(all_turns) > 1 and total(one["thoughts"]) == 2
    two = (await api_client.get(url, params={"session_id": "s2"})).json()
    assert total(two["turns"]) == 1 and two["thoughts"] == []

    now = datetime.now(timezone.utc)
    start, end = now - timedelta(hours=1), now + timedelta(hours=1)
    offset = timezone(timedelta(hours=-3))
    for lower, upper in (
        (start.replace(tzinfo=None), end.replace(tzinfo=None)),
        (start.astimezone(offset), end.replace(tzinfo=None)),
        (start.replace(tzinfo=None), end.astimezone(offset)),
    ):
        response = await api_client.get(url, params={"start_date": lower.isoformat(), "end_date": upper.isoformat()})
        assert response.status_code == 200
        assert response.json() == bank_wide
    assert (await api_client.get(url, params={"end_date": "not-a-date"})).status_code == 422

    later = (now + timedelta(minutes=1)).isoformat()
    empty = (await api_client.get(url, params={"start_date": later})).json()
    assert empty["turns"] == [] and empty["thoughts"] == []
    assert (await api_client.get(url, params={"session_id": "nope"})).status_code == 404
    assert (await api_client.get(url, params={"bucket_minutes": 0})).status_code == 422
