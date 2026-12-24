"""The decision-model gate in front of a delta page refresh.

With a decision model set up, a delta refresh reads the memories new since its last run,
asks the decision model which could change the page, and hands only those to the delta LLM
call — reflect never runs. None kept means no LLM call at all, and the watermark still moves
past them.
"""

import asyncio
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hindsight_api import MemoryEngine, RequestContext
from hindsight_api.config import get_config
from hindsight_api.engine.memories import get_memories
from hindsight_api.engine.memory_engine import MentalModelRefreshError
from hindsight_api.engine.reflect.delta_ops import DeltaOperationList
from hindsight_api.engine.response_models import LLMCallResult, ReflectResult, TokenUsage
from hindsight_api.engine.schema import fq_table

TOPIC = "What are the user's durable collaboration preferences?"
RELEVANT = "The user prefers bullet points over prose."
UNRELATED = "The build server runs Linux."


@dataclass(frozen=True)
class _Page:
    bank_id: str
    mm_id: str


async def _page_with_new_memories(memory: MemoryEngine, request_context: RequestContext) -> _Page:
    bank_id = f"test-delta-gate-{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id, request_context=request_context)
    mm = await memory.create_mental_model(
        bank_id=bank_id,
        name="User Preferences",
        source_query=TOPIC,
        content="# Preferences\n\nThe user prefers concise answers.\n",
        trigger={"mode": "delta"},
        request_context=request_context,
    )
    assert memory._pool is not None
    # Direct SQL because the window is the thing under test: the page must look
    # refreshed a day ago and the memories must land after that, and neither the
    # refresh nor retain lets a caller back-date ``last_refreshed_at``/``updated_at``.
    async with memory._pool.acquire() as conn:
        await conn.execute(
            "UPDATE mental_models SET last_refreshed_at = NOW() - INTERVAL '1 day', "
            "last_refreshed_source_query = source_query WHERE bank_id = $1 AND id = $2",
            bank_id,
            mm["id"],
        )
        for text in (RELEVANT, UNRELATED):
            await conn.execute(
                "INSERT INTO memory_units (id, bank_id, text, fact_type, tags, created_at, updated_at) "
                "VALUES ($1, $2, $3, 'world', ARRAY[]::varchar[], NOW() - INTERVAL '2 minutes', "
                "NOW() - INTERVAL '2 minutes')",
                uuid.uuid4(),
                bank_id,
                text,
            )
    return _Page(bank_id=bank_id, mm_id=mm["id"])


@pytest.fixture
def gated(memory: MemoryEngine, monkeypatch):
    """A decision model that keeps only the memory about preferences, and reflect plus
    the delta LLM call recorded."""
    model = SimpleNamespace(
        provider="typesafe", could_change_page=AsyncMock(side_effect=lambda topic, page, text: "prefers" in text)
    )
    # Injected the way the constructor's decision_engine_for injects the shared engine.
    monkeypatch.setattr(memory, "_decision_engine_for", lambda operation: model if operation == "reflect" else None)
    calls = SimpleNamespace(reflect=[], llm=[], model=model)

    async def fake_reflect_async(**kwargs):
        calls.reflect.append(kwargs)
        return ReflectResult(text="", based_on={})

    async def fake_call(*, messages, **kwargs):
        calls.llm.append(messages)
        ops = DeltaOperationList.model_validate(
            {"operations": [{"op": "append_block", "section_id": "preferences", "text": "Bullet points."}]}
        )
        return LLMCallResult(content=ops, usage=TokenUsage())

    monkeypatch.setattr(memory, "reflect_async", fake_reflect_async)
    monkeypatch.setattr(memory._mental_model_refresh_llm_config, "call", fake_call)
    yield calls
    monkeypatch.undo()


async def test_only_the_kept_memories_reach_the_llm(memory, request_context, gated):
    page = await _page_with_new_memories(memory, request_context)

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert gated.reflect == [], "the gate replaces reflect"
    assert len(gated.llm) == 1
    prompt = str(gated.llm[0])
    assert RELEVANT in prompt and UNRELATED not in prompt
    assert "Bullet points." in refreshed["content"]
    assert refreshed["reflect_response"]["delta_gate"] == {"memories": 2, "kept": 1}


async def test_nothing_kept_means_no_llm_call(memory, request_context, gated):
    gated.model.could_change_page.side_effect = None
    gated.model.could_change_page.return_value = False
    page = await _page_with_new_memories(memory, request_context)

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert gated.reflect == [] and gated.llm == []
    assert refreshed["content"] == "# Preferences\n\nThe user prefers concise answers.\n"
    assert refreshed["reflect_response"]["delta_skipped_reason"] == "no_new_facts"
    assert refreshed["reflect_response"]["delta_gate"] == {"memories": 2, "kept": 0}
    async with memory._pool.acquire() as conn:
        assert (
            await memory.compute_mental_model_is_stale(
                conn,
                page.bank_id,
                await conn.fetchrow(
                    "SELECT id, tags, trigger, last_refreshed_at, last_memory_seen_at FROM mental_models "
                    "WHERE bank_id = $1 AND id = $2",
                    page.bank_id,
                    page.mm_id,
                ),
            )
            is False
        ), "the watermark moves past memories the gate dropped"


@pytest.mark.parametrize("why", ["no_decision_model", "bank_opted_out", "over_the_cap", "decision_model_failed"])
async def test_falls_back_to_reflect(memory, request_context, gated, monkeypatch, why):
    if why == "no_decision_model":
        monkeypatch.setattr(memory, "_reflect_decision_model", lambda: None)
    elif why == "over_the_cap":
        monkeypatch.setattr(get_config()._config, "mental_model_delta_gate_max_memories", 1)
    elif why == "decision_model_failed":
        gated.model.could_change_page.side_effect = RuntimeError("down")
    page = await _page_with_new_memories(memory, request_context)
    if why == "bank_opted_out":
        await memory._config_resolver.update_bank_config(page.bank_id, {"mental_model_delta_use_decision_model": False})

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert len(gated.reflect) == 1
    assert "delta_gate" not in refreshed["reflect_response"]


async def test_a_question_failing_after_others_answered_keeps_its_memory(memory, request_context, gated):
    async def could_change_page(topic, page, text):
        if "prefers" in text:
            return True
        await asyncio.sleep(0.05)  # fails after the other question answered
        raise RuntimeError("429 after retries")

    gated.model.could_change_page.side_effect = could_change_page
    page = await _page_with_new_memories(memory, request_context)

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert gated.reflect == [], "the gate still replaces reflect"
    assert RELEVANT in str(gated.llm[0]) and UNRELATED in str(gated.llm[0])
    assert refreshed["reflect_response"]["delta_gate"] == {"memories": 2, "kept": 2}


async def test_a_question_failing_before_another_in_flight_answers_keeps_its_memory(memory, request_context, gated):
    """Which of the questions asked together ends first must not decide between the gate and reflect."""

    async def could_change_page(topic, page, text):
        if "prefers" not in text:
            raise RuntimeError("refused at once")
        await asyncio.sleep(0.05)  # answers after the other question failed
        return True

    gated.model.could_change_page.side_effect = could_change_page
    page = await _page_with_new_memories(memory, request_context)

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert gated.reflect == [], "the gate still replaces reflect"
    assert RELEVANT in str(gated.llm[0]) and UNRELATED in str(gated.llm[0])
    assert refreshed["reflect_response"]["delta_gate"] == {"memories": 2, "kept": 2}


async def test_a_cancelled_question_is_not_read_as_a_failed_one(memory, request_context, gated):
    gated.model.could_change_page.side_effect = asyncio.CancelledError()
    page = await _page_with_new_memories(memory, request_context)

    with pytest.raises(asyncio.CancelledError):
        await memory.refresh_mental_model(
            bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
        )

    assert gated.reflect == [] and gated.llm == []


async def test_no_answer_in_the_first_wave_stops_the_questions(memory, request_context, gated, monkeypatch):
    monkeypatch.setattr("hindsight_api.engine.memory_engine._DELTA_GATE_MAX_CONCURRENT", 1)
    gated.model.could_change_page.side_effect = RuntimeError("down")
    page = await _page_with_new_memories(memory, request_context)

    await memory.refresh_mental_model(bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context)

    assert gated.model.could_change_page.await_count == 1
    assert len(gated.reflect) == 1


async def test_a_refresh_bounds_its_questions_in_flight(memory, request_context, gated, monkeypatch):
    monkeypatch.setattr("hindsight_api.engine.memory_engine._DELTA_GATE_MAX_CONCURRENT", 1)
    in_flight = peak = 0

    async def could_change_page(topic, page, text):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return "prefers" in text

    gated.model.could_change_page.side_effect = could_change_page
    page = await _page_with_new_memories(memory, request_context)

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert peak == 1
    assert refreshed["reflect_response"]["delta_gate"] == {"memories": 2, "kept": 1}


@pytest.fixture
def batched(gated, monkeypatch):
    """The gate with both memories in one request."""
    monkeypatch.setattr(get_config()._config, "mental_model_delta_gate_batch_size", 2)
    gated.model.could_change_page_batch = AsyncMock(
        side_effect=lambda topic, page, texts, drop_above: ["prefers" in text for text in texts]
    )
    return gated


async def test_a_batch_asks_about_its_memories_in_one_request(memory, request_context, batched):
    page = await _page_with_new_memories(memory, request_context)

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert batched.model.could_change_page_batch.await_count == 1
    batched.model.could_change_page.assert_not_awaited()
    prompt = str(batched.llm[0])
    assert RELEVANT in prompt and UNRELATED not in prompt
    assert refreshed["reflect_response"]["delta_gate"] == {"memories": 2, "kept": 1}


async def test_a_batch_failing_after_another_request_answered_keeps_all_its_memories(memory, request_context, batched):
    page = await _page_with_new_memories(memory, request_context)
    async with memory._pool.acquire() as conn:
        # Newest, so it is the odd one out of a batch of two: asked alone, it answers first.
        await conn.execute(
            "INSERT INTO memory_units (id, bank_id, text, fact_type, tags, created_at, updated_at) "
            "VALUES ($1, $2, 'A third fact.', 'world', ARRAY[]::varchar[], NOW() - INTERVAL '1 minute', "
            "NOW() - INTERVAL '1 minute')",
            uuid.uuid4(),
            page.bank_id,
        )

    async def fail_late(topic, page, texts, drop_above):
        await asyncio.sleep(0.05)
        raise RuntimeError("429 after retries")

    batched.model.could_change_page_batch.side_effect = fail_late
    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert batched.reflect == []
    prompt = str(batched.llm[0])
    assert RELEVANT in prompt and UNRELATED in prompt and "A third fact." not in prompt
    assert refreshed["reflect_response"]["delta_gate"] == {"memories": 3, "kept": 2}


async def test_the_only_batch_failing_falls_back_to_reflect(memory, request_context, batched):
    batched.model.could_change_page_batch.side_effect = RuntimeError("down")
    page = await _page_with_new_memories(memory, request_context)

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert len(batched.reflect) == 1
    assert "delta_gate" not in refreshed["reflect_response"]


@pytest.mark.parametrize("switch", ["mental_model_refresh_use_decision_model", "reflect_use_decision_model"])
async def test_other_decision_switches_leave_the_gate_on(memory, request_context, gated, switch):
    """Each decision-model path has its own opt-out: turning off reflect's leaves the gate on."""
    page = await _page_with_new_memories(memory, request_context)
    await memory._config_resolver.update_bank_config(page.bank_id, {switch: False})

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert gated.reflect == []
    assert refreshed["reflect_response"]["delta_gate"] == {"memories": 2, "kept": 1}


async def test_directives_reach_the_gated_edit(memory, request_context, gated):
    """Reflect hands the delta edit the bank's directives; the gated path must too."""
    page = await _page_with_new_memories(memory, request_context)
    await memory.create_directive(
        page.bank_id, "Tone", "Always write dates as YYYY-MM-DD.", request_context=request_context
    )

    refreshed = await memory.refresh_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )

    assert "Always write dates as YYYY-MM-DD." in str(gated.llm[0])
    assert refreshed["reflect_response"]["delta_gate"] == {"memories": 2, "kept": 1}, "directives are not memories"


async def test_a_failed_gated_edit_says_why(memory, request_context, gated, monkeypatch):
    """The gate leaves no reflect candidate, so a failed edit must not read as "empty content"."""
    page = await _page_with_new_memories(memory, request_context)

    async def boom(*, messages, **kwargs):
        raise RuntimeError("simulated provider 500")

    monkeypatch.setattr(memory._mental_model_refresh_llm_config, "call", boom)
    with pytest.raises(MentalModelRefreshError):
        await memory.refresh_mental_model(
            bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
        )

    preserved = await memory.get_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )
    assert preserved["content"] == "# Preferences\n\nThe user prefers concise answers.\n"
    assert preserved["reflect_response"]["refresh_skipped"] == "delta_ops_failed"


class _ProviderStatusError(Exception):
    """A provider SDK error carrying an HTTP status, like openai's APIStatusError."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"provider answered {status_code}")
        self.status_code = status_code


async def test_a_rate_limited_edit_fails_as_temporary_and_does_not_pause(memory, request_context, gated, monkeypatch):
    """#6674: a 429 on the delta edit was turned into ``delta_ops_failed``, which lost the
    error's type and paused automatic refresh. The same 429 in reflect does not pause."""
    page = await _page_with_new_memories(memory, request_context)

    async def rate_limited(*, messages, **kwargs):
        raise _ProviderStatusError(429)

    monkeypatch.setattr(memory._mental_model_refresh_llm_config, "call", rate_limited)
    with pytest.raises(_ProviderStatusError):
        # The last attempt: only a failure that ends the operation can pause (#7456).
        await memory.execute_task(
            {
                "type": "refresh_mental_model",
                "bank_id": page.bank_id,
                "mental_model_id": page.mm_id,
                "_retry_count": get_config().worker_max_retries,
            }
        )

    assert await memory._automatic_refresh_paused(page.bank_id, page.mm_id) is False
    preserved = await memory.get_mental_model(
        bank_id=page.bank_id, mental_model_id=page.mm_id, request_context=request_context
    )
    assert preserved["content"] == "# Preferences\n\nThe user prefers concise answers.\n"


async def test_the_store_lists_new_memories_in_the_page_scope(memory: MemoryEngine, request_context):
    """The gate's read: the watermark's scope and window, oldest first, capped."""
    bank_id = f"test-delta-gate-scope-{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id, request_context=request_context)
    now = datetime.now(UTC)
    since, until = now - timedelta(hours=1), now
    rows = [
        # (text, fact_type, tags, minutes ago)
        ("before the window", "world", ["a"], 120),
        ("on the lower bound", "world", ["a"], 60),
        ("oldest in window", "world", ["a"], 50),
        ("newer in window", "experience", ["a"], 40),
        ("wrong tag", "world", ["b"], 30),
        ("observation", "observation", ["a"], 20),
        ("newest in window", "world", ["a"], 10),
    ]
    # Direct SQL to place each row at an exact ``updated_at``, which retain cannot do.
    async with memory._pool.acquire() as conn:
        for text, fact_type, tags, minutes in rows:
            at = since if text == "on the lower bound" else now - timedelta(minutes=minutes)
            await conn.execute(
                "INSERT INTO memory_units (id, bank_id, text, fact_type, tags, created_at, updated_at) "
                "VALUES ($1, $2, $3, $4, $5, $6, $6)",
                uuid.uuid4(),
                bank_id,
                text,
                fact_type,
                tags,
                at,
            )

        async def listed(limit: int = 10) -> list[str]:
            found = await get_memories().memories_updated_between(
                conn=conn,
                fq_table=fq_table,
                bank_id=bank_id,
                until=until,
                since=since,
                limit=limit,
                fact_types=["world", "experience"],
                tags=["a"],
                tags_match="any_strict",
            )
            assert found is not None
            return [m.text for m in found]

        assert await listed() == ["oldest in window", "newer in window", "newest in window"]
        assert await listed(limit=2) == ["oldest in window", "newer in window"]


@pytest.mark.parametrize("raw", ["0", "-1", "lots"])
@pytest.mark.parametrize(
    "setting",
    [
        "HINDSIGHT_API_MENTAL_MODEL_DELTA_GATE_MAX_MEMORIES",
        "HINDSIGHT_API_MENTAL_MODEL_DELTA_GATE_BATCH_SIZE",
    ],
)
def test_gate_limits_must_be_positive_integers(monkeypatch, setting, raw):
    from hindsight_api.config import HindsightConfig

    monkeypatch.setenv(setting, raw)
    with pytest.raises(ValueError, match=setting):
        HindsightConfig.from_env()


@pytest.mark.parametrize("raw", ["-0.1", "1.5", "nan", "0,9", "high"])
def test_batch_drop_above_must_be_a_probability(monkeypatch, raw):
    from hindsight_api.config import HindsightConfig

    monkeypatch.setenv("HINDSIGHT_API_MENTAL_MODEL_DELTA_GATE_BATCH_DROP_ABOVE", raw)
    with pytest.raises(ValueError, match="(?i)mental_model_delta_gate_batch_drop_above"):
        HindsightConfig.from_env()
