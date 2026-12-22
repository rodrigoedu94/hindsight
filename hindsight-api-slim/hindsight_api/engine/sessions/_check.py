"""Session check execution: moment claiming, reflect invocation, filtering, and commit."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import TYPE_CHECKING, Any

from ...extensions import OperationValidationError
from ..db_utils import acquire_with_retry
from ..llm_trace import new_trace_context, reset_trace_context, set_trace_context
from . import watch as W
from ._messages import _seen_at, skipped_moment_record
from ._sources import SourcePick, SourceQuery
from ._store import (
    SessionKey,
    load_recent_thoughts,
    load_thoughts,
    load_thoughts_numbered,
    lock_session_for_check,
    lock_session_for_commit,
    record_moments,
    update_session_after_check,
    update_session_after_take,
)
from .models import MomentRecord, ThoughtLog, ThoughtTrace, TraceMemory, TraceStep
from .saving import lit, next_thought_number
from .watch import RepeatReason

if TYPE_CHECKING:
    from ...models import RequestContext

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckConfig:
    """Runtime limits for one session check."""

    timeout_s: float
    max_tokens: int
    min_quote_score: float
    max_llm_calls: int
    validator_operation: str


@dataclass(frozen=True)
class CheckContext:
    """Loaded thought history and prompt inputs for a single check."""

    aside_notes: list[ThoughtLog]
    spent_notes: list[ThoughtLog]
    recent_notes: list[ThoughtLog]
    aside: list[str]
    context: str
    asked: str


@dataclass(frozen=True)
class ReflectOutcome:
    """Result of invoking reflect for a check."""

    text: str
    error: str | None
    memories: list[TraceMemory]
    steps: list[TraceStep]
    reflect_ms: int
    memory_ids: list[str]
    # The check's own trace, set for a check that failed or timed out too: it points at the calls made.
    trace_id: str | None = None
    # Why the validator refused the check, when it did: not a failure.
    refused: str | None = None


@dataclass(frozen=True)
class CheckDecision:
    """Classification of a reflect answer after repeat, own-session, and source checks."""

    outcome: str
    text: str
    repeat: RepeatReason | None
    source: SourcePick | None


@dataclass(frozen=True)
class TakenMoment:
    """Outcome of claiming the next pending moment under the session lock."""

    settle_at: datetime | None = None
    moment: W.Moment | None = None
    state: W.WatchState | None = None
    skipped: bool = False


@dataclass(frozen=True)
class CheckCallbacks:
    """Service callbacks invoked by check evaluation and commit."""

    now: Callable[[], datetime]
    from_this_session: Callable[[str, str, list[str], RequestContext], Awaitable[bool]]
    source_of: Callable[[list[str], SourceQuery], Awaitable[SourcePick | None]]
    record: Callable[[Any, SessionKey, list[MomentRecord], ThoughtLog | None], Awaitable[None]]


def _tool_trace_step(tool: Any) -> tuple[int, TraceStep]:
    found = sum(len(v) for v in (tool.output or {}).values() if isinstance(v, list))
    query = str((tool.input or {}).get("query") or "")[:200]
    return tool.started_at_ms, TraceStep(kind=tool.tool, ms=tool.duration_ms, detail=f"{query} -> {found} found")


def _llm_trace_step(call: Any) -> tuple[int, TraceStep]:
    # Reflect's trace carries no tokens for a decision-model call or a failed turn (it records 0):
    # None, not "billed 0". Their usage is on the check's llm_requests rows (``trace_id``).
    billed = not call.scope.startswith("decision") and not call.scope.endswith("_err")
    return call.started_at_ms, TraceStep(
        kind=call.scope,
        ms=call.duration_ms,
        input_tokens=call.input_tokens if billed else None,
        output_tokens=call.output_tokens if billed else None,
    )


def trace_steps(result: Any) -> list[TraceStep]:
    """Reflect's searches and model calls, in the order they started."""
    steps = [_tool_trace_step(t) for t in result.tool_trace]
    steps.extend(_llm_trace_step(c) for c in result.llm_trace)
    return [step for _, step in sorted(steps, key=lambda x: x[0])]


def _extract_trace_memories(result: Any) -> list[TraceMemory]:
    memories: list[TraceMemory] = []
    for kind, facts in result.based_on.items():
        if kind not in ("directives", "mental-models"):
            memories.extend(TraceMemory(id=str(f.id), text=str(getattr(f, "text", "") or "")[:500]) for f in facts)
    return memories


def _should_defer(state: W.WatchState, settle: datetime | None, can_defer: bool) -> bool:
    if state.pending is None or settle is None:
        return False
    return can_defer


def _decode_check_state(conn: Any, row: Any) -> W.WatchState:
    state = W.WatchState.model_validate(conn.parse_json(row["watch_state"]) or {})
    state.request_file = row["request_file"] or ""
    return state


def _checking_timestamp(moment: W.Moment | None, skip: str | None, now: Callable[[], datetime]) -> datetime | None:
    if moment is None or skip:
        return None
    return now()


async def take_next_moment(
    backend: Any,
    key: SessionKey,
    can_defer: bool,
    helpers: tuple[Callable[[Any], datetime | None], Callable[[], datetime]],
) -> TakenMoment:
    """Claim the next pending moment under the session lock, or report defer/skip/empty."""
    settle_at, now = helpers
    async with acquire_with_retry(backend) as conn:
        async with conn.transaction():
            row = await lock_session_for_check(conn, key)
            if row is None:
                return TakenMoment()
            state = _decode_check_state(conn, row)
            settle = settle_at(row)
            if _should_defer(state, settle, can_defer):
                return TakenMoment(settle_at=settle)
            moment = W.take_moment(state)
            skip = W.skip_reason(state, moment) if moment else None
            await update_session_after_take(conn, key, state.model_dump_json(), _checking_timestamp(moment, skip, now))
            if moment and skip:
                await record_moments(conn, key, [skipped_moment_record(moment, skip, now())])
    return TakenMoment(moment=moment, state=state, skipped=bool(skip))


def _is_spent_note(note: ThoughtLog) -> bool:
    return note.feedback is not None and note.feedback.verdict in ("outdated", "all_clear")


async def load_check_context(backend: Any, key: SessionKey, moment: W.Moment, state: W.WatchState) -> CheckContext:
    goal = state.goal or moment.text
    set_aside = list(state.set_aside)
    since = datetime.now(timezone.utc) - timedelta(seconds=W.RECENT_REWORD_S)
    async with acquire_with_retry(backend) as conn:
        aside_notes = await load_thoughts_numbered(conn, key.bank_id, set_aside, key.session_id)
        spent_notes = [n for n in aside_notes if _is_spent_note(n)]
        recent_notes = await load_recent_thoughts(conn, key, since)
    aside = [n.text for n in aside_notes]
    context = W.situation(goal, moment, list(state.sent), aside, state.request_file, list(state.earlier_goals))
    return CheckContext(
        aside_notes=aside_notes,
        spent_notes=spent_notes,
        recent_notes=recent_notes,
        aside=aside,
        context=context,
        asked=W.question(state),
    )


def _reflect_success(result: Any, t0: float) -> ReflectOutcome:
    memories = _extract_trace_memories(result)
    return ReflectOutcome(
        text=W.strip_refs(result.text or ""),
        error=None,
        memories=memories,
        steps=trace_steps(result),
        reflect_ms=int((time.monotonic() - t0) * 1000),
        memory_ids=[m.id for m in memories],
    )


def _reflect_failure(error: str | None, t0: float) -> ReflectOutcome:
    return ReflectOutcome(
        text="",
        error=error,
        memories=[],
        steps=[],
        reflect_ms=int((time.monotonic() - t0) * 1000),
        memory_ids=[],
    )


async def run_reflect_check(
    engine: Any, key: SessionKey, ctx: CheckContext, config_and_rc: tuple[CheckConfig, RequestContext]
) -> ReflectOutcome:
    from ..memory_engine import Budget

    cfg, rc = config_and_rc
    # Bound around reflect, which joins a bound run of its own operation and bank, so every model call
    # it makes is an llm_requests row with this trace_id.
    run = new_trace_context(key.bank_id, "reflect")
    t0 = time.monotonic()
    trace_token = set_trace_context(run)
    try:
        result = await asyncio.wait_for(
            engine.reflect_async(
                bank_id=key.bank_id,
                query=ctx.asked,
                context=ctx.context,
                budget=Budget.LOW,
                max_tokens=cfg.max_tokens,
                abstain=True,
                exclude_mental_models=True,
                evidence_text_only=True,
                _max_llm_calls=cfg.max_llm_calls,
                _validator_operation=cfg.validator_operation,
                request_context=rc,
            ),
            timeout=cfg.timeout_s,
        )
        outcome = _reflect_success(result, t0)
    except TimeoutError:
        logger.warning(f"session check timed out for {key.bank_id}/{key.session_id} after {cfg.timeout_s}s")
        outcome = _reflect_failure("timeout", t0)
    except OperationValidationError as exc:  # the validator refused the check: not a failure
        logger.info(f"session check refused for {key.bank_id}/{key.session_id}: {exc.reason}")
        outcome = replace(_reflect_failure(None, t0), refused=exc.reason or "not allowed")
    except Exception as exc:
        logger.warning(f"session check failed for {key.bank_id}/{key.session_id}: {exc}")
        outcome = _reflect_failure("failed", t0)
    finally:
        reset_trace_context(trace_token)
    return replace(outcome, trace_id=run.trace_id)


def _is_stuck_moment(moment: W.Moment) -> bool:
    return moment.trigger == "request" or " failed: " in moment.text


async def _detect_repeat(
    moment_and_state: tuple[W.Moment, W.WatchState],
    ctx_and_reflect: tuple[CheckContext, ReflectOutcome],
    check_own: Callable[[], Awaitable[bool]],
) -> RepeatReason | None:
    moment, state = moment_and_state
    ctx, reflect = ctx_and_reflect
    memory_set = set(reflect.memory_ids)
    spent_texts = [n.text for n in ctx.spent_notes if set(n.memory_ids) & memory_set]
    repeat = W.is_repeat(
        state,
        reflect.text,
        reflect.memory_ids,
        ctx.aside,
        [n.text for n in ctx.recent_notes],
        stuck=_is_stuck_moment(moment),
        spent=spent_texts,
    )
    if repeat:
        return repeat
    return "own_session" if await check_own() else None


def _is_empty_or_dismissed(text: str) -> bool:
    if not text:
        return True
    return W.says_no_problem(text) or W.retells_instructions(text)


async def evaluate_reflect_outcome(
    key: SessionKey,
    moment_and_state: tuple[W.Moment, W.WatchState],
    ctx_and_reflect: tuple[CheckContext, ReflectOutcome],
    runtime: tuple[CheckConfig, RequestContext, CheckCallbacks],
) -> CheckDecision:
    ctx, reflect = ctx_and_reflect
    cfg, rc, callbacks = runtime
    if reflect.refused:
        # Taken but not checked: `skipped`, which no count of checks includes.
        return CheckDecision(outcome=f"skipped: {reflect.refused}", text="", repeat=None, source=None)
    if reflect.error:
        return CheckDecision(outcome="error", text=reflect.text, repeat=None, source=None)
    if _is_empty_or_dismissed(reflect.text):
        return CheckDecision(outcome="silent", text="", repeat=None, source=None)

    check_own = partial(callbacks.from_this_session, key.bank_id, key.session_id, reflect.memory_ids, rc)
    repeat = await _detect_repeat(moment_and_state, ctx_and_reflect, check_own)
    if repeat:
        return CheckDecision(outcome="repeat", text=reflect.text, repeat=repeat, source=None)
    query = SourceQuery(
        bank_id=key.bank_id, note=reflect.text, rc=rc, seen=ctx.context, min_quote_score=cfg.min_quote_score
    )
    source = await callbacks.source_of(reflect.memory_ids, query)
    return CheckDecision(outcome="thought", text=reflect.text, repeat=None, source=source)


def _trace_for(ctx: CheckContext, reflect: ReflectOutcome, decision: CheckDecision) -> ThoughtTrace:
    quote_score = decision.source.score if decision.source else None
    return ThoughtTrace(
        question=ctx.asked,
        context=ctx.context[:4000],
        steps=reflect.steps,
        memories=reflect.memories,
        answer=decision.text,
        quote_score=quote_score,
        reflect_ms=reflect.reflect_ms,
        trace_id=reflect.trace_id,
    )


def _build_moment_record(
    moment: W.Moment,
    timing: tuple[datetime, float, Callable[[], datetime]],
    ctx: CheckContext,
    pair: tuple[ReflectOutcome, CheckDecision],
) -> MomentRecord:
    started_at, t0, now = timing
    reflect, decision = pair
    trace = None if decision.outcome == "thought" else _trace_for(ctx, reflect, decision)
    held_thought = decision.text[:1000] if decision.repeat else None
    return MomentRecord(
        at=now(),
        seen_at=_seen_at(moment),
        started_at=started_at,
        trigger=moment.trigger,
        moment=W.moment_label(moment.trigger, moment.text),
        steps=W.moment_steps(moment.trigger, moment.text),
        turn_seq=moment.seq or None,
        from_seq=moment.from_seq or None,
        outcome=decision.outcome,
        repeat_reason=decision.repeat,
        thought=held_thought,
        ms=int((time.monotonic() - t0) * 1000),
        trace=trace,
    )


def _repeat_of_from_history(
    repeat: RepeatReason, text: str, memory_ids: list[str], notes: list[ThoughtLog]
) -> int | None:
    if repeat == "same_words":
        stripped = text.strip()
        return next((n.number for n in reversed(notes) if n.text == stripped), None)
    memory_set = set(memory_ids)
    return next((n.number for n in reversed(notes) if set(n.memory_ids) & memory_set), None)


def _repeat_of_from_reword(repeat: RepeatReason, text: str, ctx: CheckContext) -> int | None:
    pool = ctx.aside_notes if repeat == "set_aside" else ctx.recent_notes
    found = next((n.number for n in pool if W.rewords(text, [n.text])), None)
    if found is not None:
        return found
    return next((n.number for n in ctx.spent_notes if W.rewords(text, [n.text], W.SPENT_CLAIM)), None)


def resolve_repeat_of(
    repeat: RepeatReason | None, text: str, memory_ids: list[str], pools: tuple[list[ThoughtLog], CheckContext]
) -> int | None:
    if repeat in ("same_words", "same_memories"):
        return _repeat_of_from_history(repeat, text, memory_ids, pools[0])
    if repeat in ("set_aside", "recent"):
        return _repeat_of_from_reword(repeat, text, pools[1])
    return None


def _build_thought_log(
    seq_and_number: tuple[int, int],
    moment_and_record: tuple[W.Moment, MomentRecord],
    ctx_and_outcomes: tuple[CheckContext, ReflectOutcome, CheckDecision],
    created_at: datetime,
) -> ThoughtLog:
    seq, number = seq_and_number
    moment, record = moment_and_record
    ctx, reflect, decision = ctx_and_outcomes
    return ThoughtLog(
        seq=seq,
        number=number,
        text=decision.text,
        trigger=moment.trigger,
        moment=record.moment,
        turn_seq=record.turn_seq,
        from_seq=record.from_seq,
        memory_ids=reflect.memory_ids,
        source=decision.source.source if decision.source else None,
        trace=_trace_for(ctx, reflect, decision),
        created_at=created_at,
    )


async def _allocate_thought(
    conn: Any,
    key_and_row: tuple[SessionKey, Any, W.WatchState],
    moment_and_record: tuple[W.Moment, MomentRecord],
    payload: tuple[CheckContext, ReflectOutcome, CheckDecision, CheckCallbacks],
) -> tuple[int, ThoughtLog]:
    key, row, state = key_and_row
    ctx, reflect, decision, callbacks = payload
    W.record_note(state, decision.text, reflect.memory_ids)
    number = await next_thought_number(conn, lit(conn, key.bank_id))
    moment_and_record[1].thought_number = number
    note = _build_thought_log(
        (int(row["thought_count"]) + 1, number),
        moment_and_record,
        (ctx, reflect, decision),
        callbacks.now(),
    )
    return number, note


async def commit_check_result(
    backend: Any,
    key: SessionKey,
    moment_and_record: tuple[W.Moment, MomentRecord],
    payload: tuple[CheckContext, ReflectOutcome, CheckDecision, CheckCallbacks],
) -> None:
    moment, record = moment_and_record
    ctx, reflect, decision, callbacks = payload
    async with acquire_with_retry(backend) as conn:
        async with conn.transaction():
            row = await lock_session_for_commit(conn, key)
            if row is None:
                return
            state = W.WatchState.model_validate(conn.parse_json(row["watch_state"]) or {})
            needs_history = decision.repeat in ("same_words", "same_memories")
            notes = await load_thoughts(conn, key) if needs_history else []
            record.repeat_of = resolve_repeat_of(decision.repeat, decision.text, reflect.memory_ids, (notes, ctx))
            number, note = 0, None
            if decision.outcome == "thought":
                number, note = await _allocate_thought(conn, (key, row, state), (moment, record), payload)
            await update_session_after_check(conn, key, state.model_dump_json(), number)
            await callbacks.record(conn, key, [record], note)


async def execute_check(
    engine: Any,
    key: SessionKey,
    moment_and_state: tuple[W.Moment, W.WatchState],
    runtime: tuple[CheckConfig, RequestContext, CheckCallbacks],
) -> None:
    """Run one settled moment through reflect, filter repeats/own-session, and persist the result."""
    moment, state = moment_and_state
    cfg, rc, callbacks = runtime
    backend = await engine._get_backend()
    ctx = await load_check_context(backend, key, moment, state)
    started_at = callbacks.now()
    t0 = time.monotonic()
    reflect = await run_reflect_check(engine, key, ctx, (cfg, rc))
    decision = await evaluate_reflect_outcome(key, moment_and_state, (ctx, reflect), runtime)
    record = _build_moment_record(moment, (started_at, t0, callbacks.now), ctx, (reflect, decision))
    await commit_check_result(backend, key, (moment, record), (ctx, reflect, decision, callbacks))
