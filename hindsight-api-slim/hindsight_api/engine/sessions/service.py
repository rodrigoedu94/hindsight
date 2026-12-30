"""Sessions: a live conversation a client streams in, and the memory watcher's side of it.

The protocol is plain request/response, so any server instance can take any request:

- **append** (``POST .../sessions/{id}``): updates the session row, stores fresh turns in the turn
  store (``turns.py``), feeds the watcher when ``thoughts`` is enabled, returns unacknowledged notes,
  and queues ``session_sync``.
- **check** (the sync's first step): takes settled pending moments, runs reflect with ``abstain``,
  filters recaps/repeats/own-session sources, and records notes or traces.
- **save** (the sync's second step): appends turns after ``saved_seq`` to the session's document
  every ``session_save_every_turns`` turns or when idle, and optionally drops saved turns.

Check, save and idle are async operations run by the worker (``_submit_async_operation``), never
threads inside the API process.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, TypedDict, Unpack

from ...config import get_config
from ...extensions import BankReadOperation, BankWriteOperation, SessionSearchResult, SessionTurnsAppended
from ...extensions.operation_validator import validator_with_hook
from ...worker.exceptions import DeferOperation
from ..db_utils import acquire_with_retry
from ..llm_wrapper import sanitize_value
from ..schema import fq_table
from . import watch as W
from ._append import (
    Appended,
    AppendHooks,
    AppendTxInput,
    execute_append_tx,
    is_empty_poll,
    poll_session,
)
from ._check import CheckCallbacks, CheckConfig, execute_check, take_next_moment, trace_steps
from ._messages import (
    CREDIT_RE,
    DISMISS_RE,
    MAX_FEEDBACK_REASON,
    NOTE_NUMBER_RE,
    NOTE_SEARCH_RE,
    VERDICTS,
    _action_line,
    _arguments,
    _checked,
    _events_of,
    _saved_lines,
    _seen_at,
    _settings_of,
    _stored_tokens,
    _text_of,
    _thoughts_after,
    _turn_of,
    _without_note_lines,
    apply_feedback,
    default_document_id,
    thought_feedback,
)
from ._save_plan import SaveBatch, SavePlan, confirm_save, prepare_save
from ._sources import MIN_QUOTE_SCORE, SourcePick, SourceQuery, find_source_pick, is_from_this_session
from ._store import (
    SessionKey,
    SessionListQuery,
    TurnRange,
    _json_of,
    _json_part,
    _json_text,
    _oracle,
    fetch_session_list,
    fetch_thought_counts,
    load_recent_moments,
    load_recent_thoughts,
    load_thoughts_numbered,
    record_moments,
    save_thoughts,
    summary_columns,
)
from ._store import (
    add_moments as _add_moments,
)
from ._store import (
    load_thoughts as _thoughts,
)
from .models import (
    MAX_MESSAGES_PER_APPEND,
    FileChange,
    MomentRecord,
    SessionActivity,
    SessionAppendRequest,
    SessionAppendResponse,
    SessionDetail,
    SessionListResponse,
    SessionSearchResponse,
    SessionSettings,
    SessionSummary,
    SessionTotals,
    SessionTurn,
    SessionTurnsResponse,
    SessionUpdateRequest,
    ThoughtFeedback,
    ThoughtLog,
)
from .saving import (
    RetainPending,
    SaveItemContext,
    _validate_session_ids,
    build_save_batch_item,
    lit,
    lit_pair,
    resolve_save_target,
)
from .turns import PostgresTurnStore, RoutedTurnStore, TurnSearch, TurnStore

if TYPE_CHECKING:
    from ...models import RequestContext
    from ..memory_engine import MemoryEngine

logger = logging.getLogger(__name__)

SYNC_TASK = "session_sync"
MAX_ROUNDS = 4
CHECKING_STALE_S = 300
REFLECT_MAX_TOKENS = 600
# A check's whole LLM spend: one call writes the search query, at most one writes a follow-up search
# when the decision model judges the first round not enough, and one writes the answer.
CHECK_MAX_LLM_CALLS = 3
CHECK_TIMEOUT_S = 120
# The operation a check is to the validator hooks (ReflectContext.operation): its own, not "reflect".
SESSION_CHECK_OPERATION = "session_check"
SAVE_AT_TURNS = 600
SAVE_MAX_TURNS = 2000
RECENT_CHECKS = 200
DEFAULT_SAVE_CONTEXT = (
    "conversation between a user and an assistant: user turns are the user's words and decisions, "
    "assistant turns are the assistant's. When an assistant turn says something is done or works, "
    "record it as the assistant's claim, not as an established fact."
)

_Appended = Appended
_trace_steps = trace_steps

__all__ = [
    "CHECKING_STALE_S",
    "CHECK_MAX_LLM_CALLS",
    "CHECK_TIMEOUT_S",
    "CREDIT_RE",
    "DEFAULT_SAVE_CONTEXT",
    "DISMISS_RE",
    "MAX_FEEDBACK_REASON",
    "MAX_ROUNDS",
    "MIN_QUOTE_SCORE",
    "NOTE_NUMBER_RE",
    "NOTE_SEARCH_RE",
    "RECENT_CHECKS",
    "REFLECT_MAX_TOKENS",
    "SAVE_AT_TURNS",
    "SAVE_MAX_TURNS",
    "SESSION_CHECK_OPERATION",
    "SYNC_TASK",
    "VERDICTS",
    "SavePlan",
    "SessionNotFoundError",
    "SessionService",
    "SourcePick",
    "_Appended",
    "_action_line",
    "_add_moments",
    "_arguments",
    "_checked",
    "_checking",
    "_events_of",
    "_json_of",
    "_json_part",
    "_json_text",
    "_now",
    "_oracle",
    "_recent_moments",
    "_recent_thoughts",
    "_save_due",
    "_save_thoughts",
    "_saved_lines",
    "_seen_at",
    "_settings_of",
    "_text_of",
    "_thoughts",
    "_thoughts_after",
    "_thoughts_numbered",
    "_trace_steps",
    "_turn_of",
    "_validate_session_ids",
    "_without_note_lines",
    "default_document_id",
    "thought_feedback",
]


def _save_due(turns_since_save: int, unsaved: int) -> bool:
    """Saved now rather than at idle: enough turns ended since the last save, or many turns wait."""
    return turns_since_save >= get_config().session_save_every_turns or unsaved >= SAVE_AT_TURNS


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _checking(pending: bool, checking_since: datetime | None) -> bool:
    if pending:
        return True
    if checking_since is None:
        return False
    # Oracle returns its TIMESTAMP WITH TIME ZONE columns naive, in UTC.
    if checking_since.tzinfo is None:
        checking_since = checking_since.replace(tzinfo=timezone.utc)
    return (_now() - checking_since).total_seconds() < CHECKING_STALE_S


async def _recent_thoughts(conn: Any, bank_id: str, session_id: str, since: datetime) -> list[ThoughtLog]:
    return await load_recent_thoughts(conn, SessionKey(bank_id, session_id), since)


async def _thoughts_numbered(conn: Any, bank_id: str, numbers: list[int], session_id: str) -> list[ThoughtLog]:
    return await load_thoughts_numbered(conn, bank_id, numbers, session_id)


async def _save_thoughts(conn: Any, bank_id: str, session_id: str, notes: list[ThoughtLog]) -> None:
    await save_thoughts(conn, SessionKey(bank_id, session_id), notes)


async def _recent_moments(conn: Any, bank_id: str, session_id: str) -> list[MomentRecord]:
    return await load_recent_moments(conn, SessionKey(bank_id, session_id), RECENT_CHECKS)


class TurnReadOptions(TypedDict, total=False):
    from_seq: int
    to_seq: int | None
    limit: int


class SessionListOptions(TypedDict, total=False):
    limit: int
    offset: int
    q: str | None
    start: datetime | None
    end: datetime | None


class SessionNotFoundError(LookupError):
    pass


class SessionService:
    def __init__(self, engine: MemoryEngine, turns: TurnStore | None = None) -> None:
        self._engine = engine
        self.turns = turns or RoutedTurnStore(PostgresTurnStore(engine._get_backend))

    async def _defaults(self, bank_id: str, request_context: RequestContext) -> SessionSettings:
        """A new session's flags: the bank's (hierarchical) session_* config."""
        cfg = await self._engine._config_resolver.resolve_full_config(bank_id, request_context)
        return SessionSettings(
            document=cfg.session_document,
            thoughts=cfg.session_thoughts,
            drop_saved_turns=cfg.session_drop_saved_turns,
            index_tool_output=cfg.session_index_tool_output,
        )

    async def _authorize(
        self,
        bank_id: str,
        request_context: RequestContext,
        *,
        read: BankReadOperation | None = None,
        write: BankWriteOperation | None = None,
    ) -> None:
        """Tenant, then the operation validator's read or write hook, then refuse a tag-scoped caller."""
        engine = self._engine
        await engine._authenticate_tenant(request_context)
        validator = engine._operation_validator
        if validator is not None and read is not None:
            from ...extensions import BankReadContext

            ctx = BankReadContext(bank_id=bank_id, operation=read, request_context=request_context)
            await engine._validate_operation(validator.validate_bank_read(ctx))
        if validator is not None and write is not None:
            from ...extensions import BankWriteContext

            wctx = BankWriteContext(bank_id=bank_id, operation=write, request_context=request_context)
            await engine._validate_operation(validator.validate_bank_write(wctx))
        await engine._refuse_bank_wide_if_scoped(bank_id, request_context, "use sessions")

    # ------------------------------------------------------------------ append

    async def _maybe_queue_sync(
        self, bank_id: str, session_id: str, done: _Appended, request_context: RequestContext
    ) -> None:
        moment = done.settings.thoughts and done.state.pending is not None
        unsaved = done.last_seq - done.saved_seq
        has_unsaved_doc = done.settings.document and unsaved > 0
        if not moment and not has_unsaved_doc:
            return
        now = moment or _save_due(done.turns_since_save, unsaved)
        await self._queue_sync(bank_id, session_id, request_context, now=now)

    async def append(
        self,
        bank_id: str,
        session_id: str,
        request: SessionAppendRequest,
        *,
        request_context: RequestContext,
    ) -> SessionAppendResponse:
        await self._authorize(bank_id, request_context, write=BankWriteOperation.APPEND_SESSION)
        if is_empty_poll(request):
            return await self._poll(bank_id, session_id, request.acked_thought)
        validator = validator_with_hook(self._engine._operation_validator, "check_retain_input")
        if validator is not None:
            validator.check_retain_input((session_id, request.model_dump()))
        defaults = await self._defaults(bank_id, request_context)
        key = SessionKey(bank_id, session_id)
        payload = AppendTxInput(request=request, defaults=defaults)
        hooks = AppendHooks(
            turns=self.turns,
            now=_now,
            is_checking=_checking,
            record=record_moments,
            check_input=validator.check_retain_input if validator is not None else None,
        )

        async def _write(conn: Any) -> _Appended:
            return await execute_append_tx(conn, key, payload, hooks)

        done = await self._engine._write_in_bank(bank_id, request_context, _write)
        if done.turns:
            await self._turns_appended(bank_id, session_id, done.turns, request_context)
        await self._maybe_queue_sync(bank_id, session_id, done, request_context)
        return SessionAppendResponse(thoughts=done.out, checking=done.checking)

    async def _turns_appended(
        self, bank_id: str, session_id: str, turns: list[SessionTurn], request_context: RequestContext
    ) -> None:
        """Tell the validator what the committed turns weigh (``on_session_turns_appended``)."""
        validator = self._engine._operation_validator
        if validator is None:
            return
        try:
            await validator.on_session_turns_appended(
                SessionTurnsAppended(
                    bank_id=bank_id,
                    session_id=session_id,
                    request_context=request_context,
                    turns=len(turns),
                    tokens=sum(_stored_tokens(t) for t in turns),
                    from_seq=turns[0].seq,
                    to_seq=turns[-1].seq,
                )
            )
        except Exception as e:  # the turns are committed: a hook that fails must not fail the append
            logger.warning(f"Post-append session hook error (non-fatal): {e}")

    @staticmethod
    def _apply_feedback(
        state: W.WatchState, verdicts: dict[str, int], notes: list[ThoughtLog], feedback: dict[int, ThoughtFeedback]
    ) -> None:
        apply_feedback(state, verdicts, notes, feedback)

    async def _poll(self, bank_id: str, session_id: str, ack: int | None) -> SessionAppendResponse:
        backend = await self._engine._get_backend()
        return await poll_session(backend, SessionKey(bank_id, session_id), ack, (_now, _checking))

    async def _queue(self, task: str, key: str, session: SessionKey, request_context: RequestContext) -> None:
        payload: dict[str, Any] = {"session_id": session.session_id}
        if request_context.tenant_id:
            payload["_tenant_id"] = request_context.tenant_id
        if request_context.api_key_id:
            payload["_api_key_id"] = request_context.api_key_id
        try:
            await self._engine._submit_async_operation(
                bank_id=session.bank_id,
                operation_type=task,
                task_type=task,
                task_payload=payload,
                dedupe_in_flight_payload_key="session_id",
                dedupe_in_flight_includes_processing=False,
                serialization_key=f"{key}:{session.session_id}",
            )
        except Exception as e:
            raise RuntimeError("Could not queue session sync. Retry with the same message IDs.") from e

    async def _queue_sync(
        self, bank_id: str, session_id: str, request_context: RequestContext, *, now: bool = False
    ) -> None:
        await self._queue(SYNC_TASK, "session", SessionKey(bank_id, session_id), request_context)
        if not now:
            return
        backend = await self._engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            await conn.execute(
                f"""
                UPDATE {fq_table("async_operations")} SET next_retry_at = NULL
                WHERE bank_id = $1 AND operation_type = '{SYNC_TASK}' AND status = 'pending'
                  AND task_payload->>'session_id' = $2 AND next_retry_at IS NOT NULL
                  AND COALESCE(retry_count, 0) = 0
                """,
                *lit_pair(conn, bank_id, session_id),
            )

    @staticmethod
    def _task_context(task: dict[str, Any]) -> RequestContext:
        from ...models import RequestContext

        return RequestContext(
            internal=True,
            tenant_id=task.get("_tenant_id"),
            api_key_id=task.get("_api_key_id"),
            retry_count=task.get("_retry_count", 0),
        )

    # ------------------------------------------------------------------ sync (worker)

    async def run_sync(self, task: dict[str, Any]) -> None:
        """Keep the session in step with memory: check its settled moments, then save it when due.

        The check comes first: its note has to reach the agent before the agent moves on, and a save
        only submits a retain (the extraction is that retain's own operation), so it never makes a
        check wait long. A check that fails is recorded in the session and the save still runs; a save
        that fails raises, and the operation is retried. What is left (a moment still settling, an idle
        save) parks this operation until the earliest of them, by the database's clock.
        """
        bank_id: str = task["bank_id"]
        session_id: str = task["session_id"]
        rc = self._task_context(task)
        try:
            settle = await self._run_checks(bank_id, session_id, rc)
        except Exception as e:  # notes are best-effort: a broken check must not hold up the save
            logger.warning(f"session checks failed for {bank_id}/{session_id}: {e}")
            settle = None
        save = await self._run_saves(bank_id, session_id, rc)
        wake = [w for w in (settle, save) if w]
        if wake and self._engine._task_backend.can_defer:
            raise DeferOperation(exec_date=min(wake), reason="waiting for the session to settle, save or go idle")

    async def _run_saves(self, bank_id: str, session_id: str, rc: RequestContext) -> datetime | None:
        if not self._engine._task_backend.can_defer:
            # A capped save or a retry can leave more turns with no worker to revisit them.
            while await self._save(bank_id, session_id, rc) is not None:
                pass
            return None
        try:
            return await self._save(bank_id, session_id, rc)
        except RetainPending:
            # Release the worker so it can execute the child. A routine wait
            # must not consume the sync's limited retries for real failures.
            return _now() + timedelta(seconds=5)

    async def _run_checks(self, bank_id: str, session_id: str, rc: RequestContext) -> datetime | None:
        """Check the session's pending moments, one at a time. Returns when a moment that has not
        settled yet may be checked, or None."""
        backend = await self._engine._get_backend()
        key = SessionKey(bank_id, session_id)
        can_defer = self._engine._task_backend.can_defer
        for _ in range(MAX_ROUNDS):
            taken = await take_next_moment(backend, key, can_defer, (self._settle_at, _now))
            if taken.settle_at is not None:
                return taken.settle_at
            if taken.moment is None:
                return None
            if not taken.skipped and taken.state is not None:
                await self._check(key, taken.moment, taken.state, rc)
        return None

    @staticmethod
    def _settle_at(row: Any) -> datetime | None:
        """When the pending moment may be checked, by the database's clock, or None when it may be now."""
        cfg = get_config()
        if row["pending_since"] is None or row["last_event_at"] is None:
            return None
        at = min(
            row["last_event_at"] + timedelta(milliseconds=cfg.session_check_quiet_ms),
            row["pending_since"] + timedelta(milliseconds=cfg.session_check_max_wait_ms),
        )
        return at if at > row["db_now"] else None

    async def _check(
        self,
        key: SessionKey,
        m: W.Moment,
        state: W.WatchState,
        rc: RequestContext,
    ) -> None:
        cfg = CheckConfig(
            timeout_s=CHECK_TIMEOUT_S,
            max_tokens=REFLECT_MAX_TOKENS,
            min_quote_score=MIN_QUOTE_SCORE,
            max_llm_calls=CHECK_MAX_LLM_CALLS,
            validator_operation=SESSION_CHECK_OPERATION,
        )
        callbacks = CheckCallbacks(
            now=_now,
            from_this_session=self._from_this_session,
            source_of=self._source_of,
            record=record_moments,
        )
        await execute_check(self._engine, key, (m, state), (cfg, rc, callbacks))

    async def _from_this_session(
        self, bank_id: str, session_id: str, memory_ids: list[str], rc: RequestContext
    ) -> bool:
        return await is_from_this_session(self._engine, SessionKey(bank_id, session_id), memory_ids, rc)

    async def _source_of(self, memory_ids: list[str], query: SourceQuery) -> SourcePick | None:
        return await find_source_pick(self._engine, memory_ids, query)

    # ------------------------------------------------------------------ save (worker)

    def _idle_deadline(self, row: Any, unsaved: int) -> datetime | None:
        """Only a queue can revisit a session. Measure the quiet window on the database clock."""
        if not self._engine._task_backend.can_defer or row["last_event_at"] is None:
            return None
        if _save_due(int(row["turns_since_save"]), unsaved):
            return None
        idle_at = row["last_event_at"] + timedelta(milliseconds=get_config().session_idle_ms)
        return idle_at if idle_at > row["db_now"] else None

    async def _save(self, bank_id: str, session_id: str, rc: RequestContext) -> datetime | None:
        """Append the turns after ``saved_seq`` to the session's document, when due. Returns when the
        sync should come back for the rest (the idle time, or now for turns left over), or None.

        Three steps, each safe to repeat. (1) Under the session lock, plan the save: the last turn it
        covers and the retain operation id it will use, stored in ``save_plan``. A plan already there
        (an earlier attempt that died) is reused as is. (2) Read those turns from the turn store and
        submit the retain for the planned document with that operation id: the server turns a
        resubmission of a known id into a no-op, so a retried save never writes a turn twice. (3) Wait
        for the retain to finish, deferring the sync while its children are queued or running. Move
        ``saved_seq`` past them and clear the plan; with ``drop_saved_turns``, delete them from the
        store. The delete comes last: a save that dies before it still has its turns to resubmit.

        The turns used to be buffered in the session row as the lines the save would write, and dropped
        from it once saved; now the save reads them from the turn store by ``seq``.
        """
        backend = await self._engine._get_backend()
        key = SessionKey(bank_id, session_id)
        batch = await prepare_save(backend, key, SAVE_MAX_TURNS, self._idle_deadline)
        if not isinstance(batch, SaveBatch):
            return batch
        plan = batch.plan
        turns = await self.turns.read(
            bank_id, session_id, from_seq=batch.saved_seq + 1, to_seq=plan.to_seq, limit=SAVE_MAX_TURNS
        )
        strategy = sanitize_value(batch.settings.strategy)
        config = await self._engine._resolve_retain_config(bank_id, rc, strategy)
        target = resolve_save_target(
            batch.document_id,
            saved_seq=batch.saved_seq,
            operation_id=plan.operation_id,
            store_document_text=config.store_document_text,
        )
        ctx = SaveItemContext(session_id, batch.settings, batch.metadata, DEFAULT_SAVE_CONTEXT)
        item = build_save_batch_item(target, turns, ctx, _saved_lines)
        if item is not None:
            await self._engine.submit_async_retain(
                bank_id, [item], request_context=rc, strategy=strategy, operation_id=plan.operation_id
            )
        progress = await confirm_save(backend, key, plan, target if item is not None else None)
        if progress is None:
            return None
        if progress.drop_turns:
            # The save can finish before the client gets its response. Keep just enough IDs
            # to recognize a retry of the largest valid append, dropping its content immediately.
            await self.turns.drop_up_to(bank_id, session_id, plan.to_seq, ids_kept=MAX_MESSAGES_PER_APPEND)
        return _now() if progress.turns_left else None

    # ------------------------------------------------------------------ reads

    @staticmethod
    def _summary_columns(conn: Any) -> str:
        return summary_columns(conn)

    def _summary(self, conn: Any, r: Any) -> SessionSummary:
        settings = _settings_of(None, conn.parse_json(r["settings"]))
        return SessionSummary(
            session_id=r["session_id"],
            document_id=r["document_id"],
            settings=settings,
            message_count=int(r["message_count"]),
            checked_count=_checked(conn.parse_json(r["outcomes"]) or {}),
            thought_count=int(r["thought_count"]),
            verdicts=conn.parse_json(r["verdicts"]) or {},
            turn_count=int(r["last_seq"]),
            saved_turn_count=int(r["saved_seq"]),
            unsaved_turn_count=int(r["last_seq"]) - int(r["saved_seq"]),
            acked_thought=int(r["acked_thought"]),
            checking=settings.thoughts and _checking(conn.parse_json(r["pending"]) is not None, r["checking_since"]),
            created_at=r["created_at"],
            last_event_at=r["last_event_at"],
            metadata=conn.parse_json(r["metadata"]) or {},
        )

    async def get(self, bank_id: str, session_id: str, *, request_context: RequestContext) -> SessionDetail:
        await self._authorize(bank_id, request_context, read=BankReadOperation.GET_SESSION)
        backend = await self._engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            r = await conn.fetchrow(
                f"""
                SELECT {self._summary_columns(conn)}, {_json_text(conn, "watch_state", "goal")} AS goal,
                       {_json_part(conn, "watch_state", "files")} AS files,
                       turns_since_save, last_turn_end,
                       (SELECT t.message_id FROM {fq_table("session_turns")} t
                        WHERE t.bank_id = $1 AND t.session_id = $2 AND t.seq = s.last_seq) AS last_id
                FROM {fq_table("sessions")} s WHERE bank_id = $1 AND session_id = $2
                """,
                *lit_pair(conn, bank_id, session_id),
            )
            if r is None:
                raise SessionNotFoundError(session_id)
            return SessionDetail(
                **self._summary(conn, r).model_dump(),
                request=r["goal"] or "",
                files=[FileChange.model_validate(f) for f in (conn.parse_json(r["files"]) or [])],
                outcomes=conn.parse_json(r["outcomes"]) or {},
                thoughts=await _thoughts(conn, SessionKey(bank_id, session_id)),
                recent_moments=await _recent_moments(conn, bank_id, session_id),
                turns_since_save=int(r["turns_since_save"]),
                save_every_turns=get_config().session_save_every_turns,
                turn_open=r["last_id"] is not None and r["last_id"] != r["last_turn_end"],
            )

    async def _require(self, bank_id: str, session_id: str) -> None:
        backend = await self._engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            found = await conn.fetchval(
                f"SELECT 1 FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2",
                *lit_pair(conn, bank_id, session_id),
            )
        if found is None:
            raise SessionNotFoundError(session_id)

    async def read_turns(
        self, bank_id: str, session_id: str, *, request_context: RequestContext, **options: Unpack[TurnReadOptions]
    ) -> SessionTurnsResponse:
        page = TurnRange(**options)
        await self._authorize(bank_id, request_context, read=BankReadOperation.GET_SESSION)
        await self._require(bank_id, session_id)
        turns = await self.turns.read(
            bank_id, session_id, from_seq=page.from_seq, to_seq=page.to_seq, limit=page.limit + 1
        )
        return SessionTurnsResponse(items=turns[: page.limit], more=len(turns) > page.limit)

    async def search(
        self, bank_id: str, search: TurnSearch, *, request_context: RequestContext
    ) -> SessionSearchResponse:
        await self._authorize(bank_id, request_context, read=BankReadOperation.SEARCH_SESSIONS)
        await self._engine._require_bank_exists(bank_id)
        found = await self.turns.search(bank_id, search)
        validator = self._engine._operation_validator
        if validator is not None:
            try:
                await validator.on_session_search_complete(
                    SessionSearchResult(
                        bank_id=bank_id,
                        query=search.query,
                        request_context=request_context,
                        result_count=len(found.hits),
                    )
                )
            except Exception as e:  # metering is the extension's concern: the search already ran
                logger.warning(f"Post-session-search hook error (non-fatal): {e}")
        return SessionSearchResponse(hits=found.hits, more=found.more)

    async def activity(
        self,
        bank_id: str,
        *,
        session_id: str | None = None,
        role: str | None = "user",
        start: datetime | None = None,
        end: datetime | None = None,
        bucket_minutes: int = 5,
        request_context: RequestContext,
    ) -> SessionActivity:
        """The bank's (or one session's) turns, only ``role``'s when set (the prompts, by default), and
        thoughts by verdict, counted per ``bucket_minutes`` bucket in ``[start, end)``: what a chart of
        the days needs, in one read instead of every turn. A thought's time is its moment's (``at``):
        when the check ended and the thought was written."""
        await self._authorize(bank_id, request_context, read=BankReadOperation.LIST_SESSIONS)
        await self._engine._require_bank_exists(bank_id)
        if session_id is not None:
            await self._require(bank_id, session_id)
        backend = await self._engine._get_backend()

        async def all_sessions() -> list[str]:
            # Only a turn store that reads session by session asks for the list.
            async with acquire_with_retry(backend) as conn:
                rows = await conn.fetch(
                    f"SELECT session_id FROM {fq_table('sessions')} WHERE bank_id = $1", lit(conn, bank_id)
                )
            return [r["session_id"] for r in rows]

        async with acquire_with_retry(backend) as conn:
            thoughts = await fetch_thought_counts(
                conn, bank_id, session_id, start=start, end=end, bucket_minutes=bucket_minutes
            )
        turns = await self.turns.turn_counts(
            bank_id,
            session_id,
            all_sessions=all_sessions,
            role=role,
            start=start,
            end=end,
            bucket_minutes=bucket_minutes,
        )
        return SessionActivity(bucket_minutes=bucket_minutes, turns=turns, thoughts=thoughts)

    async def update(
        self, bank_id: str, session_id: str, request: SessionUpdateRequest, *, request_context: RequestContext
    ) -> SessionSummary:
        await self._authorize(bank_id, request_context, write=BankWriteOperation.UPDATE_SESSION)
        backend = await self._engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            lit_bank_id, lit_session_id = lit_pair(conn, bank_id, session_id)
            async with conn.transaction():
                raw = await conn.fetchval(
                    f"SELECT settings FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2 FOR UPDATE",
                    lit_bank_id,
                    lit_session_id,
                )
                if raw is None:
                    raise SessionNotFoundError(session_id)
                settings = _settings_of(request, conn.parse_json(raw))
                await conn.execute(
                    f"""
                    UPDATE {fq_table("sessions")} SET settings = $3::jsonb, updated_at = now()
                    WHERE bank_id = $1 AND session_id = $2
                    """,
                    lit_bank_id,
                    lit_session_id,
                    settings.model_dump_json(),
                )
            r = await conn.fetchrow(
                f"SELECT {self._summary_columns(conn)} FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2",
                lit_bank_id,
                lit_session_id,
            )
            summary = self._summary(conn, r)
        if settings.document and summary.unsaved_turn_count:
            await self._queue_sync(bank_id, session_id, request_context)
        return summary

    async def list(
        self, bank_id: str, *, request_context: RequestContext, **options: Unpack[SessionListOptions]
    ) -> SessionListResponse:
        query = SessionListQuery(**options)
        engine = self._engine
        await self._authorize(bank_id, request_context, read=BankReadOperation.LIST_SESSIONS)
        await engine._require_bank_exists(bank_id)
        backend = await engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            agg, rows = await fetch_session_list(conn, bank_id, query)
            totals = SessionTotals(
                thought_count=int(agg["thoughts"]), verdicts={v: int(agg[v]) for v in VERDICTS if int(agg[v])}
            )
            return SessionListResponse(
                items=[self._summary(conn, r) for r in rows],
                total=int(agg["n"]),
                limit=query.limit,
                offset=query.offset,
                totals=totals,
            )

    async def delete(self, bank_id: str, session_id: str, *, request_context: RequestContext) -> None:
        engine = self._engine
        await self._authorize(bank_id, request_context, write=BankWriteOperation.DELETE_SESSION)
        backend = await engine._get_backend()
        async with acquire_with_retry(backend) as conn:
            lit_bank_id, lit_session_id = lit_pair(conn, bank_id, session_id)
            async with conn.transaction():
                status = await conn.execute(
                    f"DELETE FROM {fq_table('sessions')} WHERE bank_id = $1 AND session_id = $2",
                    lit_bank_id,
                    lit_session_id,
                )
                await conn.execute(
                    f"DELETE FROM {fq_table('session_moments')} WHERE bank_id = $1 AND session_id = $2",
                    lit_bank_id,
                    lit_session_id,
                )
                await self.turns.delete_session(conn, bank_id, session_id)
        if status.endswith(" 0"):
            raise SessionNotFoundError(session_id)
