"""Background task handler routing, completion marking, and error/retry policy."""

from __future__ import annotations

import traceback
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..worker.backpressure import is_store_backpressure
from ..worker.exceptions import format_task_error
from . import memory_engine as me
from .audit import audit_context
from .embeddings import is_embedding_model_mismatch
from .retain.embedding_utils import EmbeddingsUnavailableError

if TYPE_CHECKING:
    from .memory_engine import MemoryEngine


_SIMPLE_TASK_HANDLERS: dict[str, str] = {
    "batch_retain": "_handle_batch_retain",
    "file_convert_retain": "_handle_file_convert_retain",
    "import_documents": "_handle_import_documents",
    "export_documents": "_handle_export_documents",
    "export_bank": "_handle_export_bank",
    "import_bank": "_handle_import_bank",
    "clone_bank": "_handle_clone_bank",
    "delete_documents": "_handle_delete_documents",
    "graph_maintenance": "_handle_graph_maintenance",
    "vector_index_maintenance": "_handle_vector_index_maintenance",
    "webhook_delivery": "_handle_webhook_delivery",
}


@dataclass(frozen=True, slots=True)
class TaskDispatch:
    """Envelope describing a claimed background task invocation."""

    task_dict: dict[str, Any]
    task_type: str | None
    operation_id: str | None
    schema: str | None

    @property
    def bank_id(self) -> str | None:
        return self.task_dict.get("bank_id")

    @property
    def target_bank_id(self) -> str | None:
        return self.task_dict.get("target_bank_id")

    def bound_banks(self) -> Iterator[str]:
        return (bank for bank in (self.bank_id, self.target_bank_id) if bank and me.job_bank_bound(bank))

    def is_deleted_target(self, bank_id: str | None) -> bool:
        return (
            self.task_type in ("import_bank", "clone_bank")
            and bool(bank_id)
            and bank_id == self.target_bank_id
            and bank_id != self.bank_id
        )


@dataclass(frozen=True, slots=True)
class _DispatchOutcome:
    handled: bool
    consolidation_result: dict[str, Any] | None = None
    refresh_event: Any = None


@dataclass(frozen=True, slots=True)
class _DeletedBankOutcome:
    is_deleted_target: bool
    log_detail: str
    error_text: str


class TaskDispatcher:
    """Executes background tasks and translates outcomes into status updates or retries."""

    __slots__ = ("_engine",)

    def __init__(self, engine: "MemoryEngine") -> None:
        self._engine = engine

    async def dispatch(self, dispatch: TaskDispatch) -> None:
        """Run a task's handler and record its outcome or classify failures for the poller."""
        async with audit_context(
            self._engine._audit_logger,
            dispatch.task_type or "unknown",
            "system",
            dispatch.bank_id,
            request=dispatch.task_dict,
        ) as audit_entry:
            try:
                await self._run_task(dispatch, audit_entry)
            except (me.RetryTaskAt, me.DeferOperation):
                raise
            except me.BankDeletedError as e:
                await self._handle_bank_deleted(dispatch, e, audit_entry)
            except Exception as e:
                await self._handle_task_exception(dispatch, e, audit_entry)

    async def _run_task(self, dispatch: TaskDispatch, audit_entry: Any) -> None:
        me.set_stage(f"task.{dispatch.task_type}")
        outcome = await self._invoke_handler(dispatch)
        if not outcome.handled:
            return
        await self._mark_succeeded(dispatch, outcome)
        audit_entry.response = {"status": "completed", "operation_id": dispatch.operation_id}

    async def _invoke_handler(self, dispatch: TaskDispatch) -> _DispatchOutcome:
        task_type = dispatch.task_type
        simple_method = _SIMPLE_TASK_HANDLERS.get(task_type or "")
        if simple_method is not None:
            await getattr(self._engine, simple_method)(dispatch.task_dict)
            return _DispatchOutcome(handled=True)
        return await self._invoke_special_handler(dispatch)

    async def _invoke_special_handler(self, dispatch: TaskDispatch) -> _DispatchOutcome:
        task_type = dispatch.task_type
        if task_type == "consolidation":
            result = await self._engine._handle_consolidation(dispatch.task_dict)
            return _DispatchOutcome(handled=True, consolidation_result=result)
        if task_type == "refresh_mental_model":
            event = self._engine._mental_model_refreshed_event(
                dispatch.task_dict, "completed", await self._engine._handle_refresh_mental_model(dispatch.task_dict)
            )
            return _DispatchOutcome(handled=True, refresh_event=event)
        if task_type == "knowledge_ingest":
            from ..knowledge.service import run_ingest_task

            await run_ingest_task(self._engine, dispatch.task_dict)
            return _DispatchOutcome(handled=True)
        if task_type == "session_sync":
            await self._engine.sessions.run_sync(dispatch.task_dict)
            return _DispatchOutcome(handled=True)

        me.logger.error(f"Unknown task type: {task_type}")
        if dispatch.operation_id:
            await self._engine._delete_operation_record(dispatch.operation_id)
        return _DispatchOutcome(handled=False)

    async def _mark_succeeded(self, dispatch: TaskDispatch, outcome: _DispatchOutcome) -> None:
        if not dispatch.operation_id or dispatch.task_type in ("file_convert_retain",):
            return
        if dispatch.task_type == "consolidation":
            await self._engine._mark_operation_completed_and_fire_webhook(
                operation_id=dispatch.operation_id,
                bank_id=dispatch.task_dict.get("bank_id", ""),
                status="completed",
                result=outcome.consolidation_result,
                schema=dispatch.schema,
            )
            return
        if outcome.refresh_event is not None:
            await self._engine._mark_operation_completed_and_fire_webhook(
                operation_id=dispatch.operation_id,
                bank_id=dispatch.task_dict.get("bank_id", ""),
                status="completed",
                result=None,
                schema=dispatch.schema,
                event=outcome.refresh_event,
            )
            return
        await self._engine._mark_operation_completed(dispatch.operation_id)

    async def _handle_bank_deleted(self, dispatch: TaskDispatch, error: Exception, audit_entry: Any) -> None:
        is_deleted_target = dispatch.is_deleted_target(dispatch.target_bank_id)
        log_detail = f"after target bank delete: {error}" if is_deleted_target else str(error)
        outcome = _DeletedBankOutcome(is_deleted_target=is_deleted_target, log_detail=log_detail, error_text=str(error))
        await self._record_deleted_bank_outcome(dispatch, outcome, audit_entry)

    async def _handle_task_exception(self, dispatch: TaskDispatch, error: Exception, audit_entry: Any) -> None:
        self._raise_if_provider_or_embeddings_deferred(dispatch, error)
        if await self._handle_deleted_bank_fk_violation(dispatch, error, audit_entry):
            return
        self._raise_if_model_mismatch_or_backpressure(dispatch, error)
        await self._log_and_classify_failure(dispatch, error)

    def _raise_if_provider_or_embeddings_deferred(self, dispatch: TaskDispatch, error: Exception) -> None:
        if isinstance(error, me.ProviderRateLimitResetError):
            me.logger.warning(f"Task deferred until provider quota resets at {error.retry_at}: {error}")
            raise me.DeferOperation(exec_date=error.retry_at, reason=str(error)) from error
        if isinstance(error, EmbeddingsUnavailableError):
            me.logger.warning(f"Task {dispatch.task_type} deferred, embeddings backend unavailable: {error}")
            defer_until = me.datetime.now(me.UTC) + me.timedelta(seconds=me._EMBEDDINGS_DOWN_DEFER_SECONDS)
            raise me.DeferOperation(exec_date=defer_until, reason=str(error)) from error

    def _raise_if_model_mismatch_or_backpressure(self, dispatch: TaskDispatch, error: Exception) -> None:
        if is_embedding_model_mismatch(error):
            me.logger.warning(
                f"Task deferred: {dispatch.task_type} needs a server on the new embedding model ({error})"
            )
            defer_until = me.datetime.now(me.UTC) + me.timedelta(seconds=60)
            raise me.DeferOperation(exec_date=defer_until, reason=str(error)) from error
        if is_store_backpressure(error):
            raise

    async def _log_and_classify_failure(self, dispatch: TaskDispatch, error: Exception) -> None:
        error_message = format_task_error(error)
        me.logger.error(
            f"Task execution failed: {dispatch.task_type}, operation_id: {dispatch.operation_id}, "
            f"error: {error_message}",
            exc_info=True,
        )
        error_traceback = traceback.format_exc()

        if self._is_non_retryable_by_task_type(dispatch.task_type, error):
            me.logger.error(f"Not retrying task {dispatch.task_type} (non-retryable), marking as failed")
            if dispatch.operation_id:
                await self._engine._mark_operation_failed(dispatch.operation_id, error_message, error_traceback)
            return

        if me._is_non_retryable_task_error(error):
            await self._handle_deterministic_failure(dispatch, error, (error_message, error_traceback))
            return

        await self._handle_retryable_failure(dispatch, error, error_message)

    async def _handle_deleted_bank_fk_violation(
        self, dispatch: TaskDispatch, error: Exception, audit_entry: Any
    ) -> bool:
        if not me._is_foreign_key_violation(error):
            return False
        for candidate_bank in dispatch.bound_banks():
            try:
                await me.assert_job_bank_alive_on_pool(await self._engine._get_backend(), candidate_bank)
            except me.BankDeletedError as bank_gone:
                is_deleted_target = dispatch.is_deleted_target(candidate_bank)
                kind = "deleted target bank" if is_deleted_target else "deleted bank"
                outcome = _DeletedBankOutcome(
                    is_deleted_target=is_deleted_target,
                    log_detail=f"after FK violation on {kind} {candidate_bank}: {bank_gone}",
                    error_text=str(bank_gone),
                )
                await self._record_deleted_bank_outcome(dispatch, outcome, audit_entry)
                return True
        return False

    async def _record_deleted_bank_outcome(
        self, dispatch: TaskDispatch, outcome: _DeletedBankOutcome, audit_entry: Any
    ) -> None:
        if outcome.is_deleted_target:
            me.logger.info(f"Failing {dispatch.task_type} (operation {dispatch.operation_id}) {outcome.log_detail}")
            if dispatch.operation_id:
                await self._engine._mark_operation_failed(dispatch.operation_id, outcome.error_text, "")
            audit_entry.response = {"status": "failed", "operation_id": dispatch.operation_id}
            return
        sep = " " if outcome.log_detail.startswith("after ") else ": "
        me.logger.info(f"Dropping {dispatch.task_type} (operation {dispatch.operation_id}){sep}{outcome.log_detail}")
        audit_entry.response = {"status": "dropped", "operation_id": dispatch.operation_id}

    def _is_non_retryable_by_task_type(self, task_type: str | None, error: Exception) -> bool:
        return task_type == "file_convert_retain" or (task_type == "knowledge_ingest" and isinstance(error, ValueError))

    async def _handle_deterministic_failure(
        self, dispatch: TaskDispatch, error: Exception, error_info: tuple[str, str]
    ) -> None:
        error_message, error_traceback = error_info
        me.logger.error(f"Not retrying task {dispatch.task_type} (deterministic failure): {type(error).__name__}")
        if dispatch.task_type == "refresh_mental_model":
            await self._engine._pause_automatic_refresh_after_final_failure(dispatch.task_dict, error)
            if dispatch.operation_id:
                await self._engine._fire_mental_model_refresh_failed_webhook(
                    dispatch.task_dict, error, error_message, dispatch.schema
                )
        if dispatch.task_type == "consolidation" and dispatch.operation_id:
            await self._engine._fire_consolidation_webhook(
                bank_id=dispatch.task_dict.get("bank_id", ""),
                operation_id=dispatch.operation_id,
                status="failed",
                result=None,
                error_message=error_message,
                schema=dispatch.schema,
            )
        if dispatch.operation_id:
            await self._engine._mark_operation_failed(dispatch.operation_id, error_message, error_traceback)

    async def _handle_retryable_failure(self, dispatch: TaskDispatch, error: Exception, error_message: str) -> None:
        if dispatch.task_type == "consolidation" and dispatch.operation_id:
            await self._handle_consolidation_retry(dispatch, error_message)
            return

        config = me.get_config()
        retry_count = dispatch.task_dict.get("_retry_count", 0)
        if retry_count < config.worker_max_retries:
            retry_at = me.datetime.now(me.UTC) + me.timedelta(seconds=config.worker_task_retry_backoff_seconds)
            raise me.RetryTaskAt(retry_at=retry_at, message=error_message)
        if dispatch.task_type == "refresh_mental_model":
            await self._engine._pause_automatic_refresh_after_final_failure(dispatch.task_dict, error)
            if dispatch.operation_id:
                await self._engine._fire_mental_model_refresh_failed_webhook(
                    dispatch.task_dict, error, error_message, dispatch.schema
                )
        raise

    async def _handle_consolidation_retry(self, dispatch: TaskDispatch, error_message: str) -> None:
        operation_id = dispatch.operation_id
        assert operation_id is not None
        bank_id_for_dedup = dispatch.task_dict.get("bank_id", "")
        superseded_by = (
            await self._engine._find_other_pending_consolidation(
                bank_id=bank_id_for_dedup,
                operation_id=operation_id,
            )
            if bank_id_for_dedup
            else None
        )
        if superseded_by:
            me.logger.info(
                f"Consolidation {operation_id} for bank {bank_id_for_dedup} hit "
                f"transient error; consolidation {superseded_by} is already pending for "
                f"this bank — skipping retry, marking superseded."
            )
            await self._engine._mark_operation_superseded(operation_id, superseded_by, error_message)
            return

        await self._engine._fire_consolidation_webhook(
            bank_id=bank_id_for_dedup,
            operation_id=operation_id,
            status="failed",
            result=None,
            error_message=error_message,
            schema=dispatch.schema,
        )
        retry_count = dispatch.task_dict.get("_retry_count", 0)
        backoff = me._consolidation_retry_backoff_seconds(retry_count)
        retry_at = me.datetime.now(me.UTC) + me.timedelta(seconds=backoff)
        raise me.RetryTaskAt(retry_at=retry_at, message=error_message)
