"""Run the shared session save and replay tests on a local Oracle Free instance."""

import os

import pytest
import pytest_asyncio

from tests.test_operation_payload_identity import test_submission_keeps_persisted_and_dispatched_identity_in_sync
from tests.test_parent_retry_atomicity import (
    test_concurrent_retries_and_worker_completion_only_requeue_missing_work,
    test_interrupted_parent_retry_never_exposes_or_keeps_a_partial_requeue,
    test_retry_of_completed_parent_rolls_back_all_child_updates,
)
from tests.test_session_receipt_integrity import (
    test_deleted_child_cannot_confirm_an_unwritten_session,
    test_new_turn_respects_failure_backoff_but_can_wake_an_idle_save,
    test_partial_batch_stays_pending_until_all_twelve_children_finish,
    test_reenabling_text_keeps_a_pending_replace_executable,
    test_stale_completed_parent_cannot_discard_pending_turn,
    test_worker_recovery_rejects_an_incomplete_terminal_batch,
)
from tests.test_session_save_policy_replay import (
    test_replay_marks_turns_saved_only_if_old_target_completed,
    test_save_keeps_turns_if_retain_returns_without_a_receipt,
)
from tests.test_session_terminal_replay import (
    test_cancelled_child_without_rollup_preserves_turns_until_explicit_retry,
    test_cancelled_parent_does_not_strand_already_materialized_child,
    test_concurrent_syncs_after_lost_reply_share_one_committed_batch,
    test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn,
)

__all__ = [
    "test_cancelled_child_without_rollup_preserves_turns_until_explicit_retry",
    "test_cancelled_parent_does_not_strand_already_materialized_child",
    "test_concurrent_retries_and_worker_completion_only_requeue_missing_work",
    "test_concurrent_syncs_after_lost_reply_share_one_committed_batch",
    "test_deleted_child_cannot_confirm_an_unwritten_session",
    "test_interrupted_parent_retry_never_exposes_or_keeps_a_partial_requeue",
    "test_new_turn_respects_failure_backoff_but_can_wake_an_idle_save",
    "test_partial_batch_stays_pending_until_all_twelve_children_finish",
    "test_reenabling_text_keeps_a_pending_replace_executable",
    "test_replay_marks_turns_saved_only_if_old_target_completed",
    "test_retry_of_completed_parent_rolls_back_all_child_updates",
    "test_save_keeps_turns_if_retain_returns_without_a_receipt",
    "test_stale_completed_parent_cannot_discard_pending_turn",
    "test_submission_keeps_persisted_and_dispatched_identity_in_sync",
    "test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn",
    "test_worker_recovery_rejects_an_incomplete_terminal_batch",
]

pytestmark = [pytest.mark.oracle, pytest.mark.memory_backend_incompatible]


@pytest_asyncio.fixture
async def memory(request, monkeypatch, _oracle_admin_dsn):
    """Run the shared session replay scenarios on Oracle without external ML services."""
    from hindsight_api.config import clear_config_cache
    from hindsight_api.engine.cross_encoder import RRFPassthroughCrossEncoder
    from hindsight_api.engine.memory_engine import MemoryEngine
    from hindsight_api.engine.query_analyzer import DateparserQueryAnalyzer
    from hindsight_api.engine.task_backend import WorkerTaskBackend
    from tests.oracle_local import require_local_oracle
    from tests.oracle_wave4_support import StubEmbeddings

    require_local_oracle(_oracle_admin_dsn["dsn"])
    if os.getenv("HINDSIGHT_API_MIGRATION_DATABASE_URL"):
        pytest.fail("Session replay E2E does not accept a migration database override")
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    monkeypatch.setenv("HINDSIGHT_API_LLM_PROVIDER", "mock")
    monkeypatch.setenv("HINDSIGHT_API_RETAIN_LLM_PROVIDER", "mock")
    clear_config_cache()
    engine = MemoryEngine(
        db_url=request.getfixturevalue("oracle_db_url"),
        memory_llm_provider="mock",
        memory_llm_model="mock",
        embeddings=StubEmbeddings(),
        cross_encoder=RRFPassthroughCrossEncoder(),
        query_analyzer=DateparserQueryAnalyzer(),
        run_migrations=False,
        task_backend=WorkerTaskBackend(),
        skip_llm_verification=True,
    )
    try:
        await engine.initialize()
        yield engine
    finally:
        await engine.close()
        clear_config_cache()
