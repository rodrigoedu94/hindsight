"""Run the shared session save and replay tests with the guarded ATP runner."""

import pytest

from tests.test_operation_payload_identity import test_submission_keeps_persisted_and_dispatched_identity_in_sync
from tests.test_parent_retry_atomicity import (
    test_concurrent_retries_and_worker_completion_only_requeue_missing_work,
    test_defer_matches_each_processing_claim,
    test_interrupted_parent_retry_never_exposes_or_keeps_a_partial_requeue,
    test_parent_retry_rejects_a_still_active_cancelled_child,
    test_partial_defer_replay_preserves_reclaimed_primary,
    test_retry_of_completed_parent_rolls_back_all_child_updates,
    test_stale_worker_retry_cannot_reopen_finished_or_reclaimed_work,
)
from tests.test_session_receipt_integrity import (
    test_deleted_child_cannot_confirm_an_unwritten_session,
    test_new_turn_respects_failure_backoff_but_can_wake_an_idle_save,
    test_partial_batch_stays_pending_until_all_twelve_children_finish,
    test_pruning_preserves_parent_and_child_of_an_open_save_plan,
    test_reenabling_text_keeps_a_pending_replace_executable,
    test_unreliable_parent_cannot_discard_or_resubmit_a_pending_turn,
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
    "test_defer_matches_each_processing_claim",
    "test_deleted_child_cannot_confirm_an_unwritten_session",
    "test_interrupted_parent_retry_never_exposes_or_keeps_a_partial_requeue",
    "test_new_turn_respects_failure_backoff_but_can_wake_an_idle_save",
    "test_parent_retry_rejects_a_still_active_cancelled_child",
    "test_pruning_preserves_parent_and_child_of_an_open_save_plan",
    "test_stale_worker_retry_cannot_reopen_finished_or_reclaimed_work",
    "test_partial_defer_replay_preserves_reclaimed_primary",
    "test_partial_batch_stays_pending_until_all_twelve_children_finish",
    "test_reenabling_text_keeps_a_pending_replace_executable",
    "test_replay_marks_turns_saved_only_if_old_target_completed",
    "test_retry_of_completed_parent_rolls_back_all_child_updates",
    "test_save_keeps_turns_if_retain_returns_without_a_receipt",
    "test_unreliable_parent_cannot_discard_or_resubmit_a_pending_turn",
    "test_submission_keeps_persisted_and_dispatched_identity_in_sync",
    "test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn",
    "test_worker_recovery_rejects_an_incomplete_terminal_batch",
]

pytestmark = [pytest.mark.asyncio, pytest.mark.oracle, pytest.mark.memory_backend_incompatible]
