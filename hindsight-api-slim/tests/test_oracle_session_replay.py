"""Run the shared session save and replay tests on a local Oracle Free instance."""

import os

import pytest
import pytest_asyncio

from tests.test_session_save_policy_replay import (
    test_replay_marks_turns_saved_only_if_old_target_completed,  # noqa: F401
    test_save_keeps_turns_if_retain_returns_without_a_receipt,  # noqa: F401
)
from tests.test_session_terminal_replay import (
    test_cancelled_child_without_rollup_preserves_turns_until_explicit_retry,  # noqa: F401
    test_cancelled_parent_does_not_strand_already_materialized_child,  # noqa: F401
    test_concurrent_syncs_after_lost_reply_share_one_committed_batch,  # noqa: F401
    test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn,  # noqa: F401
)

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
