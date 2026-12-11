from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from hindsight_api import MemoryEngine, RequestContext
from hindsight_api.engine import memory_engine as engine_mod
from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import _convert_row_from_oracle
from hindsight_api.engine.memory_engine import PageTagFilter, SearchRequest
from hindsight_api.engine.reflect.tools import tool_search_observations
from hindsight_api.mcp_tools import _do_get_page, _do_get_page_tree

RC = RequestContext(tenant_id="default")


async def test_oracle_page_reads_use_the_mental_model_tags_and_stale_scope(monkeypatch):
    since = datetime(2026, 1, 1, tzinfo=UTC)
    page_row = {
        "id": "page-1",
        "bank_id": "bank-1",
        "parent_id": None,
        "kind": "page",
        "name": "Policy",
        "mental_model_id": "model-1",
        "sort_order": 0,
        "created_at": since,
        "updated_at": since,
        "mm_tags": '["policy"]',
        "mm_source_query": "What is the policy?",
        "mm_last_refreshed_at": since,
        "mm_last_memory_seen_at": since,
        "mm_trigger": None,
        "mm_content": "The policy.",
    }
    model_row = {
        "id": "model-1",
        "bank_id": "bank-1",
        "name": "Policy",
        "tags": '["policy"]',
        "last_refreshed_at": since,
        "last_memory_seen_at": since,
        "created_at": since,
        "trigger": None,
    }

    def from_oracle(row):
        return dict(zip(row, _convert_row_from_oracle(list(row), tuple(row.values())), strict=True))

    conn = AsyncMock()
    conn.fetch.side_effect = [[from_oracle(page_row)], [from_oracle(model_row)]]
    conn.fetchrow.return_value = from_oracle(page_row)
    conn.fetchval.return_value = 1

    @asynccontextmanager
    async def acquire(_backend):
        yield conn

    monkeypatch.setattr(engine_mod, "acquire_with_retry", acquire)
    engine = MemoryEngine.__new__(MemoryEngine)
    engine._operation_validator = None
    engine._get_backend = AsyncMock()
    engine._authenticate_tenant = AsyncMock()
    engine._require_bank_exists = AsyncMock()
    engine._page_read_filter = AsyncMock(return_value=PageTagFilter(tags=["policy"], tags_match="any_strict"))
    engine._tag_scope = AsyncMock(return_value=None)
    engine._gate_mental_model_read = AsyncMock()
    engine._record_mental_model_read = AsyncMock()
    engine._record_mental_model_list_read = AsyncMock()

    async def check_scopes(_conn, _bank_id, scopes):
        return {key: scope.tags != ["policy"] for key, scope in scopes.items()}

    engine.compute_mental_models_are_stale = check_scopes
    tree = await _do_get_page_tree(engine, "bank-1", RC)
    page = await _do_get_page(engine, "bank-1", RC, page_id="page-1")
    models = await engine.list_mental_models("bank-1", detail="metadata", with_staleness=True, request_context=RC)

    (node,) = tree["roots"]
    assert node["tags"] == page["tags"] == models.items[0]["tags"] == ["policy"]
    assert node["is_stale"] is page["is_stale"] is models.items[0]["is_stale"] is False


@pytest.mark.parametrize("error_kind", ["oracle", "empty"])
async def test_search_observations_reports_literal_recall_error(monkeypatch, error_kind):
    if error_kind == "oracle":
        oracledb = pytest.importorskip("oracledb")
        from oracledb.errors import _Error

        detail = "ORA-00942: table or view does not exist"
        error = oracledb.DatabaseError(_Error(detail, code=942))
    else:
        error = ValueError()
        detail = "ValueError()"

    engine = MemoryEngine.__new__(MemoryEngine)
    engine._get_read_backend = AsyncMock()
    engine.embeddings = object()
    engine.query_analyzer = None
    request = SearchRequest(
        bank_id="bank-1",
        query="policy",
        fact_type=["observation"],
        thinking_budget=1,
        max_tokens=100,
        enable_trace=False,
        enable_temporal_retrieval=False,
        quiet=True,
    )

    async def recall(**_kwargs):
        return await engine._search_with_retries(request)

    engine.recall_async = recall
    monkeypatch.setattr(engine_mod.embedding_utils, "generate_embeddings_batch", AsyncMock(side_effect=error))
    with pytest.raises(RuntimeError, match="Failed to search memories") as raised:
        await tool_search_observations(engine, "bank-1", "policy", RC)

    assert detail in str(raised.value)
    assert "_Error object at" not in str(raised.value)
    assert raised.value.__cause__ is error


async def test_oracle_entity_resolution_keys_results_by_the_requested_name():
    ops = OracleOps()
    conn = AsyncMock()
    conn.fetch.side_effect = [
        [{"id": "entity-1", "canonical_name": "İstanbul", "name_lower": "istanbul", "input_name": "İstanbul"}],
        [{"id": "entity-1", "canonical_name": "İstanbul", "name_lower": "istanbul", "input_name": "İstanbul"}],
    ]

    inserted = await ops.bulk_insert_entities(conn, "entities", "bank-1", ["İstanbul"], [None], ["regular"])
    (fallback,) = await ops.fetch_missing_entity_ids(conn, "entities", "bank-1", ["İstanbul"])

    assert inserted["İstanbul".lower()] == "entity-1"
    assert fallback["id"] == "entity-1"
    assert fallback["input_name"] == "İstanbul"
    conn.executemany.assert_awaited_once()
    assert conn.fetch.await_count == 2
