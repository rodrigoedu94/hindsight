"""Tests for Oracle Knowledge Bank service/UUID binding and live Oracle integration."""

from __future__ import annotations

import array
import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hindsight_api.engine.db.oracle import OracleLiteralStr, _convert_arg
from hindsight_api.knowledge.service import KnowledgeService
from hindsight_api.knowledge.store import SearchFilters
from hindsight_api.knowledge.store_oracle import OracleKnowledgeStore
from tests.oracle_kb_plan import check_candidate_plans


class _FakeConn:
    backend_type = "oracle"

    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple]] = []
        self.fetch_responses: list[list[dict]] = []
        self.fetchval_responses: list[object] = []
        self.fetchrow_responses: list[dict | None] = []

    @asynccontextmanager
    async def transaction(self):
        yield

    async def execute(self, sql: str, *args):
        self.executed.append((" ".join(sql.split()), args))
        return "OK"

    async def fetch(self, sql: str, *args):
        self.executed.append((" ".join(sql.split()), args))
        return self.fetch_responses.pop(0) if self.fetch_responses else []

    async def fetchval(self, sql: str, *args):
        self.executed.append((" ".join(sql.split()), args))
        return self.fetchval_responses.pop(0) if self.fetchval_responses else None

    async def fetchrow(self, sql: str, *args):
        self.executed.append((" ".join(sql.split()), args))
        return self.fetchrow_responses.pop(0) if self.fetchrow_responses else None


def _kb_cm_backend(c: Any, ops_obj: Any = None) -> Any:
    @asynccontextmanager
    async def _acquire():
        yield c

    return SimpleNamespace(backend_type="oracle", _wraps_backend=True, acquire=_acquire, ops=ops_obj)


def _make_kb_test_engine(backend: Any) -> Any:
    from hindsight_api.engine.memory_engine import MemoryEngine

    eng = MemoryEngine.__new__(MemoryEngine)
    eng._initialized = True
    eng._tenant_extension = None
    eng._operation_validator = None
    eng._active_operation_canceller = None
    eng._active_bank_operations_canceller = None
    eng._finish_bank_delete = None
    eng._bank_stats_cache = SimpleNamespace(invalidate=AsyncMock())
    eng._delete_files_quietly = AsyncMock()
    eng._submit_vector_index_maintenance_quietly = AsyncMock()
    eng._authenticate_tenant = AsyncMock(return_value=None)
    eng._refuse_bank_wide_if_scoped = AsyncMock(return_value=None)
    eng._backend = backend
    eng._get_backend = AsyncMock(return_value=backend)
    eng._config_resolver = SimpleNamespace(
        resolve_full_config=AsyncMock(return_value=SimpleNamespace(enable_auto_consolidation=False))
    )
    return eng


@pytest.mark.asyncio
async def test_knowledge_service_oracle_create_list_and_overrides():
    conn = _FakeConn()
    backend = _kb_cm_backend(conn)
    engine = SimpleNamespace(
        _db_backend=backend,
        _get_backend=AsyncMock(return_value=backend),
        _operation_validator=None,
        _authenticate_tenant=AsyncMock(),
    )
    svc = KnowledgeService(engine)  # ty: ignore[invalid-argument-type]
    assert isinstance(svc.store, OracleKnowledgeStore)

    conn.fetchval_responses.extend([None])
    conn.fetchrow_responses.append({"bank_id": "kb-ora", "created_at": datetime.now(timezone.utc)})
    conn.fetch_responses.append([])
    with (
        patch.object(svc, "_ready", AsyncMock()),
        patch("hindsight_api.knowledge.service.bank_aliases.refuse_alias_as_bank_id_on_conn", AsyncMock()),
    ):
        info = await svc.create_bank("kb-ora", MagicMock())
    assert info.bank_id == "kb-ora" and any("MERGE INTO" in sql for sql, _ in conn.executed)

    conn.fetch_responses.extend([[{"bank_id": "kb-ora", "created_at": datetime.now(timezone.utc), "total": 1}], []])
    with patch.object(svc, "_ready", AsyncMock()):
        page = await svc.list_banks(MagicMock(), limit=10, offset=0, q="ora")
    assert page.total == 1 and any("INSTR(LOWER(bank_id)" in sql for sql, _ in conn.executed)

    conn.fetchval_responses.append(json.dumps({"unrelated_key": "keep", "kb_text_passage_tokens": 256}))
    with patch.object(svc, "_open_bank", AsyncMock()):
        await svc.reset_bank_config("kb-ora", MagicMock())
    update_sql, update_args = next((s, a) for s, a in conn.executed if s.startswith("UPDATE ") and "SET config =" in s)
    assert "SYSTIMESTAMP" in update_sql
    saved_cfg = json.loads(update_args[0])
    assert saved_cfg["unrelated_key"] == "keep" and "kb_text_passage_tokens" not in saved_cfg


@pytest.mark.asyncio
async def test_oracle_uuid_shaped_bank_id_and_tags_stay_str():
    from hindsight_api.knowledge._oracle_kb_common import _oracle_tags_predicate

    uuid_bank = "11111111-2222-3333-4444-555555555555"
    uuid_tag = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    conn = _FakeConn()
    conn.fetchval_responses.append(0)
    conn.fetch_responses.append([])
    store = OracleKnowledgeStore(AsyncMock(return_value=_kb_cm_backend(conn)))

    await store.list_documents(uuid_bank, limit=10, offset=0, tags=[uuid_tag])
    count_sql, count_args = next((s, a) for s, a in conn.executed if s.startswith("SELECT COUNT(*)"))
    assert "JSON_EXISTS(tags" in count_sql
    assert all(isinstance(arg, OracleLiteralStr) and isinstance(_convert_arg(arg), str) for arg in count_args)

    params: list[object] = []
    pred = _oracle_tags_predicate([uuid_tag], params, "d.", "exact")
    assert "JSON_EXISTS" in pred and len(params) == 2 and isinstance(params[0], OracleLiteralStr)


@pytest.mark.asyncio
async def test_oracle_bank_kind_and_service_preserve_uuid_bank_id():
    from hindsight_api.engine import bank_aliases
    from hindsight_api.engine.retain import bank_utils

    uuid_bank = "11111111-2222-3333-4444-555555555555"
    conn = _FakeConn()
    conn.fetchval_responses.append("knowledge")
    assert await bank_utils.bank_kind_on_conn(conn, uuid_bank) == "knowledge"  # ty: ignore[invalid-argument-type]
    assert isinstance(conn.executed[0][1][0], OracleLiteralStr)

    backend = _kb_cm_backend(conn)
    engine = SimpleNamespace(
        _db_backend=backend,
        _get_backend=AsyncMock(return_value=backend),
        _operation_validator=None,
        _authenticate_tenant=AsyncMock(),
        _file_storage=SimpleNamespace(delete_prefix=AsyncMock()),
        delete_bank=AsyncMock(),
        list_operations=AsyncMock(return_value={"total": 0, "operations": []}),
        get_operation_status=AsyncMock(return_value={"status": "completed"}),
        cancel_operation=AsyncMock(return_value={"success": True}),
        retry_operation=AsyncMock(return_value={"success": True}),
        delete_operation=AsyncMock(return_value={"success": True}),
    )
    svc = KnowledgeService(engine)  # ty: ignore[invalid-argument-type]
    rc = MagicMock()
    with patch.object(svc, "_open_bank", AsyncMock()):
        await svc.list_operations(uuid_bank, rc, status=None, task_type=None, limit=10, offset=0, exclude_parents=False)
        await svc.get_operation(uuid_bank, "op-1", rc, include_payload=False)
        await svc.cancel_operation(uuid_bank, "op-1", rc)
        await svc.retry_operation(uuid_bank, "op-1", rc)
        await svc.delete_operation(uuid_bank, "op-1", rc)

    for mock_fn in (
        engine.list_operations,
        engine.get_operation_status,
        engine.cancel_operation,
        engine.retry_operation,
        engine.delete_operation,
    ):
        assert mock_fn.await_args.kwargs["_knowledge_bank"] is True
        assert isinstance(mock_fn.await_args.args[0], OracleLiteralStr)

    conn.fetchval_responses.append(None)
    await bank_aliases.refuse_alias_as_bank_id_on_conn(conn, uuid_bank)  # ty: ignore[invalid-argument-type]
    assert isinstance(conn.executed[-1][1][0], OracleLiteralStr)


@pytest.mark.asyncio
async def test_uuid_knowledge_bank_delete_and_cache_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    from hindsight_api.engine import bank_info_cache
    from hindsight_api.engine.bank_stats_cache import BankStatsCache
    from hindsight_api.engine.retain.bank_utils import bank_kind_cached
    from hindsight_api.models import RequestContext

    uuid_bank = "11111111-2222-3333-4444-555555555555"
    conn = _FakeConn()
    conn.fetchrow_responses.append({"bank_id": uuid_bank, "internal_id": str(uuid.uuid4())})
    conn.fetch_responses.append([{"alias": "alias-1"}])
    conn.fetchval_responses.extend(["knowledge", str(uuid.uuid4())])

    backend = _kb_cm_backend(conn, SimpleNamespace(drop_bank_vector_indexes=AsyncMock()))
    del_store = SimpleNamespace(
        store_owned_for=lambda _b: True,
        count_bank_contents=AsyncMock(return_value=SimpleNamespace(memory_units=0, entities=0, documents=0)),
        purge_bank_rows=AsyncMock(return_value=[]),
        drop_bank_storage=AsyncMock(),
    )
    eng = _make_kb_test_engine(backend)
    eng._file_storage = SimpleNamespace(delete_prefix=AsyncMock())
    eng.sessions = SimpleNamespace(turns=SimpleNamespace(bank_deleted=AsyncMock()))
    service = KnowledgeService(eng)
    monkeypatch.setattr(bank_info_cache, "_cache", BankStatsCache(ttl_seconds=60, max_entries=8))
    monkeypatch.setattr(service, "_open_bank", AsyncMock())
    monkeypatch.setattr(service, "_on_delete_complete", AsyncMock())
    monkeypatch.setattr(
        service,
        "_store",
        SimpleNamespace(
            bank_stats=AsyncMock(return_value={}),
            delete_some_documents=AsyncMock(return_value=0),
            list_documents=AsyncMock(return_value=SimpleNamespace(documents=[])),
            bank_deleted=AsyncMock(),
        ),
    )

    assert await bank_kind_cached(backend, uuid_bank) == "knowledge"
    with patch("hindsight_api.engine.memories.get_memories", return_value=del_store):
        await service.delete_bank(uuid_bank, RequestContext())
    assert await bank_kind_cached(backend, uuid_bank) is None
    bank_queries = [
        args[0]
        for sql, args in conn.executed
        if ("banks" in sql or "bank_aliases" in sql) and "WHERE bank_id = $1" in sql
    ]
    assert bank_queries and all(isinstance(arg, OracleLiteralStr) for arg in bank_queries)


@pytest.mark.asyncio
async def test_uuid_knowledge_bank_rollup_reconcile_and_op_controls() -> None:
    from hindsight_api.engine.db.ops_oracle import OracleOps
    from hindsight_api.engine.operation_metadata import KnowledgeIngestParentMetadata
    from hindsight_api.models import RequestContext
    from hindsight_api.worker.poller import WorkerPoller

    uuid_bank = "11111111-2222-3333-4444-555555555555"
    parent_op_id, child_op_id = str(uuid.uuid4()), str(uuid.uuid4())
    ops = OracleOps()
    ops_conn = _FakeConn()
    await ops.fetch_reconcilable_batch_parents(ops_conn, "async_operations")  # type: ignore[arg-type]
    assert "IN ('batch_retain', 'knowledge_ingest')" in ops_conn.executed[-1][0]

    p_conn = _FakeConn()
    p_conn.fetchrow_responses.extend(
        [
            {"bank_id": uuid_bank, "result_metadata": {"parent_operation_id": parent_op_id}},
            {"operation_id": parent_op_id},
        ]
    )
    p_conn.fetch_responses.append([{"status": "completed", "error_message": None}])
    poller = WorkerPoller(backend=_kb_cm_backend(p_conn), worker_id="w1", executor=AsyncMock())
    await poller._maybe_update_parent_operation(child_op_id, None, p_conn)
    assert isinstance(p_conn.executed[1][1][1], OracleLiteralStr) and isinstance(
        p_conn.executed[2][1][0], OracleLiteralStr
    )

    meta = KnowledgeIngestParentMetadata(document_ids=["doc-1"], num_sub_batches=1).to_dict()
    assert meta["is_parent"] is True
    rec_conn = _FakeConn()
    rec_conn.fetchrow_responses.append({"status": "pending"})
    rec_conn.fetch_responses.append([{"status": "completed", "error_message": None}])
    rec_backend = _kb_cm_backend(
        rec_conn,
        SimpleNamespace(
            fetch_reconcilable_batch_parents=AsyncMock(
                return_value=[{"operation_id": uuid.UUID(parent_op_id), "bank_id": uuid_bank}]
            )
        ),
    )
    assert (
        await WorkerPoller(backend=rec_backend, worker_id="w1", executor=AsyncMock())._reconcile_orphaned_parents(None)
        == 1
    )  # type: ignore[arg-type]
    siblings_call = next(args for sql, args in rec_conn.executed if "result_metadata::jsonb @>" in sql)
    assert isinstance(siblings_call[0], OracleLiteralStr)

    cancel_conn = _FakeConn()
    cancel_conn.fetchrow_responses.extend(
        [{"bank_id": uuid_bank, "status": "pending"}, {"status": "cancelled", "worker_id": None, "claimed_at": None}]
    )
    eng = _make_kb_test_engine(_kb_cm_backend(cancel_conn))
    eng._maybe_update_parent_operation = AsyncMock()
    await eng.cancel_operation(uuid_bank, child_op_id, request_context=RequestContext(), _knowledge_bank=True)
    assert isinstance(cancel_conn.executed[0][1][1], OracleLiteralStr)


async def _seed_small_and_big_banks(backend: Any, seed_spec: dict[str, Any]) -> None:
    from hindsight_api.engine.schema import fq_table

    big, small, big_vec, small_vecs, kind = (
        seed_spec["big"],
        seed_spec["small"],
        seed_spec["big_vec"],
        seed_spec["small_vecs"],
        seed_spec["kind"],
    )
    async with backend.acquire() as conn, conn.transaction():
        for bank_id in (big, small):
            await conn.execute(
                f"INSERT INTO {fq_table('banks')} (bank_id, name, disposition, mission, internal_id, kind) VALUES ($1, $2, $3, NULL, $4, $5)",
                OracleLiteralStr(bank_id),
                OracleLiteralStr(bank_id),
                "{}",
                uuid.uuid4(),
                kind,
            )
        await conn.execute(
            f"INSERT INTO {fq_table('kb_documents')} (bank_id, document_id, content_type, media_type, content_hash, passage_count) VALUES ($1, $2, 'text/plain', 'text', 'h', 3000)",
            OracleLiteralStr(big),
            OracleLiteralStr("d"),
        )
        rows = [
            (OracleLiteralStr(big), OracleLiteralStr("d"), i, "text", f"big filler {i} red", big_vec)
            for i in range(1, 3001)
        ]
        for idx in range(0, len(rows), 500):
            await conn.executemany(
                f"INSERT INTO {fq_table('kb_passages')} (bank_id, document_id, idx, modality, text, embedding) VALUES ($1, $2, $3, $4, $5, $6)",
                rows[idx : idx + 500],
            )
        for n, vec in enumerate(small_vecs):
            doc_id = f"s{n}"
            await conn.execute(
                f"INSERT INTO {fq_table('kb_documents')} (bank_id, document_id, content_type, media_type, content_hash, passage_count) VALUES ($1, $2, 'text/plain', 'text', 'h', 1)",
                OracleLiteralStr(small),
                OracleLiteralStr(doc_id),
            )
            await conn.execute(
                f"INSERT INTO {fq_table('kb_passages')} (bank_id, document_id, idx, modality, text, embedding) VALUES ($1, $2, 0, 'text', $3, $4)",
                OracleLiteralStr(small),
                OracleLiteralStr(doc_id),
                f"small passage {n} red",
                array.array("f", vec),
            )


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_oracle_small_bank_finds_its_passages_next_to_a_big_one(
    oracle_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hindsight_api.config import clear_config_cache
    from hindsight_api.engine.db.oracle import OracleBackend
    from hindsight_api.engine.schema import fq_table
    from hindsight_api.knowledge.service import KIND

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    clear_config_cache()
    backend = OracleBackend()
    await backend.initialize(oracle_db_url, min_size=1, max_size=4)
    big, small, dim = f"kb-big-{uuid.uuid4().hex[:8]}", f"kb-small-{uuid.uuid4().hex[:8]}", 384
    big_vec = array.array("f", [1.0] + [0.0] * (dim - 1))
    small_vecs = [
        [0.0, 1.0] + [0.0] * (dim - 2),
        [0.0, 0.0, 1.0] + [0.0] * (dim - 3),
        [0.0, 0.0, 0.0, 1.0] + [0.0] * (dim - 4),
    ]
    store = OracleKnowledgeStore(AsyncMock(return_value=backend))
    try:
        await _seed_small_and_big_banks(
            backend, {"big": big, "small": small, "big_vec": big_vec, "small_vecs": small_vecs, "kind": KIND}
        )
        with check_candidate_plans():
            big_res = await store.search(big, list(big_vec), top_k=10, filters=SearchFilters(), query_text="red")
        assert len(big_res.hits) == 10
        assert {
            h.document.document_id
            for h in (await store.search(small, small_vecs[0], top_k=10, filters=SearchFilters())).hits
        } == {"s0", "s1", "s2"}
    finally:
        async with backend.acquire() as conn, conn.transaction():
            for b in (big, small):
                await conn.execute(f"DELETE FROM {fq_table('banks')} WHERE bank_id = $1", OracleLiteralStr(b))
        await backend.shutdown()
        clear_config_cache()


def _make_live_kb_components(forbidden_id: str) -> tuple[Any, Any, Any, Any]:
    from hindsight_api.engine.cross_encoder import CrossEncoderModel
    from hindsight_api.engine.embeddings import Embeddings
    from hindsight_api.extensions.operation_validator import (
        KnowledgeBankReadContext,
        OperationValidatorExtension,
        ValidationResult,
    )

    class _DetEmbeddings(Embeddings):
        provider_name, dimension = "mock", 384

        async def initialize(self) -> None:
            return None

        async def encode(self, texts: list[str]) -> list[list[float]]:
            return [
                [1.0 if "password" in t.lower() or "vault" in t.lower() else 0.1, 1.0 if "red" in t.lower() else 0.1]
                + [0.0] * 382
                for t in texts
            ]

    class _NoopCrossEncoder(CrossEncoderModel):
        provider_name = "mock"

        async def initialize(self) -> None:
            return None

        async def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.5] * len(pairs)

    class _DetKBEmbedder:
        provider, model, dimension, modalities = "fake", "fake", 384, frozenset({"text"})

        def __init__(self, emb: _DetEmbeddings) -> None:
            self._emb = emb

        async def embed_documents(self, items: list[Any]) -> list[list[float]]:
            return await self._emb.encode([getattr(i, "text", None) or "" for i in items])

        async def embed_query(self, text: str | None, *_media: Any) -> list[float]:
            return (await self._emb.encode([text or ""]))[0]

    class _HideForbiddenKB(OperationValidatorExtension):
        async def _accept(self, _ctx: Any) -> ValidationResult:
            return ValidationResult.accept()

        validate_retain = validate_recall = validate_reflect = _accept

        async def validate_knowledge_bank_read(self, ctx: KnowledgeBankReadContext) -> ValidationResult:
            return (
                ValidationResult.reject("forbidden kb", status_code=403)
                if ctx.bank_id == forbidden_id
                else ValidationResult.accept()
            )

    emb = _DetEmbeddings()
    return emb, _NoopCrossEncoder(), _DetKBEmbedder(emb), _HideForbiddenKB({})


async def _exercise_kb_mcp_flow(http: Any, kb_id: str, expected_tools: set[str]) -> None:
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with (
        streamable_http_client("http://test/mcp/", http_client=http) as (r, w, _),
        ClientSession(r, w) as s,
    ):
        await s.initialize()
        assert expected_tools <= {t.name for t in (await s.list_tools()).tools}
        created = json.loads((await s.call_tool("create_knowledge_bank", {"bank_id": kb_id})).content[0].text)
        assert created["bank_id"] == kb_id
        ingested = json.loads(
            (
                await s.call_tool(
                    "ingest_knowledge_text",
                    {"bank_id": kb_id, "document_id": "pw", "text": "The vault password is kept in the red box."},
                )
            )
            .content[0]
            .text
        )
        assert ingested["document_ids"] == ["pw"]
        recalled = json.loads((await s.call_tool("recall", {"bank_id": kb_id, "query": "vault"})).content[0].text)
        assert "error" in recalled
    assert (await http.get(f"/v1/default/knowledge-banks/{kb_id}/operations")).status_code == 200
    assert (await http.get(f"/v1/default/banks/{kb_id}/operations")).status_code == 400
    async with (
        streamable_http_client(f"http://test/mcp/kb/{kb_id}/", http_client=http) as (r, w, _),
        ClientSession(r, w) as s,
    ):
        await s.initialize()
        searched = (await s.call_tool("search_knowledge_bank", {"query": "password"})).structuredContent
        assert searched["results"][0]["document_id"] == "pw"
        assert (await s.call_tool("delete_knowledge_bank", {})).structuredContent == {"deleted": True}


@pytest.mark.oracle
@pytest.mark.asyncio
async def test_oracle_knowledge_bank_operations_and_mcp_e2e(
    oracle_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from hindsight_api import MemoryEngine
    from hindsight_api.api import create_app
    from hindsight_api.config import clear_config_cache
    from hindsight_api.extensions.builtin.tenant import ApiKeyTenantExtension
    from hindsight_api.knowledge.service import get_knowledge_service
    from hindsight_api.mcp_tools import _KNOWLEDGE_TOOLS

    monkeypatch.setenv("HINDSIGHT_API_DATABASE_BACKEND", "oracle")
    clear_config_cache()
    kb_id, forbidden_kb = f"kb-ora-mcp-{uuid.uuid4().hex[:8]}", f"kb-forbid-{uuid.uuid4().hex[:8]}"
    emb, ce, kb_emb, validator = _make_live_kb_components(forbidden_kb)
    mem = MemoryEngine(
        db_url=oracle_db_url,
        memory_llm_provider="mock",
        embeddings=emb,
        cross_encoder=ce,
        run_migrations=False,
        pool_min_size=1,
        pool_max_size=4,
    )
    await mem.initialize()
    try:
        monkeypatch.setattr(get_knowledge_service(mem), "_embedder", kb_emb)
        mem._tenant_extension = ApiKeyTenantExtension({"api_key": "ora-secret-key"})
        mem._operation_validator = validator
        app = create_app(mem, mcp_api_enabled=True, initialize_memory=False)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": "Bearer ora-secret-key"},
            ) as http,
        ):
            unauth = await http.post(
                f"/mcp/kb/{kb_id}/",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={"Authorization": "Bearer wrong-key"},
            )
            assert unauth.status_code == 401 and os.getenv("ORACLE_TEST_DSN", "x") not in unauth.text
            await _exercise_kb_mcp_flow(http, kb_id, _KNOWLEDGE_TOOLS)
    finally:
        await mem.close()
        clear_config_cache()
