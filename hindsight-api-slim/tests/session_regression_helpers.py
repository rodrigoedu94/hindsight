"""Shared non-fixture helpers for session regression tests (LIN-665)."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import pytest

from hindsight_api import config as config_module
from hindsight_api.engine.response_models import Budget
from hindsight_api.engine.sessions.models import SessionAppendRequest, SessionMessage, SessionOptions
from hindsight_api.engine.sessions.saving import BATCH_DOCUMENT_ID_PREFIX


def set_env(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    config_module.clear_config_cache()


def unit_ids(units: list[dict[str, Any]]) -> list[str]:
    return sorted(str(u["id"]) for u in units)


def other_doc_id(docs: list[dict[str, Any]], excluded: set[str]) -> str:
    return next(d["id"] for d in docs if d["id"] not in excluded)


def assert_has_text(units: list[dict[str, Any]], needle: str) -> None:
    assert any(needle in u["text"] for u in units)


def assert_batch_meta(metadata: dict[str, Any], session_id: str, doc_id: str) -> None:
    assert metadata["session_id"] == session_id
    assert metadata["session_document_id"] == f"session:{session_id}"
    assert metadata["session_batch_operation_id"] == doc_id.removeprefix(BATCH_DOCUMENT_ID_PREFIX)


def assert_batch_docs_provenance(docs: list[dict[str, Any]], session_id: str) -> None:
    for doc in docs:
        assert doc["id"].startswith(BATCH_DOCUMENT_ID_PREFIX)
        assert doc["original_text"] is None
        assert_batch_meta(doc.get("document_metadata") or {}, session_id, doc["id"])


@dataclass(frozen=True)
class TurnSpec:
    session_id: str
    msg_id: str
    text: str
    doc_id: str | None = None


@dataclass(frozen=True)
class BankSessions:
    memory: Any
    bank_id: str
    request_context: Any

    async def set_document_text(self, enabled: bool) -> None:
        await self.memory.ensure_bank_profile(bank_id=self.bank_id, request_context=self.request_context)
        await self.memory._config_resolver.update_bank_config(self.bank_id, {"store_document_text": enabled})

    async def append_turn(
        self,
        session_id: str,
        messages: list[SessionMessage],
        options: SessionOptions | None = None,
    ) -> None:
        req = SessionAppendRequest(messages=messages, turn_end=True, session=options)
        await self.memory.sessions.append(self.bank_id, session_id, req, request_context=self.request_context)

    async def save_turn(self, spec: TurnSpec) -> None:
        options = SessionOptions(document=True, document_id=spec.doc_id, thoughts=False)
        await self.append_turn(
            spec.session_id, [SessionMessage(id=spec.msg_id, role="user", content=spec.text)], options
        )

    async def save_plan(self, session_id: str) -> Any:
        # Direct SQL is required because `save_plan` is internal queue state not exposed by sessions.get.
        backend = await self.memory._get_backend()
        async with backend.acquire() as conn:
            raw = await conn.fetchval(
                "SELECT save_plan FROM sessions WHERE bank_id = $1 AND session_id = $2",
                self.bank_id,
                session_id,
            )
            return conn.parse_json(raw)

    async def documents(self) -> list[dict[str, Any]]:
        page = await self.memory.list_documents(self.bank_id, limit=100, request_context=self.request_context)
        docs: list[dict[str, Any]] = []
        for item in page["items"]:
            detail = await self.memory.get_document(item["id"], self.bank_id, request_context=self.request_context)
            assert detail is not None
            docs.append(detail)
        return docs

    async def units(self, document_id: str | None = None) -> list[dict[str, Any]]:
        page = await self.memory.list_memory_units(
            self.bank_id, document_id=document_id, limit=200, request_context=self.request_context
        )
        return list(page["items"])

    async def assert_no_raw_text(self, document_id: str) -> None:
        doc = await self.memory.get_document(document_id, self.bank_id, request_context=self.request_context)
        assert doc is not None
        assert doc["original_text"] is None
        assert doc["memory_unit_count"] > 0
        chunks = await self.memory.list_document_chunks(
            bank_id=self.bank_id, document_id=document_id, request_context=self.request_context
        )
        assert chunks["total"] > 0
        assert all(chunk["chunk_text"] == "" for chunk in chunks["items"])

    async def assert_units_preserved(self, expected_by_doc: dict[str, list[str]]) -> None:
        for doc_id, expected_ids in expected_by_doc.items():
            assert unit_ids(await self.units(doc_id)) == expected_ids

    async def recall(self, query: str) -> Any:
        return await self.memory.recall_async(
            bank_id=self.bank_id,
            query=query,
            budget=Budget.LOW,
            max_tokens=500,
            request_context=self.request_context,
        )

    async def from_this_session(self, session_id: str, memory_ids: list[str]) -> bool:
        return await self.memory.sessions._from_this_session(self.bank_id, session_id, memory_ids, self.request_context)


@asynccontextmanager
async def temp_bank(memory: Any, request_context: Any, prefix: str = "sess-reg") -> AsyncIterator[BankSessions]:
    bank_id = f"{prefix}-{uuid.uuid4().hex[:10]}"
    env = BankSessions(memory, bank_id, request_context)
    try:
        yield env
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


async def complete_stub_retain(
    memory: Any, bank_id: str, contents: list[dict[str, Any]], operation_id: str
) -> dict[str, Any]:
    """Record a successful retain receipt without running extraction in session tests."""
    async with (await memory._get_backend()).acquire() as conn:
        await conn.execute(
            """
            INSERT INTO async_operations (operation_id, bank_id, operation_type, status, result_metadata)
            VALUES ($1, $2, 'batch_retain', 'completed', $3::jsonb)
            ON CONFLICT (operation_id) DO NOTHING
            """,
            uuid.UUID(operation_id),
            bank_id,
            json.dumps({"document_id": contents[0]["document_id"]}),
        )
    return {"operation_id": operation_id, "items_count": len(contents)}


def install_crash_once_retain(memory: Any, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    real_submit = memory.submit_async_retain
    calls: list[dict[str, Any]] = []
    crash_after_first = [True]

    async def submit_with_crash(bank_id: str, contents: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        calls.append(
            {
                "document_id": contents[0]["document_id"],
                "update_mode": contents[0]["update_mode"],
                "operation_id": kwargs.get("operation_id"),
            }
        )
        result = await real_submit(bank_id, contents, **kwargs)
        if crash_after_first:
            crash_after_first.pop()
            raise RuntimeError("simulated worker crash after retain submission")
        return result

    monkeypatch.setattr(memory, "submit_async_retain", submit_with_crash)
    return calls


def install_retain_batch_spy(memory: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    real_retain_batch = memory.retain_batch_async
    executions: list[str] = []

    async def spy_retain_batch(bank_id: str, contents: list[dict[str, Any]], **kwargs: Any) -> Any:
        executions.extend(str(item.get("document_id") or "") for item in contents)
        return await real_retain_batch(bank_id, contents, **kwargs)

    monkeypatch.setattr(memory, "retain_batch_async", spy_retain_batch)
    return executions


def use_queue(memory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a worker pass per enqueue. The inline backend alone cannot park an idle save."""
    from hindsight_api.engine.sessions.service import SYNC_TASK
    from hindsight_api.worker.exceptions import DeferOperation

    async def enqueue(task, key, session, request_context):
        assert task == SYNC_TASK
        try:
            await memory.sessions.run_sync({"bank_id": session.bank_id, "session_id": session.session_id})
        except DeferOperation:
            pass  # The next enqueue or an explicit worker pass wakes the parked job.

    monkeypatch.setattr(memory._task_backend, "can_defer", True)
    monkeypatch.setattr(memory.sessions, "_queue", enqueue)
