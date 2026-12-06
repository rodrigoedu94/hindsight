"""Regression tests for LIN-353 skip-retry reconciliation counts and unsupported lookup handling."""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hindsight_api.engine.memories.base import MemoriesExtension
from hindsight_api.engine.transfer import importer


def _build_archive(doc_id: str, *, facts: list[dict], observations: list[dict]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": 1,
                    "source_bank_id": "src-bank",
                    "archive_type": "documents",
                    "document_count": 1,
                    "fact_count": len(facts),
                    "observation_count": len(observations),
                }
            ),
        )
        zf.writestr("mental_models.json", "[]")
        zf.writestr("knowledge_pages.json", "[]")
        zf.writestr(
            "documents/0000.json",
            json.dumps(
                {
                    "id": doc_id,
                    "original_text": f"Text for {doc_id}",
                    "tags": [],
                    "chunks": [{"chunk_index": 0, "chunk_text": f"Text for {doc_id}"}] if facts else [],
                    "facts": facts,
                }
            ),
        )
        if observations:
            zf.writestr("observations.json", json.dumps(observations))
    return buf.getvalue()


async def _run_replay(
    archive: bytes,
    *,
    store: SimpleNamespace,
    checkpoint: importer.ImportCheckpoint,
    saved: list[dict],
    written_obs: list[str],
    keep_unit_ids: set[str] | None = None,
) -> importer.ImportResult:
    async def save(progress: importer.ImportCheckpoint) -> None:
        saved.append(progress.model_dump(mode="json"))

    async def fake_obs_import(**kwargs):
        for obs, _source_ids in kwargs["resolved"]:
            written_obs.append(obs.text)
        return importer._ObservationOutcome(imported=len(kwargs["resolved"]))

    store.import_transfer_observations = AsyncMock(side_effect=fake_obs_import)
    with ExitStack() as stack:
        stack.enter_context(patch("hindsight_api.engine.memories.get_memories", return_value=store))
        stack.enter_context(
            patch.object(importer, "_embed_in_batches", AsyncMock(side_effect=lambda _m, texts: [[0.1]] * len(texts)))
        )
        stack.enter_context(patch.object(importer, "assert_job_bank_alive_on_pool", AsyncMock()))
        zf = stack.enter_context(zipfile.ZipFile(io.BytesIO(archive)))
        return await importer._replay_documents(
            zf,
            backend=SimpleNamespace(),
            embeddings_model=MagicMock(),
            entity_resolver=MagicMock(),
            config=SimpleNamespace(),
            format_date_fn=lambda _d: "",
            bank_id="b-retry",
            on_conflict="skip",
            ops=SimpleNamespace(),
            outbox_callback_factory=None,
            keep_unit_ids=keep_unit_ids or set(),
            check_alive=AsyncMock(return_value=True),
            checkpoint=checkpoint,
            on_checkpoint=save,
        )


@pytest.mark.asyncio
async def test_import_retry_skip_reconcile_and_checkpoint_restore_have_parity(monkeypatch) -> None:
    """Reconciling a pending document matches _restore_checkpointed_document counts on a later retry."""
    monkeypatch.setattr(importer, "_DOCUMENT_BATCH_SIZE", 1)
    u1 = str(uuid.uuid4())
    archive = _build_archive(
        "doc-1",
        facts=[{"source_id": "src-0", "text": "Kept fact", "fact_type": "world", "chunk_index": 0}],
        observations=[{"text": "Obs 1", "sources": [{"document_id": "doc-1", "fact_index": 0}], "tags": []}],
    )
    persisted = [importer.TransferFact(source_id=u1, text="Kept fact", fact_type="world")]
    store = SimpleNamespace(
        transfer_document_exists=AsyncMock(return_value=True),
        transfer_document_fact_units=AsyncMock(return_value=persisted),
    )
    saved: list[dict] = []
    written_obs: list[str] = []

    reconciled = await _run_replay(
        archive,
        store=store,
        checkpoint=importer.ImportCheckpoint(pending_document_ids={"doc-1"}),
        saved=saved,
        written_obs=written_obs,
        keep_unit_ids={"src-0"},
    )
    restored = await _run_replay(
        archive,
        store=store,
        checkpoint=importer.ImportCheckpoint.model_validate(saved[-1]),
        saved=saved,
        written_obs=written_obs,
        keep_unit_ids={"src-0"},
    )

    assert reconciled.documents_imported == restored.documents_imported == 1
    assert reconciled.documents_skipped == restored.documents_skipped == 0
    assert reconciled.skipped_document_ids == restored.skipped_document_ids == []
    assert reconciled.facts_imported == restored.facts_imported == 1
    assert reconciled.remapped_unit_ids == restored.remapped_unit_ids == {"src-0": u1}
    assert reconciled.observations_imported == restored.observations_imported == 1
    assert written_obs == ["Obs 1"]


@pytest.mark.asyncio
async def test_import_retry_skip_with_unsupported_fact_lookup_keeps_pending_recoverable(monkeypatch) -> None:
    """When transfer_document_fact_units returns None, pending_document_ids stays recoverable."""
    monkeypatch.setattr(importer, "_DOCUMENT_BATCH_SIZE", 1)
    u1 = str(uuid.uuid4())
    archive = _build_archive(
        "doc-1",
        facts=[{"source_id": "src-0", "text": "Fact for doc-1", "fact_type": "world", "chunk_index": 0}],
        observations=[{"text": "Obs 1", "sources": [{"document_id": "doc-1", "fact_index": 0}], "tags": []}],
    )
    checkpoint = importer.ImportCheckpoint(pending_document_ids={"doc-1"})
    saved: list[dict] = []
    written_obs: list[str] = []

    unsupported_store = SimpleNamespace(transfer_document_exists=AsyncMock(return_value=True))

    async def default_fact_units(**kw):
        return await MemoriesExtension.transfer_document_fact_units(unsupported_store, **kw)

    unsupported_store.transfer_document_fact_units = AsyncMock(side_effect=default_fact_units)
    first = await _run_replay(
        archive, store=unsupported_store, checkpoint=checkpoint, saved=saved, written_obs=written_obs
    )

    assert first.documents_skipped == 1
    assert first.skipped_document_ids == ["doc-1"]
    assert first.documents_imported == 0
    assert first.facts_imported == 0
    assert first.observations_skipped == 1
    assert checkpoint.document_targets == {}
    assert checkpoint.fact_unit_ids == {}
    assert checkpoint.pending_document_ids == {"doc-1"}
    assert saved == []
    assert written_obs == []

    supported_store = SimpleNamespace(
        transfer_document_exists=AsyncMock(return_value=True),
        transfer_document_fact_units=AsyncMock(
            return_value=[importer.TransferFact(source_id=u1, text="Fact for doc-1", fact_type="world")]
        ),
    )
    second = await _run_replay(
        archive, store=supported_store, checkpoint=checkpoint, saved=saved, written_obs=written_obs
    )

    assert second.documents_imported == 1
    assert second.documents_skipped == 0
    assert second.facts_imported == 1
    assert second.fact_unit_ids["doc-1"] == [u1]
    assert second.observations_imported == 1
    assert written_obs == ["Obs 1"]
    assert saved[-1]["pending_document_ids"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("persisted_return", [[], None])
async def test_import_retry_skip_zero_fact_pending_document_reconciles_cleanly(
    monkeypatch, persisted_return: list[importer.TransferFact] | None
) -> None:
    """A zero-fact pending document reconciles cleanly whether the store returns [] or None."""
    monkeypatch.setattr(importer, "_DOCUMENT_BATCH_SIZE", 1)
    archive = _build_archive("doc-empty", facts=[], observations=[])
    saved: list[dict] = []
    written_obs: list[str] = []
    store = SimpleNamespace(
        transfer_document_exists=AsyncMock(return_value=True),
        transfer_document_fact_units=AsyncMock(return_value=persisted_return),
    )

    result = await _run_replay(
        archive,
        store=store,
        checkpoint=importer.ImportCheckpoint(pending_document_ids={"doc-empty"}),
        saved=saved,
        written_obs=written_obs,
    )

    assert result.documents_imported == 1
    assert result.documents_skipped == 0
    assert result.skipped_document_ids == []
    assert result.facts_imported == 0
    assert result.fact_unit_ids == {"doc-empty": []}
    assert saved[-1]["document_targets"] == {"doc-empty": "doc-empty"}
    assert saved[-1]["pending_document_ids"] == []
