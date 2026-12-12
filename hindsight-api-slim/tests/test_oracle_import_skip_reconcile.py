"""Regression tests for LIN-353 skip-retry reconciliation counts and unsupported lookup handling."""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from contextlib import ExitStack
from dataclasses import dataclass, field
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


@dataclass
class _ReplayEnv:
    store: SimpleNamespace
    keep_unit_ids: set[str] = field(default_factory=set)
    saved: list[dict] = field(default_factory=list)
    written_obs: list[str] = field(default_factory=list)

    async def run(self, archive: bytes, checkpoint: importer.ImportCheckpoint) -> importer.ImportResult:
        async def save(progress: importer.ImportCheckpoint) -> None:
            self.saved.append(progress.model_dump(mode="json"))

        async def fake_obs_import(**kwargs):
            for obs, _source_ids in kwargs["resolved"]:
                self.written_obs.append(obs.text)
            return importer._ObservationOutcome(imported=len(kwargs["resolved"]))

        self.store.import_transfer_observations = AsyncMock(side_effect=fake_obs_import)
        with ExitStack() as stack:
            stack.enter_context(patch("hindsight_api.engine.memories.get_memories", return_value=self.store))
            stack.enter_context(
                patch.object(
                    importer, "_embed_in_batches", AsyncMock(side_effect=lambda _m, texts: [[0.1]] * len(texts))
                )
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
                keep_unit_ids=self.keep_unit_ids,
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
        transfer_documents_existing=AsyncMock(side_effect=lambda **kw: set(kw["document_ids"])),
        transfer_document_fact_units=AsyncMock(return_value=persisted),
    )
    env = _ReplayEnv(store=store, keep_unit_ids={"src-0"})

    reconciled = await env.run(archive, importer.ImportCheckpoint(pending_document_ids={"doc-1"}))
    restored = await env.run(archive, importer.ImportCheckpoint.model_validate(env.saved[-1]))

    assert reconciled.documents_imported == restored.documents_imported == 1
    assert reconciled.documents_skipped == restored.documents_skipped == 0
    assert reconciled.skipped_document_ids == restored.skipped_document_ids == []
    assert reconciled.facts_imported == restored.facts_imported == 1
    assert reconciled.remapped_unit_ids == restored.remapped_unit_ids == {"src-0": u1}
    assert reconciled.observations_imported == restored.observations_imported == 1
    assert env.written_obs == ["Obs 1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_targets", [True, False])
async def test_import_retry_skip_checkpoint_restore_counts_match_legacy_shape(with_targets: bool) -> None:
    """A fact_unit_ids-only checkpoint (pre-document_targets) reports the same counts as the current shape."""
    u1 = str(uuid.uuid4())
    archive = _build_archive(
        "doc-1",
        facts=[{"source_id": "src-0", "text": "Kept fact", "fact_type": "world", "chunk_index": 0}],
        observations=[{"text": "Obs 1", "sources": [{"document_id": "doc-1", "fact_index": 0}], "tags": []}],
    )
    store = SimpleNamespace(
        transfer_document_exists=AsyncMock(return_value=True),
        transfer_documents_existing=AsyncMock(side_effect=lambda **kw: set(kw["document_ids"])),
        # The checkpoint already carries the mappings; the store must not be consulted.
        transfer_document_fact_units=AsyncMock(side_effect=AssertionError("unexpected unit lookup")),
    )
    env = _ReplayEnv(store=store, keep_unit_ids={"src-0"})
    checkpoint = importer.ImportCheckpoint(fact_unit_ids={"doc-1": [u1]})
    if with_targets:
        checkpoint.document_targets["doc-1"] = "doc-1"

    result = await env.run(archive, checkpoint)

    assert result.documents_imported == 1
    assert result.documents_skipped == 0
    assert result.skipped_document_ids == []
    assert result.facts_imported == 1
    assert result.fact_unit_ids["doc-1"] == [u1]
    assert result.remapped_unit_ids == {"src-0": u1}
    assert result.observations_imported == 1
    assert env.written_obs == ["Obs 1"]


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

    unsupported_store = SimpleNamespace(
        transfer_document_exists=AsyncMock(return_value=True),
        transfer_documents_existing=AsyncMock(side_effect=lambda **kw: set(kw["document_ids"])),
    )

    async def default_fact_units(**kw):
        return await MemoriesExtension.transfer_document_fact_units(unsupported_store, **kw)

    unsupported_store.transfer_document_fact_units = AsyncMock(side_effect=default_fact_units)
    first_env = _ReplayEnv(store=unsupported_store)
    first = await first_env.run(archive, checkpoint)

    assert first.documents_skipped == 1
    assert first.skipped_document_ids == ["doc-1"]
    assert first.documents_imported == 0
    assert first.facts_imported == 0
    assert first.observations_skipped == 1
    assert checkpoint.document_targets == {}
    assert checkpoint.fact_unit_ids == {}
    assert checkpoint.pending_document_ids == {"doc-1"}
    assert first_env.saved == []
    assert first_env.written_obs == []

    supported_store = SimpleNamespace(
        transfer_document_exists=AsyncMock(return_value=True),
        transfer_documents_existing=AsyncMock(side_effect=lambda **kw: set(kw["document_ids"])),
        transfer_document_fact_units=AsyncMock(
            return_value=[importer.TransferFact(source_id=u1, text="Fact for doc-1", fact_type="world")]
        ),
    )
    second_env = _ReplayEnv(store=supported_store)
    second = await second_env.run(archive, checkpoint)

    assert second.documents_imported == 1
    assert second.documents_skipped == 0
    assert second.facts_imported == 1
    assert second.fact_unit_ids["doc-1"] == [u1]
    assert second.observations_imported == 1
    assert second_env.written_obs == ["Obs 1"]
    assert second_env.saved[-1]["pending_document_ids"] == []


@pytest.mark.asyncio
async def test_import_retry_skip_zero_fact_pending_document_reconciles_cleanly(monkeypatch) -> None:
    """A zero-fact pending document reconciles cleanly without calling transfer_document_fact_units."""
    monkeypatch.setattr(importer, "_DOCUMENT_BATCH_SIZE", 1)
    archive = _build_archive("doc-empty", facts=[], observations=[])
    store = SimpleNamespace(
        transfer_document_exists=AsyncMock(return_value=True),
        transfer_documents_existing=AsyncMock(side_effect=lambda **kw: set(kw["document_ids"])),
        transfer_document_fact_units=AsyncMock(side_effect=AssertionError("unexpected unit lookup")),
    )
    env = _ReplayEnv(store=store)

    result = await env.run(archive, importer.ImportCheckpoint(pending_document_ids={"doc-empty"}))

    store.transfer_document_fact_units.assert_not_called()
    assert result.documents_imported == 1
    assert result.documents_skipped == 0
    assert result.skipped_document_ids == []
    assert result.facts_imported == 0
    assert result.fact_unit_ids == {"doc-empty": []}
    assert env.saved[-1]["document_targets"] == {"doc-empty": "doc-empty"}
    assert env.saved[-1]["pending_document_ids"] == []


@pytest.mark.asyncio
async def test_import_retry_skip_supported_empty_lookup_on_fact_doc_reconciles(monkeypatch) -> None:
    """A supported store returning [] for a fact-bearing doc (all facts dropped) still checkpoints."""
    monkeypatch.setattr(importer, "_DOCUMENT_BATCH_SIZE", 1)
    archive = _build_archive(
        "doc-dropped",
        facts=[{"source_id": "src-0", "text": "Dropped fact", "fact_type": "world", "chunk_index": 0}],
        observations=[],
    )
    store = SimpleNamespace(
        transfer_document_exists=AsyncMock(return_value=True),
        transfer_documents_existing=AsyncMock(side_effect=lambda **kw: set(kw["document_ids"])),
        transfer_document_fact_units=AsyncMock(return_value=[]),
    )
    env = _ReplayEnv(store=store)

    result = await env.run(archive, importer.ImportCheckpoint(pending_document_ids={"doc-dropped"}))

    store.transfer_document_fact_units.assert_awaited_once()
    assert result.documents_imported == 1
    assert result.documents_skipped == 0
    assert result.facts_imported == 0
    assert result.fact_unit_ids == {"doc-dropped": [None]}
    assert env.saved[-1]["document_targets"] == {"doc-dropped": "doc-dropped"}
    assert env.saved[-1]["pending_document_ids"] == []
