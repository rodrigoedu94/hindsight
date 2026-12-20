"""Behavioral edge-case tests for merge-mode knowledge deduplication (LIN-525).

Covers the adversarial failure modes from cross-bank merges:
1. Transitive parent folder remapping (``B -> A -> uuid5(dst, A)``) even when a child
   appears before its folder in the archive, plus destination-bank ownership validation.
2. Deterministic ``uuid5`` page ID remapping on cross-bank collisions and 3-run idempotency.
3. Bank-row lock serialization (``FOR NO KEY UPDATE``), exact ``rowcount`` accounting on
   ``ON CONFLICT DO NOTHING``, and skipping search indexing for non-inserted pages.
4. Standalone mental-model ID collision remapping (and rejection when backing row is absent).
5. Stripping cloned ``refresh_cron`` / ``full_refresh_cron`` by default on ``mode=merge``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from hindsight_api.engine.transfer import importer
from hindsight_api.engine.transfer._merge_knowledge import (
    RestorePagesOptions,
    deterministic_remapped_mm_id,
    deterministic_remapped_page_id,
)
from hindsight_api.engine.transfer.schema import TransferPage
from tests.test_transfer_merge_knowledge_dedup import (
    _build_merge_archive,
    _FakeBackend,
    _InMemoryKnowledgeDB,
    _MergeRunSpec,
    _PageSeed,
    _run_merge,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("oracle", [True, False], ids=["oracle", "postgres"])
async def test_merge_resolves_chained_folder_remap_transitively_and_validates_ownership(oracle: bool) -> None:
    """Duplicate archive folders ``B -> A -> uuid5(dst, A)`` attach children to dst, never another bank."""
    db = _InMemoryKnowledgeDB()
    # Another bank already owns folder ID "kp-folder-a" in the same schema.
    db.seed_page(_PageSeed(bank_id="other-bank", name="Ops", kind="folder", page_id="kp-folder-a"))

    archive = _build_merge_archive(
        "src-bank",
        [
            {
                "id": "mm-child-1",
                "bank_id": "src-bank",
                "name": "Pager",
                "content": "Escalation tree.",
                "trigger": json.dumps({"refresh_after_consolidation": True}),
            }
        ],
        [
            # Deliberately place child BEFORE folders A and B to test remapped topological ordering.
            {
                "id": "kp-child-1",
                "parent_id": "kp-folder-b",
                "kind": "page",
                "name": "Pager",
                "mental_model_id": "mm-child-1",
                "sort_order": 0,
                "managed": False,
            },
            {
                "id": "kp-folder-a",
                "parent_id": None,
                "kind": "folder",
                "name": "Ops",
                "mental_model_id": None,
                "sort_order": 0,
                "managed": False,
            },
            {
                "id": "kp-folder-b",
                "parent_id": None,
                "kind": "folder",
                "name": "  ops ",
                "mental_model_id": None,
                "sort_order": 1,
                "managed": False,
            },
        ],
    )
    embed_mock = AsyncMock(side_effect=lambda _m, texts: [[0.2]] * len(texts))

    first = await _run_merge(
        db, _MergeRunSpec(bank_id="dst-bank", archive=archive, oracle=oracle, embed_mock=embed_mock)
    )
    expected_folder_id = deterministic_remapped_page_id("dst-bank", "kp-folder-a")
    dst_pages = db.pages_for("dst-bank")
    folder_row = next(p for p in dst_pages if p["kind"] == "folder")
    child_row = next(p for p in dst_pages if p["kind"] == "page")

    assert first.knowledge_pages_imported == 2
    assert folder_row["id"] == expected_folder_id
    assert child_row["parent_id"] == expected_folder_id
    assert db.locked_banks == ["dst-bank"]

    # Repeated merges stay 100% idempotent even with cross-bank page ID collision.
    for _ in range(2):
        embed_mock.reset_mock()
        repeat = await _run_merge(
            db, _MergeRunSpec(bank_id="dst-bank", archive=archive, oracle=oracle, embed_mock=embed_mock)
        )
        assert (repeat.knowledge_pages_imported, repeat.page_mental_models_imported, repeat.mental_models_imported) == (
            0,
            0,
            0,
        )
        assert len(db.pages_for("dst-bank")) == 2
        embed_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_restore_pages_rejects_parent_outside_destination_bank() -> None:
    """Whole-bank _restore_pages and merge restore both reject unresolved / foreign-bank parents."""
    db = _InMemoryKnowledgeDB()
    db.seed_page(_PageSeed(bank_id="foreign-bank", name="Foreign", kind="folder", page_id="kp-foreign"))
    backend = _FakeBackend(db, oracle=True)
    child = TransferPage(id="kp-child", parent_id="kp-foreign", kind="page", name="Orphan", mental_model_id="mm-1")

    with pytest.raises(ValueError, match="does not belong to bank"):
        await importer._restore_pages(backend, "dst-bank", [child])

    with pytest.raises(ValueError, match="does not belong to bank"):
        await importer._restore_pages_with_tracking(
            backend,
            "dst-bank",
            [child],
            RestorePagesOptions(owned_parent_ids=frozenset()),
        )


@pytest.mark.asyncio
async def test_merge_tracks_exact_rowcount_and_skips_indexing_on_conflict_noop() -> None:
    """When page ON CONFLICT DO NOTHING inserts 0 rows, counts are 0, orphan model is removed, and index is skipped."""
    db = _InMemoryKnowledgeDB()
    archive = _build_merge_archive(
        "src",
        [
            {
                "id": "mm-raced",
                "bank_id": "src",
                "name": "Raced page",
                "content": "Body",
                "trigger": json.dumps({}),
            }
        ],
        [
            {
                "id": "kp-raced",
                "parent_id": None,
                "kind": "page",
                "name": "Raced page",
                "mental_model_id": "mm-raced",
                "sort_order": 0,
                "managed": False,
            }
        ],
    )
    backend = _FakeBackend(db, oracle=True)
    orig_execute = backend._conn.execute

    async def raced_execute(sql: str, *args):
        if "insert into" in sql.lower() and "knowledge_pages" in sql.lower():
            return "INSERT 0 0"
        return await orig_execute(sql, *args)

    backend._conn.execute = raced_execute  # type: ignore[method-assign]
    index_mock = AsyncMock()
    store = SimpleNamespace(store_owned_for=lambda _b: True, index_pages=index_mock)

    res = await _run_merge_with_custom_backend(backend, archive, store=store)

    assert (res.knowledge_pages_imported, res.page_mental_models_imported, res.mental_models_imported) == (0, 0, 0)
    assert res.knowledge_pages_indexed == 0
    assert db.models_for("dst") == []
    assert db.updated_embeddings == []
    index_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_merge_remaps_page_backing_model_colliding_with_existing_standalone_model() -> None:
    """An incoming page whose backing model ID matches an existing standalone model gets a fresh deterministic ID."""
    db = _InMemoryKnowledgeDB()
    db.mental_models.append(
        {
            "id": "mm-shared",
            "bank_id": "dst",
            "name": "Existing standalone",
            "content": "Unrelated standalone body.",
            "trigger": json.dumps({}),
        }
    )
    archive = _build_merge_archive(
        "src",
        [
            {
                "id": "mm-shared",
                "bank_id": "src",
                "name": "Imported guide",
                "content": "Guide body.",
                "trigger": json.dumps({"refresh_cron": "5 * * * *", "refresh_after_consolidation": True}),
            }
        ],
        [
            {
                "id": "kp-guide",
                "parent_id": None,
                "kind": "page",
                "name": "Imported guide",
                "mental_model_id": "mm-shared",
                "sort_order": 0,
                "managed": False,
            }
        ],
    )
    embed_mock = AsyncMock(side_effect=lambda _m, texts: [[0.4]] * len(texts))

    result = await _run_merge(db, _MergeRunSpec(bank_id="dst", archive=archive, oracle=True, embed_mock=embed_mock))
    expected_mm_id = deterministic_remapped_mm_id("dst", "mm-shared")

    assert (result.knowledge_pages_imported, result.page_mental_models_imported, result.mental_models_imported) == (
        1,
        1,
        0,
    )
    dst_pages = db.pages_for("dst")
    assert len(dst_pages) == 1
    assert dst_pages[0]["mental_model_id"] == expected_mm_id
    assert {m["id"] for m in db.models_for("dst")} == {"mm-shared", expected_mm_id}
    assert db.updated_embeddings == [("dst", expected_mm_id)]
    # Existing standalone content is untouched and cloned refresh_cron is stripped on the new backing model.
    standalone = next(m for m in db.models_for("dst") if m["id"] == "mm-shared")
    assert standalone["content"] == "Unrelated standalone body."
    backing = next(m for m in db.models_for("dst") if m["id"] == expected_mm_id)
    assert json.loads(backing["trigger"]) == {"refresh_after_consolidation": True}


@pytest.mark.asyncio
async def test_merge_strips_cloned_crons_by_default_and_honors_opt_in() -> None:
    """Cloned refresh_cron/full_refresh_cron are stripped on mode=merge unless preserve_refresh_cron=True."""
    archive = _build_merge_archive(
        "src",
        [
            {
                "id": "mm-scheduled",
                "bank_id": "src",
                "name": "Scheduled notes",
                "content": "Body",
                "trigger": json.dumps(
                    {
                        "refresh_cron": "15 * * * *",
                        "full_refresh_cron": "0 3 * * 0",
                        "refresh_after_consolidation": True,
                    }
                ),
            }
        ],
        [
            {
                "id": "kp-scheduled",
                "parent_id": None,
                "kind": "page",
                "name": "Scheduled notes",
                "mental_model_id": "mm-scheduled",
                "sort_order": 0,
                "managed": False,
            }
        ],
    )
    embed_mock = AsyncMock(side_effect=lambda _m, texts: [[0.5]] * len(texts))

    db_default = _InMemoryKnowledgeDB()
    await _run_merge(db_default, _MergeRunSpec(bank_id="dst", archive=archive, oracle=True, embed_mock=embed_mock))
    trigger_default = json.loads(db_default.models_for("dst")[0]["trigger"])
    assert trigger_default == {"refresh_after_consolidation": True}

    db_opt_in = _InMemoryKnowledgeDB()
    await _run_merge(
        db_opt_in,
        _MergeRunSpec(bank_id="dst", archive=archive, oracle=True, embed_mock=embed_mock, preserve_refresh_cron=True),
    )
    trigger_opt_in = json.loads(db_opt_in.models_for("dst")[0]["trigger"])
    assert trigger_opt_in["refresh_cron"] == "15 * * * *"
    assert trigger_opt_in["full_refresh_cron"] == "0 3 * * 0"


async def _run_merge_with_custom_backend(
    backend: _FakeBackend,
    archive: bytes,
    *,
    store: Any,
) -> importer.ImportResult:
    embed_mock = AsyncMock(side_effect=lambda _m, texts: [[0.6]] * len(texts))
    with (
        patch("hindsight_api.engine.transfer.importer.schema._is_oracle", return_value=True),
        patch("hindsight_api.engine.transfer.importer.assert_job_bank_alive_on_pool", AsyncMock()),
        patch("hindsight_api.engine.transfer.importer._ensure_restore_active", AsyncMock()),
        patch(
            "hindsight_api.engine.transfer.importer._replay_documents", AsyncMock(return_value=importer.ImportResult())
        ),
        patch("hindsight_api.engine.transfer.importer._embed_in_batches", embed_mock),
        patch("hindsight_api.engine.memories.get_memories", return_value=store),
    ):
        return await importer.import_documents(
            backend=backend,
            embeddings_model=object(),
            entity_resolver=object(),
            config=SimpleNamespace(text_search_extension="native"),
            format_date_fn=lambda _d: "",
            bank_id="dst",
            archive=archive,
        )


def _matches_insert_target(sql: str, table: str, args: tuple, target_id: str) -> bool:
    low = sql.lower()
    if "insert into" not in low or table not in low:
        return False
    return bool(args) and str(args[0]) == target_id


@pytest.mark.asyncio
async def test_merge_mixed_model_conflict_filters_embeddings_and_rejects_conflicting_backing_model() -> None:
    """Conflicting standalone models keep their existing embeddings; conflicting backing models abort the merge."""
    db = _InMemoryKnowledgeDB()
    archive_standalone = _build_merge_archive(
        "src",
        [
            {"id": "mm-ok", "bank_id": "src", "name": "OK", "content": "A", "trigger": json.dumps({})},
            {"id": "mm-raced", "bank_id": "src", "name": "Raced", "content": "B", "trigger": json.dumps({})},
        ],
        [],
    )
    backend = _FakeBackend(db, oracle=True)
    orig_execute = backend._conn.execute

    async def mixed_standalone_execute(sql: str, *args):
        if _matches_insert_target(sql, "mental_models", args, "mm-raced"):
            return "INSERT 0 0"
        return await orig_execute(sql, *args)

    backend._conn.execute = mixed_standalone_execute  # type: ignore[method-assign]
    res = await _run_merge_with_custom_backend(
        backend, archive_standalone, store=SimpleNamespace(store_owned_for=lambda _b: False)
    )
    assert res.mental_models_imported == 1
    assert db.updated_embeddings == [("dst", "mm-ok")]

    archive_backing = _build_merge_archive(
        "src",
        [{"id": "mm-backing-raced", "bank_id": "src", "name": "Guide", "content": "G", "trigger": json.dumps({})}],
        [
            {
                "id": "kp-guide",
                "parent_id": None,
                "kind": "page",
                "name": "Guide",
                "mental_model_id": "mm-backing-raced",
                "sort_order": 0,
                "managed": False,
            }
        ],
    )
    backend2 = _FakeBackend(_InMemoryKnowledgeDB(), oracle=True)
    orig_exec2 = backend2._conn.execute

    async def backing_conflict_execute(sql: str, *args):
        if "insert into" in sql.lower() and "mental_models" in sql.lower():
            return "INSERT 0 0"
        return await orig_exec2(sql, *args)

    backend2._conn.execute = backing_conflict_execute  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="conflicted concurrently during merge"):
        await _run_merge_with_custom_backend(
            backend2, archive_backing, store=SimpleNamespace(store_owned_for=lambda _b: False)
        )


@pytest.mark.asyncio
async def test_merge_reconciles_orphan_backing_model_when_page_insert_conflicts() -> None:
    """If a backing model inserts but its page insert returns INSERT 0 0, the orphan model is deleted atomically."""
    db = _InMemoryKnowledgeDB()
    archive = _build_merge_archive(
        "src",
        [
            {"id": "mm-skip", "bank_id": "src", "name": "Skipped", "content": "S", "trigger": json.dumps({})},
            {"id": "mm-keep", "bank_id": "src", "name": "Kept", "content": "K", "trigger": json.dumps({})},
        ],
        [
            {
                "id": "kp-skip",
                "parent_id": None,
                "kind": "page",
                "name": "Skipped",
                "mental_model_id": "mm-skip",
                "sort_order": 0,
                "managed": False,
            },
            {
                "id": "kp-keep",
                "parent_id": None,
                "kind": "page",
                "name": "Kept",
                "mental_model_id": "mm-keep",
                "sort_order": 1,
                "managed": False,
            },
        ],
    )
    backend = _FakeBackend(db, oracle=True)
    orig_execute = backend._conn.execute

    async def skip_one_page_execute(sql: str, *args):
        if _matches_insert_target(sql, "knowledge_pages", args, "kp-skip"):
            return "INSERT 0 0"
        return await orig_execute(sql, *args)

    backend._conn.execute = skip_one_page_execute  # type: ignore[method-assign]
    index_mock = AsyncMock()
    store = SimpleNamespace(store_owned_for=lambda _b: True, index_pages=index_mock)

    res = await _run_merge_with_custom_backend(backend, archive, store=store)

    assert (res.knowledge_pages_imported, res.page_mental_models_imported, res.mental_models_imported) == (1, 1, 0)
    assert [m["id"] for m in db.models_for("dst")] == ["mm-keep"]
    assert [p["id"] for p in db.pages_for("dst")] == ["kp-keep"]
    assert db.updated_embeddings == [("dst", "mm-keep")]
    assert res.knowledge_pages_indexed == 1
    assert [entry.page_id for entry in index_mock.await_args.args[1]] == ["mm-keep"]
