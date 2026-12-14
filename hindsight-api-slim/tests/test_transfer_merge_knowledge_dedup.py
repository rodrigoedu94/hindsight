"""Behavioral tests for merge-mode knowledge-page and mental-model deduplication (LIN-525).

Verifies that ``import_documents`` (``mode=merge``):
1. Does not clone default root ``knowledge_pages`` or their backing ``mental_models``
   (and hourly ``refresh_cron`` schedules) when the target bank already holds them.
2. Preserves genuinely new custom folders, nested pages (re-parenting under existing
   folders), custom root pages, and standalone mental models without loss.
3. Is 100% idempotent on repeated runs (0 new rows, 0 extra crons, 0 embeddings, 0 counts),
   even when the source bank still lives in the same schema (cross-bank page id collision).
"""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from hindsight_api.engine.transfer import importer

_DEFAULT_ROOT_PAGES: tuple[tuple[str, str], ...] = (
    ("Component map", "8 * * * *"),
    ("Core concepts", "41 * * * *"),
    ("Conventions and patterns", "53 * * * *"),
    ("Key decisions and rationale", "36 * * * *"),
    ("Initiatives and enhancements", "22 * * * *"),
)


@dataclass(frozen=True, slots=True)
class _PageSeed:
    bank_id: str
    name: str
    kind: str = "page"
    parent_id: str | None = None
    page_id: str | None = None
    mm_id: str | None = None
    refresh_cron: str | None = None


@dataclass(frozen=True, slots=True)
class _MergeRunSpec:
    bank_id: str
    archive: bytes
    oracle: bool
    embed_mock: AsyncMock
    preserve_refresh_cron: bool = False


@dataclass
class _InMemoryKnowledgeDB:
    """Minimal bank-scoped SQL store simulating ``knowledge_pages`` and ``mental_models``."""

    pages: list[dict[str, Any]] = field(default_factory=list)
    mental_models: list[dict[str, Any]] = field(default_factory=list)
    updated_embeddings: list[tuple[str, str]] = field(default_factory=list)
    locked_banks: list[str] = field(default_factory=list)

    def seed_page(self, spec: _PageSeed) -> dict[str, Any]:
        pid = spec.page_id or f"kp-{uuid.uuid4().hex[:12]}"
        backing_id = self._seed_backing_model(spec) if spec.kind == "page" else None
        row = {
            "id": pid,
            "bank_id": spec.bank_id,
            "parent_id": spec.parent_id,
            "kind": spec.kind,
            "name": spec.name,
            "mental_model_id": backing_id,
            "sort_order": 0,
            "managed": True,
        }
        self.pages.append(row)
        return row

    def _seed_backing_model(self, spec: _PageSeed) -> str:
        backing_id = spec.mm_id or f"mm-{uuid.uuid4().hex[:12]}"
        trigger = {"refresh_cron": spec.refresh_cron} if spec.refresh_cron else {}
        self.mental_models.append(
            {
                "id": backing_id,
                "bank_id": spec.bank_id,
                "name": spec.name,
                "content": f"Content for {spec.name}",
                "trigger": json.dumps(trigger),
            }
        )
        return backing_id

    def pages_for(self, bank_id: str) -> list[dict[str, Any]]:
        return [p for p in self.pages if p["bank_id"] == bank_id]

    def models_for(self, bank_id: str) -> list[dict[str, Any]]:
        return [m for m in self.mental_models if m["bank_id"] == bank_id]

    def crons_for(self, bank_id: str) -> list[str]:
        crons: list[str] = []
        for row in self.models_for(bank_id):
            raw = row.get("trigger")
            parsed = json.loads(raw) if isinstance(raw, str) else (raw or {})
            if parsed.get("refresh_cron"):
                crons.append(str(parsed["refresh_cron"]))
        return crons


class _FakeConn:
    """Connection double executing the exact SQL issued by ``importer`` and ``_merge_knowledge``."""

    _MM_COLS = ("id", "bank_id", "name", "content", "trigger")

    def __init__(self, db: _InMemoryKnowledgeDB, *, oracle: bool) -> None:
        self._db = db
        self._oracle = oracle

    @asynccontextmanager
    async def transaction(self):
        yield self

    def _oracle_columns_meta(self) -> list[dict[str, Any]]:
        return [
            {"column_name": c, "db_column_name": c if c == "trigger" else c.upper(), "data_type": "varchar2"}
            for c in self._MM_COLS
        ]

    def _pg_columns_meta(self) -> list[dict[str, Any]]:
        return [{"column_name": c, "data_type": "jsonb" if c == "trigger" else "text"} for c in self._MM_COLS]

    def _fetch_models(self, low: str, args: tuple[Any, ...]) -> list[dict[str, Any]]:
        models = self._db.models_for(str(args[0]))
        if "any(" not in low:
            return [{"id": m["id"]} for m in models]
        wanted = {str(x) for x in args[1]}
        return [
            {"id": m["id"], "name": m["name"], "content": m["content"], "tags": [], "last_refreshed_at": None}
            for m in models
            if str(m["id"]) in wanted
        ]

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        low = sql.lower()
        if "all_tab_columns" in low:
            return self._oracle_columns_meta()
        if "information_schema.columns" in low:
            return self._pg_columns_meta()
        if "knowledge_pages" in low:
            return [dict(p) for p in self._db.pages_for(str(args[0]))]
        if "mental_models" in low:
            return self._fetch_models(low, args)
        raise AssertionError(f"Unexpected fetch SQL: {sql}")

    async def fetchval(self, sql: str, *args: Any) -> Any:
        low = sql.lower()
        page_id, bank_id = str(args[0]), str(args[1])
        if "bank_id <>" in low:
            return 1 if self._exists_in_other_bank(page_id, bank_id) else None
        if "bank_id =" in low:
            return 1 if any(p["id"] == page_id and p["bank_id"] == bank_id for p in self._db.pages) else None
        raise AssertionError(f"Unexpected fetchval SQL: {sql}")

    def _exists_in_other_bank(self, page_id: str, bank_id: str) -> bool:
        return any(p["id"] == page_id and p["bank_id"] != bank_id for p in self._db.pages)

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        low = sql.lower()
        if "banks" in low and "for no key update" in low:
            self._db.locked_banks.append(str(args[0]))
            return {"bank_id": str(args[0])}
        raise AssertionError(f"Unexpected fetchrow SQL: {sql}")

    def _execute_insert_model(self, sql: str, args: tuple[Any, ...]) -> str:
        cols_part = sql.split("(", 1)[1].split(")", 1)[0]
        cols = [c.strip().strip('"').lower() for c in cols_part.split(",")]
        return "INSERT 0 1" if self._insert_model(dict(zip(cols, args, strict=True))) else "INSERT 0 0"

    def _delete_model(self, bank_id: str, mm_id: str) -> str:
        before = len(self._db.mental_models)
        self._db.mental_models = [
            m for m in self._db.mental_models if not (str(m["bank_id"]) == bank_id and str(m["id"]) == mm_id)
        ]
        return f"DELETE {before - len(self._db.mental_models)}"

    def _dispatch_model_dml(self, low: str, sql: str, args: tuple[Any, ...]) -> str:
        if "update" in low:
            self._db.updated_embeddings.append((str(args[0]), str(args[1])))
            return "UPDATE 1"
        if "delete" in low:
            return self._delete_model(str(args[0]), str(args[1]))
        return self._execute_insert_model(sql, args)

    async def execute(self, sql: str, *args: Any) -> str:
        low = sql.lower()
        if "mental_models" in low:
            return self._dispatch_model_dml(low, sql, args)
        if "knowledge_pages" in low:
            return self._insert_page(args)
        raise AssertionError(f"Unexpected execute SQL: {sql}")

    async def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        if "mental_models" not in sql.lower():
            raise AssertionError(f"Unexpected executemany SQL: {sql}")
        cols_part = sql.split("(", 1)[1].split(")", 1)[0]
        cols = [c.strip().strip('"').lower() for c in cols_part.split(",")]
        for values in rows:
            self._insert_model(dict(zip(cols, values, strict=True)))

    def _insert_model(self, record: dict[str, Any]) -> bool:
        key = (str(record["bank_id"]), str(record["id"]))
        if any((str(m["bank_id"]), str(m["id"])) == key for m in self._db.mental_models):
            return False
        self._db.mental_models.append({k: str(v) if v is not None else None for k, v in record.items()})
        return True

    def _conflicts_pg_unique_page(self, bank_id: str, parent_id: str | None, name: str) -> bool:
        canon = (bank_id, parent_id or "", name.lower())
        return any(
            (p["bank_id"], p["parent_id"] or "", p["name"].lower()) == canon
            for p in self._db.pages
            if p["kind"] == "page"
        )

    def _is_pg_duplicate_page(self, bank_id: str, parent_id: str | None, kind: str, name: str) -> bool:
        if self._oracle or kind != "page":
            return False
        return self._conflicts_pg_unique_page(bank_id, parent_id, name)

    def _insert_page(self, args: tuple[Any, ...]) -> str:
        pid, bank_id = str(args[0]), str(args[1])
        parent_id = str(args[2]) if args[2] is not None else None
        kind, name = str(args[3]), str(args[4])
        mm_id = str(args[5]) if args[5] is not None else None
        if any(p["id"] == pid for p in self._db.pages):
            return "INSERT 0 0"
        # PostgreSQL enforces uq_kp_folder_pagename; Oracle has no unique index on CLOB name.
        if self._is_pg_duplicate_page(bank_id, parent_id, kind, name):
            return "INSERT 0 0"
        self._db.pages.append(
            {
                "id": pid,
                "bank_id": bank_id,
                "parent_id": parent_id,
                "kind": kind,
                "name": name,
                "mental_model_id": mm_id,
                "sort_order": args[6],
                "managed": args[7],
            }
        )
        return "INSERT 0 1"


class _FakeBackend:
    _wraps_backend = True

    def __init__(self, db: _InMemoryKnowledgeDB, *, oracle: bool) -> None:
        self._conn = _FakeConn(db, oracle=oracle)
        self.ops = SimpleNamespace()

    @asynccontextmanager
    async def acquire(self):
        yield self._conn


def _build_merge_archive(
    source_bank: str,
    mental_models: list[dict[str, Any]],
    knowledge_pages: list[dict[str, Any]],
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": 1,
                    "source_bank_id": source_bank,
                    "archive_type": "documents",
                    "document_count": 0,
                    "fact_count": 0,
                    "observation_count": 0,
                    "mental_model_count": 0,
                    "knowledge_page_count": len(knowledge_pages),
                }
            ),
        )
        zf.writestr("mental_models.json", json.dumps(mental_models))
        zf.writestr("knowledge_pages.json", json.dumps(knowledge_pages))
    return buf.getvalue()


@dataclass(frozen=True, slots=True)
class _ArchiveKnowledge:
    mental_models: list[dict[str, Any]]
    knowledge_pages: list[dict[str, Any]]


def _default_archive_rows(bank_id: str, *, case_variants: bool = False) -> _ArchiveKnowledge:
    mms: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    for idx, (name, cron) in enumerate(_DEFAULT_ROOT_PAGES):
        mm_id = f"mm-{bank_id}-{idx}"
        display = f" {name.upper()} " if (case_variants and idx == 0) else name
        mms.append(
            {
                "id": mm_id,
                "bank_id": bank_id,
                "name": display.strip(),
                "content": f"Source {name}",
                "trigger": json.dumps({"refresh_cron": cron}),
            }
        )
        pages.append(
            {
                "id": f"kp-{bank_id}-{idx}",
                "parent_id": None,
                "kind": "page",
                "name": display,
                "mental_model_id": mm_id,
                "sort_order": idx,
                "managed": True,
            }
        )
    return _ArchiveKnowledge(mental_models=mms, knowledge_pages=pages)


def _seed_default_roots(db: _InMemoryKnowledgeDB, bank_id: str) -> None:
    for name, cron in _DEFAULT_ROOT_PAGES:
        db.seed_page(_PageSeed(bank_id=bank_id, name=name, refresh_cron=cron))


def _custom_repo_b_pages(src_folder_id: str) -> list[dict[str, Any]]:
    return [
        {
            "id": src_folder_id,
            "parent_id": None,
            "kind": "folder",
            "name": "Runbooks",
            "mental_model_id": None,
            "sort_order": 10,
            "managed": False,
        },
        {
            "id": "kp-src-deploy",
            "parent_id": src_folder_id,
            "kind": "page",
            "name": "Deploy checklist",
            "mental_model_id": "mm-src-deploy",
            "sort_order": 0,
            "managed": False,
        },
        {
            "id": "kp-src-custom-root",
            "parent_id": None,
            "kind": "page",
            "name": "Custom architecture",
            "mental_model_id": "mm-src-custom-root",
            "sort_order": 11,
            "managed": False,
        },
    ]


def _custom_repo_b_models(src_bank: str) -> list[dict[str, Any]]:
    return [
        {
            "id": "mm-src-deploy",
            "bank_id": src_bank,
            "name": "Deploy checklist",
            "content": "Run migrations before cutover.",
            "trigger": json.dumps({"refresh_cron": "0 4 * * *"}),
        },
        {
            "id": "mm-src-custom-root",
            "bank_id": src_bank,
            "name": "Custom architecture",
            "content": "Oracle 26ai notes.",
            "trigger": json.dumps({}),
        },
        {
            "id": "mm-standalone-custom",
            "bank_id": src_bank,
            "name": "Team conventions",
            "content": "Prefer concise PRs.",
            "trigger": json.dumps({}),
        },
    ]


def _append_custom_repo_b_items(db: _InMemoryKnowledgeDB, payload: _ArchiveKnowledge) -> None:
    src_bank = "coding-agent::repo-b"
    src_folder_id = "kp-src-runbooks"
    payload.knowledge_pages.extend(_custom_repo_b_pages(src_folder_id))
    payload.mental_models.extend(_custom_repo_b_models(src_bank))
    # Keep source pages alive in the same schema so cross-bank id collision remapping runs.
    db.seed_page(_PageSeed(bank_id=src_bank, name="Runbooks", kind="folder", page_id=src_folder_id))
    db.seed_page(
        _PageSeed(
            bank_id=src_bank,
            name="Deploy checklist",
            parent_id=src_folder_id,
            page_id="kp-src-deploy",
            mm_id="mm-src-deploy",
        )
    )
    db.seed_page(
        _PageSeed(
            bank_id=src_bank,
            name="Custom architecture",
            page_id="kp-src-custom-root",
            mm_id="mm-src-custom-root",
        )
    )


async def _run_merge(db: _InMemoryKnowledgeDB, spec: _MergeRunSpec) -> importer.ImportResult:
    backend = _FakeBackend(db, oracle=spec.oracle)
    store = SimpleNamespace(store_owned_for=lambda _b: False)
    with (
        patch("hindsight_api.engine.transfer.importer.schema._is_oracle", return_value=spec.oracle),
        patch("hindsight_api.engine.transfer.importer.assert_job_bank_alive_on_pool", AsyncMock()),
        patch("hindsight_api.engine.transfer.importer._ensure_restore_active", AsyncMock()),
        patch(
            "hindsight_api.engine.transfer.importer._replay_documents",
            AsyncMock(return_value=importer.ImportResult()),
        ),
        patch("hindsight_api.engine.transfer.importer._embed_in_batches", spec.embed_mock),
        patch("hindsight_api.engine.memories.get_memories", return_value=store),
    ):
        return await importer.import_documents(
            backend=backend,
            embeddings_model=object(),
            entity_resolver=object(),
            config=SimpleNamespace(text_search_extension="native"),
            format_date_fn=lambda _d: "",
            bank_id=spec.bank_id,
            archive=spec.archive,
            preserve_refresh_cron=spec.preserve_refresh_cron,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("oracle", [True, False], ids=["oracle", "postgres"])
async def test_merge_skips_duplicate_default_root_pages_and_hourly_crons(oracle: bool) -> None:
    """Merging a bank with the 5 default root pages into a target that already has them creates 0 clones/crons."""
    db = _InMemoryKnowledgeDB()
    _seed_default_roots(db, "ecossistema-ia")

    src = _default_archive_rows("coding-agent::repo-a", case_variants=True)
    for page, mm in zip(src.knowledge_pages, src.mental_models, strict=True):
        db.seed_page(
            _PageSeed(
                bank_id="coding-agent::repo-a",
                name=page["name"],
                page_id=page["id"],
                mm_id=mm["id"],
                refresh_cron="15 * * * *",
            )
        )
    archive = _build_merge_archive("coding-agent::repo-a", src.mental_models, src.knowledge_pages)
    embed_mock = AsyncMock(side_effect=lambda _m, texts: [[0.1]] * len(texts))

    result = await _run_merge(
        db, _MergeRunSpec(bank_id="ecossistema-ia", archive=archive, oracle=oracle, embed_mock=embed_mock)
    )

    assert result.knowledge_pages_imported == 0
    assert result.page_mental_models_imported == 0
    assert result.mental_models_imported == 0
    assert len(db.pages_for("ecossistema-ia")) == 5
    assert len(db.models_for("ecossistema-ia")) == 5
    assert len(db.crons_for("ecossistema-ia")) == 5
    embed_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("oracle", [True, False], ids=["oracle", "postgres"])
async def test_merge_preserves_custom_pages_folders_and_standalone_models_and_is_idempotent(oracle: bool) -> None:
    """Custom source pages/folders/MMs import cleanly while duplicate roots are skipped; re-run is 100% idempotent."""
    db = _InMemoryKnowledgeDB()
    _seed_default_roots(db, "ecossistema-ia")
    dst_folder = db.seed_page(_PageSeed(bank_id="ecossistema-ia", name="Runbooks", kind="folder"))

    src = _default_archive_rows("coding-agent::repo-b")
    _append_custom_repo_b_items(db, src)
    archive = _build_merge_archive("coding-agent::repo-b", src.mental_models, src.knowledge_pages)
    embed_mock = AsyncMock(side_effect=lambda _m, texts: [[0.1]] * len(texts))

    first = await _run_merge(
        db, _MergeRunSpec(bank_id="ecossistema-ia", archive=archive, oracle=oracle, embed_mock=embed_mock)
    )
    assert (first.knowledge_pages_imported, first.page_mental_models_imported, first.mental_models_imported) == (
        2,
        2,
        1,
    )
    assert embed_mock.await_count == 1
    assert len(embed_mock.await_args.args[1]) == 3

    dst_pages = db.pages_for("ecossistema-ia")
    deploy_node = next(p for p in dst_pages if p["name"] == "Deploy checklist")
    assert deploy_node["parent_id"] == dst_folder["id"]
    assert deploy_node["id"] != "kp-src-deploy"
    assert len(dst_pages) == 8
    assert len(db.models_for("ecossistema-ia")) == 8
    # Default preserve_refresh_cron=False strips cloned source crons on mode=merge.
    assert len(db.crons_for("ecossistema-ia")) == 5

    embed_mock.reset_mock()
    second = await _run_merge(
        db, _MergeRunSpec(bank_id="ecossistema-ia", archive=archive, oracle=oracle, embed_mock=embed_mock)
    )
    assert (second.knowledge_pages_imported, second.page_mental_models_imported, second.mental_models_imported) == (
        0,
        0,
        0,
    )
    assert len(db.pages_for("ecossistema-ia")) == 8
    assert len(db.models_for("ecossistema-ia")) == 8
    assert len(db.crons_for("ecossistema-ia")) == 5
    embed_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_merge_skips_page_already_present_under_same_mental_model_id_even_if_renamed() -> None:
    """A page renamed in target (keeping its mental_model_id) is not re-cloned on archive re-import."""
    db = _InMemoryKnowledgeDB()
    db.seed_page(_PageSeed(bank_id="dst", name="Renamed guide", mm_id="mm-stable-1", refresh_cron="10 * * * *"))
    archive = _build_merge_archive(
        "src",
        [
            {
                "id": "mm-stable-1",
                "bank_id": "src",
                "name": "Original guide",
                "content": "Old text",
                "trigger": json.dumps({"refresh_cron": "10 * * * *"}),
            }
        ],
        [
            {
                "id": "kp-src-1",
                "parent_id": None,
                "kind": "page",
                "name": "Original guide",
                "mental_model_id": "mm-stable-1",
                "sort_order": 0,
                "managed": False,
            }
        ],
    )
    embed_mock = AsyncMock(side_effect=lambda _m, texts: [[0.1]] * len(texts))

    result = await _run_merge(db, _MergeRunSpec(bank_id="dst", archive=archive, oracle=True, embed_mock=embed_mock))
    assert (result.knowledge_pages_imported, result.page_mental_models_imported, result.mental_models_imported) == (
        0,
        0,
        0,
    )
    assert len(db.pages_for("dst")) == 1
    assert len(db.models_for("dst")) == 1
    embed_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_merge_into_empty_target_reports_standalone_and_page_backing_counts_separately() -> None:
    """Empty target imports both page-backing and standalone models with accurate separate counters."""
    db = _InMemoryKnowledgeDB()
    archive = _build_merge_archive(
        "src",
        [
            {
                "id": "mm-page-1",
                "bank_id": "src",
                "name": "Core concepts",
                "content": "Backed page body.",
                "trigger": json.dumps({"refresh_cron": "41 * * * *"}),
            },
            {
                "id": "mm-standalone-1",
                "bank_id": "src",
                "name": "Glossary",
                "content": "Standalone model.",
                "trigger": json.dumps({}),
            },
        ],
        [
            {
                "id": "kp-page-1",
                "parent_id": None,
                "kind": "page",
                "name": "Core concepts",
                "mental_model_id": "mm-page-1",
                "sort_order": 0,
                "managed": True,
            }
        ],
    )
    embed_mock = AsyncMock(side_effect=lambda _m, texts: [[0.1]] * len(texts))

    result = await _run_merge(db, _MergeRunSpec(bank_id="fresh", archive=archive, oracle=True, embed_mock=embed_mock))
    assert (result.knowledge_pages_imported, result.page_mental_models_imported, result.mental_models_imported) == (
        1,
        1,
        1,
    )
    assert len(db.pages_for("fresh")) == 1
    assert len(db.models_for("fresh")) == 2
    assert len(db.crons_for("fresh")) == 0
    assert embed_mock.await_count == 1
    assert len(embed_mock.await_args.args[1]) == 2
