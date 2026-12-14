"""Deduplication helpers for merging knowledge pages and mental models into an existing bank.

``import_documents`` (``mode=merge``) folds a transfer archive into an existing target bank.
Without canonical tree deduplication, merging banks that share the default coding-agent root
pages (e.g. ``Component map``, ``Core concepts``, ``Conventions and patterns``,
``Key decisions and rationale``, ``Initiatives and enhancements``) clones every root page
under a fresh UUID on Oracle (where ``knowledge_pages.name`` is a CLOB without a unique index)
and inserts a duplicate backing ``mental_models`` row with an hourly ``refresh_cron`` on both
Oracle and PostgreSQL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..db.oracle import OracleLiteralStr
from ..db_utils import as_connection
from ..schema import fq_table
from .schema import TransferPage

CanonicalPageKey = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class ExistingBankKnowledge:
    """Snapshot of knowledge pages and mental models already present in a target bank."""

    page_ids: frozenset[str] = field(default_factory=frozenset)
    page_mm_to_node_id: dict[str, str] = field(default_factory=dict)
    canonical_node_ids: dict[CanonicalPageKey, str] = field(default_factory=dict)
    mental_model_ids: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True, slots=True)
class PageDedupOutcome:
    """Result of deduplicating incoming ``knowledge_pages`` against target bank state."""

    kept_pages: list[TransferPage]
    reused_node_ids: dict[str, str]
    kept_page_mm_ids: frozenset[str]
    skipped_page_count: int


@dataclass(frozen=True, slots=True)
class MergeKnowledgePlan:
    """Filtered pages and mental models to import into an existing target bank."""

    mental_models: list[dict[str, Any]]
    knowledge_pages: list[TransferPage]
    reused_node_ids: dict[str, str]
    skipped_page_count: int = 0
    skipped_mental_model_count: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.mental_models and not self.knowledge_pages


@dataclass(frozen=True, slots=True)
class RestoredMentalModels:
    """Exact counts of mental-model rows written during restore, split by ownership."""

    standalone: int = 0
    page_backing: int = 0


def canonical_page_key(parent_id: str | None, kind: str, name: str) -> CanonicalPageKey:
    """Canonical tree identity matching PG's ``uq_kp_folder_pagename`` semantics."""
    return (parent_id or "", kind, name.strip().lower())


def _is_page_ready(page: TransferPage, by_id: dict[str, TransferPage], placed: set[str]) -> bool:
    return page.parent_id is None or page.parent_id not in by_id or page.parent_id in placed


def topological_page_order(pages: list[TransferPage]) -> list[TransferPage]:
    """Order nodes parents-before-children so parent links resolve deterministically."""
    by_id = {p.id: p for p in pages}
    ordered: list[TransferPage] = []
    placed: set[str] = set()
    remaining = list(pages)
    while remaining:
        ready = [p for p in remaining if _is_page_ready(p, by_id, placed)]
        if not ready:
            ordered.extend(remaining)
            break
        ordered.extend(ready)
        placed.update(p.id for p in ready)
        remaining = [p for p in remaining if p.id not in placed]
    return ordered


async def load_existing_bank_knowledge(conn_or_backend: Any, bank_id: str) -> ExistingBankKnowledge:
    """Load existing page tree and mental model ids for ``bank_id`` (strictly bank-scoped)."""
    lit_bank_id = OracleLiteralStr(bank_id)
    async with as_connection(conn_or_backend) as conn:
        page_rows = await conn.fetch(
            f"SELECT id, parent_id, kind, name, mental_model_id FROM {fq_table('knowledge_pages')} WHERE bank_id = $1",
            lit_bank_id,
        )
        mm_rows = await conn.fetch(
            f"SELECT id FROM {fq_table('mental_models')} WHERE bank_id = $1",
            lit_bank_id,
        )
    canonical_node_ids: dict[CanonicalPageKey, str] = {}
    page_ids: set[str] = set()
    page_mm_to_node_id: dict[str, str] = {}
    for row in page_rows:
        node_id = str(row["id"])
        page_ids.add(node_id)
        mm_id = row["mental_model_id"]
        if mm_id is not None:
            page_mm_to_node_id.setdefault(str(mm_id), node_id)
        parent = str(row["parent_id"]) if row["parent_id"] is not None else None
        key = canonical_page_key(parent, str(row["kind"]), str(row["name"] or ""))
        canonical_node_ids.setdefault(key, node_id)
    return ExistingBankKnowledge(
        page_ids=frozenset(page_ids),
        page_mm_to_node_id=page_mm_to_node_id,
        canonical_node_ids=canonical_node_ids,
        mental_model_ids=frozenset(str(row["id"]) for row in mm_rows),
    )


def _match_existing_node_id(
    page: TransferPage,
    key: CanonicalPageKey,
    existing: ExistingBankKnowledge,
    seen_canonical: dict[CanonicalPageKey, str],
) -> str | None:
    if page.id in existing.page_ids:
        return page.id
    if page.mental_model_id is not None and page.mental_model_id in existing.page_mm_to_node_id:
        return existing.page_mm_to_node_id[page.mental_model_id]
    return seen_canonical.get(key)


def _dedup_pages(
    knowledge_pages: list[TransferPage],
    existing: ExistingBankKnowledge,
    initial_parent_map: dict[str, str],
) -> PageDedupOutcome:
    reused_node_ids = dict(initial_parent_map)
    seen_canonical = dict(existing.canonical_node_ids)
    kept_pages: list[TransferPage] = []
    kept_mm_ids: set[str] = set()
    skipped = 0
    for page in topological_page_order(knowledge_pages):
        resolved_parent = reused_node_ids.get(page.parent_id, page.parent_id) if page.parent_id else None
        key = canonical_page_key(resolved_parent, page.kind, page.name)
        matched_id = _match_existing_node_id(page, key, existing, seen_canonical)
        if matched_id is not None:
            reused_node_ids[page.id] = matched_id
            skipped += 1
            continue
        seen_canonical[key] = page.id
        kept_pages.append(page)
        if page.mental_model_id is not None:
            kept_mm_ids.add(page.mental_model_id)
    return PageDedupOutcome(
        kept_pages=kept_pages,
        reused_node_ids=reused_node_ids,
        kept_page_mm_ids=frozenset(kept_mm_ids),
        skipped_page_count=skipped,
    )


def _filter_mental_models(
    mental_models: list[dict[str, Any]],
    archive_page_mm_ids: frozenset[str],
    kept_page_mm_ids: frozenset[str],
    existing_mm_ids: frozenset[str],
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in mental_models:
        mm_id = str(row["id"])
        if mm_id in seen_ids or mm_id in existing_mm_ids:
            continue
        # Never insert a page-backing mental model (or its refresh_cron) when its page was deduplicated.
        if mm_id in archive_page_mm_ids and mm_id not in kept_page_mm_ids:
            continue
        seen_ids.add(mm_id)
        kept.append(row)
    return kept


def plan_merge_knowledge(
    mental_models: list[dict[str, Any]],
    knowledge_pages: list[TransferPage],
    existing: ExistingBankKnowledge,
    *,
    initial_parent_map: dict[str, str] | None = None,
) -> MergeKnowledgePlan:
    """Compute the exact new pages and mental models to insert on a ``mode=merge`` import."""
    pages_outcome = _dedup_pages(knowledge_pages, existing, initial_parent_map or {})
    archive_page_mm_ids = frozenset(p.mental_model_id for p in knowledge_pages if p.mental_model_id is not None)
    kept_models = _filter_mental_models(
        mental_models,
        archive_page_mm_ids,
        pages_outcome.kept_page_mm_ids,
        existing.mental_model_ids,
    )
    return MergeKnowledgePlan(
        mental_models=kept_models,
        knowledge_pages=pages_outcome.kept_pages,
        reused_node_ids=pages_outcome.reused_node_ids,
        skipped_page_count=pages_outcome.skipped_page_count,
        skipped_mental_model_count=len(mental_models) - len(kept_models),
    )
