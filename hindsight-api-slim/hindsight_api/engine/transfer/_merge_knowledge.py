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

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..db.oracle import OracleLiteralStr
from ..db_utils import as_connection
from ..schema import fq_table
from .schema import TransferPage

CanonicalPageKey = tuple[str, str, str]
_MERGE_PAGE_ID_NAMESPACE = uuid.UUID("a4b2d8e0-7c1f-5d3a-9e6b-1f2c3d4e5f60")


@dataclass(frozen=True, slots=True)
class ExistingBankKnowledge:
    """Snapshot of knowledge pages and mental models already present in a target bank."""

    bank_id: str | None = None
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
    remapped_mm_ids: dict[str, str] = field(default_factory=dict)
    skipped_page_count: int = 0
    skipped_mental_model_count: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.mental_models and not self.knowledge_pages


@dataclass(frozen=True, slots=True)
class RestoredMentalModels:
    """Exact counts and inserted IDs of mental-model rows written during restore, split by ownership."""

    standalone: int = 0
    page_backing: int = 0
    inserted_ids: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True, slots=True)
class RestoredPages:
    """Exact inserted page count and page list written during ``_restore_pages_with_tracking``."""

    count: int = 0
    inserted_pages: list[TransferPage] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class MergeKnowledgeOptions:
    """Optional parent-map carry-over and cron-handling controls for ``plan_merge_knowledge``."""

    initial_parent_map: dict[str, str] = field(default_factory=dict)
    preserve_refresh_cron: bool = False


@dataclass(frozen=True, slots=True)
class RestorePagesOptions:
    """Optional parent remapping and destination-bank ownership checks for page restore."""

    parent_id_map: dict[str, str] = field(default_factory=dict)
    owned_parent_ids: frozenset[str] | None = None


def canonical_page_key(parent_id: str | None, kind: str, name: str) -> CanonicalPageKey:
    """Canonical tree identity matching PG's ``uq_kp_folder_pagename`` semantics."""
    return (parent_id or "", kind, name.strip().lower())


def deterministic_remapped_page_id(bank_id: str, source_page_id: str) -> str:
    """Return a deterministic UUIDv5 when a source page id collides with another bank."""
    return str(uuid.uuid5(_MERGE_PAGE_ID_NAMESPACE, f"{bank_id}:{source_page_id}"))


def deterministic_remapped_mm_id(bank_id: str, source_mm_id: str) -> str:
    """Return a deterministic UUIDv5 when an imported page's backing model id collides with a standalone model."""
    return str(uuid.uuid5(_MERGE_PAGE_ID_NAMESPACE, f"mm:{bank_id}:{source_mm_id}"))


_CRON_TRIGGER_KEYS = frozenset({"refresh_cron", "full_refresh_cron"})


def _parse_trigger_mapping(raw_trigger: Any) -> tuple[dict[str, Any] | None, bool]:
    """Decode ``trigger`` as a mapping, returning ``(mapping, was_json_str)``."""
    if isinstance(raw_trigger, dict):
        return raw_trigger, False
    if not isinstance(raw_trigger, str):
        return None, False
    try:
        parsed = json.loads(raw_trigger)
    except ValueError:
        return None, True
    return (parsed if isinstance(parsed, dict) else None), True


def strip_cloned_refresh_crons(row: dict[str, Any]) -> dict[str, Any]:
    """Strip ``refresh_cron`` / ``full_refresh_cron`` from a merged mental model's ``trigger`` payload.

    Prevents ``mode=merge`` imports from silently activating cloned source-bank cron schedules
    in the destination bank while preserving ``refresh_after_consolidation`` and other fields.
    """
    parsed, was_str = _parse_trigger_mapping(row.get("trigger"))
    if parsed is None or not (_CRON_TRIGGER_KEYS & parsed.keys()):
        return row
    cleaned = {k: v for k, v in parsed.items() if k not in _CRON_TRIGGER_KEYS}
    return {**row, "trigger": json.dumps(cleaned) if was_str else cleaned}


def resolve_mapped_id(raw_id: str | None, id_map: dict[str, str]) -> str | None:
    """Resolve chained page/folder ID remappings transitively (e.g. ``B -> A -> new-A``)."""
    if raw_id is None:
        return None
    current = raw_id
    visited: set[str] = set()
    while current in id_map and current not in visited:
        visited.add(current)
        nxt = id_map[current]
        if nxt == current:
            break
        current = nxt
    return current


def row_was_inserted(status: Any) -> bool:
    """Return True unless the SQL command tag explicitly reports zero inserted rows."""
    if not isinstance(status, str):
        return True
    parts = status.strip().split()
    if len(parts) < 2 or parts[0].upper() != "INSERT":
        return True
    return int(parts[-1]) > 0 if parts[-1].isdigit() else True


def _is_page_ready(
    page: TransferPage,
    by_id: dict[str, TransferPage],
    placed: set[str],
    parent_id_map: dict[str, str] | None = None,
) -> bool:
    parent_id = resolve_mapped_id(page.parent_id, parent_id_map) if parent_id_map else page.parent_id
    return parent_id is None or parent_id not in by_id or parent_id in placed


def topological_page_order(
    pages: list[TransferPage],
    *,
    parent_id_map: dict[str, str] | None = None,
) -> list[TransferPage]:
    """Order nodes parents-before-children so parent links resolve deterministically."""
    by_id = {p.id: p for p in pages}
    ordered: list[TransferPage] = []
    placed: set[str] = set()
    remaining = list(pages)
    while remaining:
        ready = [p for p in remaining if _is_page_ready(p, by_id, placed, parent_id_map)]
        if not ready:
            ordered.extend(remaining)
            break
        ordered.extend(ready)
        placed.update(p.id for p in ready)
        remaining = [p for p in remaining if p.id not in placed]
    return ordered


def assert_page_backing_models_inserted(
    planned_pages: list[TransferPage],
    planned_models: list[dict[str, Any]],
    inserted_mm_ids: frozenset[str],
) -> None:
    """Reject a merge transaction if any planned page's backing model insert conflicted concurrently."""
    conflicted_mm_ids = {str(row["id"]) for row in planned_models} - inserted_mm_ids
    for page in planned_pages:
        if page.mental_model_id in conflicted_mm_ids:
            raise RuntimeError(
                f"Backing mental model '{page.mental_model_id}' for page '{page.name}' "
                "conflicted concurrently during merge"
            )


def find_orphaned_backing_model_ids(
    planned_pages: list[TransferPage],
    inserted_pages: list[TransferPage],
    inserted_mm_ids: frozenset[str],
) -> frozenset[str]:
    """Return newly inserted backing model IDs whose owning page insert was skipped on conflict."""
    inserted_page_ids = {p.id for p in inserted_pages}
    skipped_mm_ids = {p.mental_model_id for p in planned_pages if p.id not in inserted_page_ids and p.mental_model_id}
    return frozenset(skipped_mm_ids & inserted_mm_ids)


async def delete_orphaned_backing_models(
    conn_or_backend: Any,
    bank_id: str,
    orphan_mm_ids: frozenset[str],
) -> None:
    """Delete newly inserted backing mental models whose page insert conflicted within the same transaction."""
    if not orphan_mm_ids:
        return
    lit_bank_id = OracleLiteralStr(bank_id)
    async with as_connection(conn_or_backend) as conn:
        for mm_id in sorted(orphan_mm_ids):
            await conn.execute(
                f"DELETE FROM {fq_table('mental_models')} WHERE bank_id = $1 AND id = $2",
                lit_bank_id,
                OracleLiteralStr(mm_id),
            )


def resolve_planned_embeddings(tx_plan: Any, mm_embeddings: dict[str, list[float]]) -> dict[str, list[float]]:
    """Map each planned target mental-model ID to its regenerated embedding vector."""
    return {
        str(row["id"]): mm_embeddings[src_id]
        for row in tx_plan.mental_models
        if (src_id := str(row["id"])) in mm_embeddings
        or (src_id := tx_plan.remapped_mm_ids.get(str(row["id"]), "")) in mm_embeddings
    }


async def execute_tracked_restore_batch(
    conn: Any,
    sql: str,
    batch: list[tuple[str | None, tuple[Any, ...]]],
    inserted_ids_out: set[str],
) -> int:
    """Execute a restore batch row-by-row, recording each actually inserted row ID."""
    count = 0
    for row_id, values in batch:
        if not row_was_inserted(await conn.execute(sql, *values)):
            continue
        count += 1
        if row_id is not None:
            inserted_ids_out.add(row_id)
    return count


async def resolve_page_insert_ids(
    conn: Any,
    bank_id: str,
    pages: list[TransferPage],
    parent_id_map: dict[str, str],
) -> dict[str, str]:
    """Map every incoming page id to its destination id, remapping cross-bank collisions deterministically."""
    lit_bank_id = OracleLiteralStr(bank_id)
    id_map: dict[str, str] = dict(parent_id_map)
    for page in pages:
        page_id = page.id
        if await conn.fetchval(
            f"SELECT 1 FROM {fq_table('knowledge_pages')} WHERE id = $1 AND bank_id <> $2",
            OracleLiteralStr(page_id),
            lit_bank_id,
        ):
            page_id = deterministic_remapped_page_id(bank_id, page.id)
        id_map[page.id] = page_id
    return id_map


def validate_page_parent_ownership(
    parent_id: str | None,
    owned_ids: set[str],
    page_name: str,
    bank_id: str,
) -> None:
    """Ensure every resolved parent folder belongs to ``bank_id``."""
    if parent_id is None:
        return
    if parent_id not in owned_ids:
        raise ValueError(
            f"Resolved parent folder '{parent_id}' for page '{page_name}' does not belong to bank '{bank_id}'"
        )


async def record_existing_owned_page_id(conn: Any, bank_id: str, page_id: str, owned_ids: set[str]) -> None:
    """Register ``page_id`` as owned by ``bank_id`` when a conflict skip hits an existing row in ``bank_id``."""
    if await conn.fetchval(
        f"SELECT 1 FROM {fq_table('knowledge_pages')} WHERE id = $1 AND bank_id = $2",
        OracleLiteralStr(page_id),
        OracleLiteralStr(bank_id),
    ):
        owned_ids.add(page_id)


async def lock_knowledge_tree_for_bank(conn_or_backend: Any, bank_id: str) -> None:
    """Serialize structural page-tree writers on the bank row (matches ``_kp_lock_bank``)."""
    async with as_connection(conn_or_backend) as conn:
        await conn.fetchrow(
            f"SELECT bank_id FROM {fq_table('banks')} WHERE bank_id = $1 FOR NO KEY UPDATE",
            OracleLiteralStr(bank_id),
        )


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
        bank_id=bank_id,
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
    if existing.bank_id is not None:
        remapped = deterministic_remapped_page_id(existing.bank_id, page.id)
        if remapped in existing.page_ids:
            return remapped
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
        resolved_parent = resolve_mapped_id(page.parent_id, reused_node_ids)
        key = canonical_page_key(resolved_parent, page.kind, page.name)
        matched_id = _match_existing_node_id(page, key, existing, seen_canonical)
        if matched_id is not None:
            reused_node_ids[page.id] = resolve_mapped_id(matched_id, reused_node_ids) or matched_id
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


@dataclass(frozen=True, slots=True)
class _RemappedPageModels:
    pages: list[TransferPage]
    new_to_old: dict[str, str]
    old_to_new: dict[str, str]


@dataclass(frozen=True, slots=True)
class _ModelFilterContext:
    archive_page_mm_ids: frozenset[str]
    kept_page_mm_ids: frozenset[str]
    existing_mm_ids: frozenset[str]
    remapped_old_to_new: dict[str, str]
    preserve_refresh_cron: bool = False


def _allocate_remapped_mm_id(bank_id: str | None, mm_id: str, taken: set[str]) -> str:
    if bank_id is not None:
        candidate = deterministic_remapped_mm_id(bank_id, mm_id)
        if candidate not in taken:
            return candidate
    return str(uuid.uuid4())


def _remap_colliding_page_models(
    kept_pages: list[TransferPage],
    mental_models: list[dict[str, Any]],
    existing: ExistingBankKnowledge,
) -> _RemappedPageModels:
    """Remap backing model IDs that collide with an existing standalone model in the target bank."""
    archive_mm_ids = {str(row["id"]) for row in mental_models}
    taken = set(existing.mental_model_ids) | archive_mm_ids
    old_to_new: dict[str, str] = {}
    new_to_old: dict[str, str] = {}
    updated_pages: list[TransferPage] = []
    for page in kept_pages:
        mm_id = page.mental_model_id
        if mm_id is None or mm_id not in existing.mental_model_ids:
            updated_pages.append(page)
            continue
        if mm_id not in archive_mm_ids:
            raise ValueError(
                f"Imported page '{page.name}' references mental model '{mm_id}' that already exists "
                "in the target bank without a backing row in the archive"
            )
        fresh_id = old_to_new.get(mm_id)
        if fresh_id is None:
            fresh_id = _allocate_remapped_mm_id(existing.bank_id, mm_id, taken)
            taken.add(fresh_id)
            old_to_new[mm_id] = fresh_id
            new_to_old[fresh_id] = mm_id
        updated_pages.append(page.model_copy(update={"mental_model_id": fresh_id}))
    return _RemappedPageModels(pages=updated_pages, new_to_old=new_to_old, old_to_new=old_to_new)


def _filter_mental_models(
    mental_models: list[dict[str, Any]],
    ctx: _ModelFilterContext,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in mental_models:
        orig_id = str(row["id"])
        target_id = ctx.remapped_old_to_new.get(orig_id, orig_id)
        if target_id in seen_ids:
            continue
        if orig_id not in ctx.remapped_old_to_new and orig_id in ctx.existing_mm_ids:
            continue
        # Never insert a page-backing mental model (or its refresh_cron) when its page was deduplicated.
        if orig_id in ctx.archive_page_mm_ids and orig_id not in ctx.kept_page_mm_ids:
            continue
        seen_ids.add(target_id)
        out_row = {**row, "id": target_id} if target_id != orig_id else row
        if not ctx.preserve_refresh_cron:
            out_row = strip_cloned_refresh_crons(out_row)
        kept.append(out_row)
    return kept


def plan_merge_knowledge(
    mental_models: list[dict[str, Any]],
    knowledge_pages: list[TransferPage],
    existing: ExistingBankKnowledge,
    options: MergeKnowledgeOptions | None = None,
) -> MergeKnowledgePlan:
    """Compute the exact new pages and mental models to insert on a ``mode=merge`` import."""
    opts = options or MergeKnowledgeOptions()
    pages_outcome = _dedup_pages(knowledge_pages, existing, opts.initial_parent_map)
    remapped = _remap_colliding_page_models(
        pages_outcome.kept_pages,
        mental_models,
        existing,
    )
    archive_page_mm_ids = frozenset(p.mental_model_id for p in knowledge_pages if p.mental_model_id is not None)
    filter_ctx = _ModelFilterContext(
        archive_page_mm_ids=archive_page_mm_ids,
        kept_page_mm_ids=pages_outcome.kept_page_mm_ids,
        existing_mm_ids=existing.mental_model_ids,
        remapped_old_to_new=remapped.old_to_new,
        preserve_refresh_cron=opts.preserve_refresh_cron,
    )
    kept_models = _filter_mental_models(mental_models, filter_ctx)
    return MergeKnowledgePlan(
        mental_models=kept_models,
        knowledge_pages=remapped.pages,
        reused_node_ids=pages_outcome.reused_node_ids,
        remapped_mm_ids=remapped.new_to_old,
        skipped_page_count=pages_outcome.skipped_page_count,
        skipped_mental_model_count=len(mental_models) - len(kept_models),
    )
