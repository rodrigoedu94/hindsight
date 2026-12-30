"""Shared document dispatch for incoming retain batches."""

from dataclasses import dataclass

from .types import RetainContentDict


@dataclass
class RetainGroup:
    """One document's slice of a retain batch.

    ``retain_batch_async`` folds items that share an explicit ``document_id``
    into a single document. Grouping is done up front (not left to the
    orchestrator) so the token splitter and its per-document ``chunk_index``
    bookkeeping only ever see one document at a time — they assume a split never
    interleaves two documents. ``origins`` records the indices the items
    occupied in the submitted batch so per-input results merge back in order.
    ``document_id`` is ``None`` for an item that carried no explicit id (each
    such item is its own group and its own document).
    """

    document_id: str | None
    origins: list[int]
    contents: list[RetainContentDict]


@dataclass(frozen=True)
class DocumentIds:
    explicit: list[str]
    has_shared_document: bool


def document_ids(contents: list[RetainContentDict]) -> DocumentIds:
    # Walrus so the value TESTED is the value kept; reading `document_id` twice left the list
    # typed `list[str | None]` even though the filter had just excluded None.
    explicit_doc_ids = [doc_id for item in contents if (doc_id := item.get("document_id"))]
    has_shared_document = len(explicit_doc_ids) != len(set(explicit_doc_ids))
    return DocumentIds(explicit=explicit_doc_ids, has_shared_document=has_shared_document)


def group_by_document(contents: list[RetainContentDict]) -> list[RetainGroup]:
    groups: list[RetainGroup] = []
    groups_by_doc_id: dict[str, RetainGroup] = {}
    for idx, item in enumerate(contents):
        item_doc_id = item.get("document_id")
        existing = groups_by_doc_id.get(item_doc_id) if item_doc_id is not None else None
        if existing is not None:
            existing.origins.append(idx)
            existing.contents.append(item)
            continue
        group = RetainGroup(document_id=item_doc_id, origins=[idx], contents=[item])
        groups.append(group)
        if item_doc_id is not None:
            groups_by_doc_id[item_doc_id] = group
    return groups
