"""Knowledge banks through the HTTP API, the same scenarios on PostgreSQL and on Oracle.

PostgreSQL is the control: what it does is what the Oracle store has to do. The Oracle half is
marked `oracle`, so it runs only with ORACLE_TEST_DSN set.
"""

import asyncio
import io
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest

from hindsight_api.engine.cross_encoder import CrossEncoderModel
from hindsight_api.engine.embeddings import Embeddings
from hindsight_api.knowledge.embedders import EmbedInput
from hindsight_api.knowledge.service import get_knowledge_service
from tests.oracle_kb_plan import check_candidate_plans
from tests.test_knowledge_banks import FakeEmbedder

KB = "/v1/default/knowledge-banks"
KB_TABLES = ("KB_DOCUMENTS", "KB_PASSAGES", "KB_PASSAGE_VECTORS")
# A healthy search of these banks takes well under a second, so this bound only fails on a query
# whose cost grows with the bank, not on a slow runner.
SEARCH_SECONDS = 5.0
GIVE_UP_SECONDS = 90.0


class _NoMemoryEmbeddings(Embeddings):
    """The memory banks' embedder, which nothing here uses: it saves loading the real model."""

    provider_name = "mock"
    dimension = 384

    async def initialize(self) -> None:
        return None

    async def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 383 for _ in texts]


class _NoCrossEncoder(CrossEncoderModel):
    provider_name = "mock"

    async def initialize(self) -> None:
        return None

    async def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [0.5] * len(pairs)


@pytest.fixture(scope="session")
def embeddings() -> Embeddings:
    return _NoMemoryEmbeddings()


@pytest.fixture(scope="session")
def cross_encoder() -> CrossEncoderModel:
    return _NoCrossEncoder()


class TextOnlyEmbedder(FakeEmbedder):
    """A text-only model that refuses an empty input, as OpenAI-compatible servers do."""

    def __init__(self) -> None:
        super().__init__(frozenset({"text"}))

    async def embed_documents(self, items: list[EmbedInput]) -> list[list[float]]:
        if any(not ((i.title or "") + (i.text or "")).strip() for i in items):
            raise ValueError("input cannot be an empty string")
        return await super().embed_documents(items)


@asynccontextmanager
async def _bank(memory, embedder: FakeEmbedder) -> AsyncIterator[tuple[httpx.AsyncClient, str]]:
    from hindsight_api.api import create_app

    service = get_knowledge_service(memory)
    previous, service._embedder = service._embedder, embedder
    transport = httpx.ASGITransport(app=create_app(memory, initialize_memory=False))
    url = f"{KB}/kb-{uuid.uuid4().hex[:8]}"
    async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=None) as client:
        try:
            r = await client.post(KB, json={"bank_id": url.rsplit("/", 1)[1]})
            assert r.status_code == 200, r.text
            yield client, url
        finally:
            await client.delete(url)
            service._embedder = previous


async def _ingest(client: httpx.AsyncClient, url: str, items: list[dict]) -> None:
    for i in range(0, len(items), 100):
        r = await client.post(f"{url}/ingest", json={"items": items[i : i + 100]})
        assert r.status_code == 200, r.text


async def _timed_search(client: httpx.AsyncClient, url: str, query: str) -> tuple[list[dict], float]:
    start = time.perf_counter()
    try:
        r = await asyncio.wait_for(client.post(f"{url}/search", json={"query": query}), GIVE_UP_SECONDS)
    except TimeoutError:
        pytest.fail(f"the search was still running after {GIVE_UP_SECONDS:.0f}s")
    seconds = time.perf_counter() - start
    assert r.status_code == 200, r.text
    return r.json()["results"], seconds


# --- search time as a bank grows ------------------------------------------------------------


def _many_short_documents(count: int) -> list[dict]:
    """One passage each, all about blue, and one about a red key."""
    items = [{"document_id": f"blue-{i}", "text": f"blue report number {i}"} for i in range(count - 1)]
    return [*items, {"document_id": "target", "text": "the red key is in the drawer"}]


def _long_documents(count: int, passages: int) -> list[dict]:
    """Each paragraph is a heading and its body, and a heading always starts a passage."""

    def text(d: int) -> str:
        body = [f"# Section {p}\n\nblue paragraph {p} of document {d}" for p in range(passages)]
        if d == count - 1:
            body[passages // 2] = "# Section key\n\nthe red key is in the drawer"
        return "\n\n".join(body)

    return [{"document_id": f"long-{d}" if d < count - 1 else "target", "text": text(d)} for d in range(count)]


SHAPES = {
    "100-short": (_many_short_documents(100), 100),
    "500-short": (_many_short_documents(500), 500),
    "5000-long": (_long_documents(50, 100), 5000),
    # 116 documents and about 12,400 passages: a real corpus waiting to be loaded.
    "116-long": (_long_documents(116, 107), 116 * 107),
}


async def _check_search_time(memory, shape: str, record_property, before_search=None) -> None:
    items, passages = SHAPES[shape]
    async with _bank(memory, FakeEmbedder()) as (client, url):
        await _ingest(client, url, items)
        stats = (await client.get(url)).json()
        assert (stats["ready_count"], stats["passage_count"]) == (len(items), passages)
        if before_search:
            await before_search()
        results, seconds = await _timed_search(client, url, "red key")
        print(f"MEASURED {shape}: {seconds:.3f}s, {passages} passages")
        record_property("search_seconds", round(seconds, 3))
        assert results[0]["document_id"] == "target"
        assert seconds < SEARCH_SECONDS, f"{seconds:.3f}s to search {passages} passages"
        if (await memory._get_backend()).backend_type == "oracle":
            if shape == "500-short":
                assert seconds < 0.5, f"{seconds:.3f}s to search 500 documents"
            with check_candidate_plans():
                repeat, _ = await _timed_search(client, url, "red key")
            assert repeat == results
            if shape == "100-short":
                with check_candidate_plans(previous=True):
                    prior, _ = await _timed_search(client, url, "red key")
                assert prior == results


@pytest.mark.timeout(900)
@pytest.mark.parametrize("shape", SHAPES)
async def test_search_time_postgresql(memory, shape, record_property):
    await _check_search_time(memory, shape, record_property)


async def _statistics(memory, call: str, *, expect_empty: bool) -> None:
    """Run a ``DBMS_STATS`` procedure on each table: what it leaves is all the optimizer knows of them."""
    async with (await memory._get_backend()).acquire() as conn:
        for table in KB_TABLES:
            if expect_empty:
                assert not await conn.fetchval(f"SELECT COUNT(*) FROM {table}"), f"{table} is not empty"
            # no_invalidate: or Oracle may go on using the plan an earlier test left for the same query.
            await conn.execute(f"BEGIN DBMS_STATS.{call}(USER, '{table}', no_invalidate => FALSE); END;")


@pytest.mark.oracle
@pytest.mark.timeout(900)
@pytest.mark.parametrize("statistics", ["never-analyzed", "analyzed-empty", "analyzed-again"])
@pytest.mark.parametrize("shape", SHAPES)
async def test_search_time_oracle(oracle_memory, shape, statistics, record_property):
    """``analyzed-empty`` is a server whose first bank is filled after the nightly statistics job ran;
    ``analyzed-again`` is the same server once the job has seen the documents."""
    before = "DELETE_TABLE_STATS" if statistics == "never-analyzed" else "GATHER_TABLE_STATS"
    await _statistics(oracle_memory, before, expect_empty=True)

    async def analyze_again() -> None:
        await _statistics(oracle_memory, "GATHER_TABLE_STATS", expect_empty=False)

    again = analyze_again if statistics == "analyzed-again" else None
    await _check_search_time(oracle_memory, shape, record_property, again)


# --- PDF pages with no text, on a server whose embedder reads only text -----------------------


def _pdf(*pages: str) -> bytes:
    """A PDF with one text line per page; an empty string is a page with no text layer, as a scan is."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 24 Tf 40 700 Td ({text}) Tj ET".encode() if text else b"0 0 1 rg 40 40 200 200 re f"
        objects += [
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>".encode(),
            b"<< /Length %d >>stream\n" % len(stream) + stream + b"\nendstream",
        ]
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for n, body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % n + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    out.writelines(b"%010d 00000 n \n" % o for o in offsets)
    out.write(b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref))
    return out.getvalue()


async def _upload_pdf(client: httpx.AsyncClient, url: str, filename: str, *pages: str) -> dict:
    r = await client.post(f"{url}/files/ingest", files=[("files", (filename, _pdf(*pages), "application/pdf"))])
    assert r.status_code == 202, r.text
    r = await client.get(f"{url}/documents/{r.json()['document_ids'][0]}")
    return r.json()


async def _check_pdf_with_one_scanned_page(memory) -> None:
    """One page without text must not cost the document its other pages."""
    async with _bank(memory, TextOnlyEmbedder()) as (client, url):
        document = await _upload_pdf(client, url, "scan_003.pdf", "the red key", "")
        assert (document["status"], document["error"]) == ("ready", None)
        results, _ = await _timed_search(client, url, "red key")
        assert results[0]["page"] == 1


async def _check_pdf_with_no_text(memory) -> None:
    """Nothing to search by: the document fails for good and says so, instead of retrying."""
    async with _bank(memory, TextOnlyEmbedder()) as (client, url):
        document = await _upload_pdf(client, url, "scan_003.pdf", "")
        assert document["status"] == "failed"
        assert "no text" in document["error"]


async def _check_named_scan(memory) -> None:
    """The control: a file name with real words is embedded in place of the missing text."""
    async with _bank(memory, TextOnlyEmbedder()) as (client, url):
        document = await _upload_pdf(client, url, "red key contract.pdf", "")
        assert (document["status"], document["error"]) == ("ready", None)


PDF_CHECKS = {
    "one-scanned-page": _check_pdf_with_one_scanned_page,
    "no-text": _check_pdf_with_no_text,
    "named-scan": _check_named_scan,
}


@pytest.mark.parametrize("case", PDF_CHECKS)
async def test_pdf_without_text_postgresql(memory, case):
    await PDF_CHECKS[case](memory)


@pytest.mark.oracle
@pytest.mark.parametrize("case", PDF_CHECKS)
async def test_pdf_without_text_oracle(oracle_memory, case):
    await PDF_CHECKS[case](oracle_memory)


async def _search_pdf_pages(memory) -> None:
    async with _bank(memory, TextOnlyEmbedder()) as (client, url):
        for doc in range(20):
            pages = [f"blue report {doc} section {letter}" for letter in "ABCDEFGHIJKLMNOPQRSTUVWXY"]
            if doc == 19:
                pages[7] = "the red key is in the drawer"
            document = await _upload_pdf(client, url, f"scan_{doc:03}.pdf", *pages)
            assert document["status"] == "ready", document["error"]

        backend = await memory._get_backend()
        async with backend.acquire() as conn:
            extras = await conn.fetchval(
                "SELECT COUNT(*) FROM kb_passage_vectors WHERE bank_id = $1", url.rsplit("/", 1)[1]
            )
        assert extras >= 1000
        hits, seconds = await _timed_search(client, url, "red key")
        print(f"MEASURED pdf: {seconds:.3f}s, 500 pages, {extras} extra vectors")
        assert (hits[0]["filename"], hits[0]["page"]) == ("scan_019.pdf", 8)
        assert seconds < SEARCH_SECONDS
        if backend.backend_type == "oracle":
            with check_candidate_plans():
                repeat, _ = await _timed_search(client, url, "red key")
            assert repeat == hits


@pytest.mark.timeout(900)
async def test_many_pdf_vectors_postgresql(memory):
    await _search_pdf_pages(memory)


@pytest.mark.oracle
@pytest.mark.timeout(900)
async def test_many_pdf_vectors_oracle(oracle_memory):
    await _search_pdf_pages(oracle_memory)
