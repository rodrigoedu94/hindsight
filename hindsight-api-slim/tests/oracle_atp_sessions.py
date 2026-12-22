"""Serial ATP session acceptance. Only enter through tests.oracle_atp.preflight."""

import json
from pathlib import Path

import oracledb
import pytest
import pytest_asyncio
from alembic.script import ScriptDirectory

from hindsight_api import RequestContext
from hindsight_api.config import clear_config_cache
from hindsight_api.engine.db.oracle import _oracle_connect_params
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.task_backend import SyncTaskBackend, WorkerTaskBackend
from hindsight_api.migrations import run_migrations
from hindsight_api.tracing import unregister_span_recorder
from tests.oracle_wave4_support import DateparserQueryAnalyzer, StubCrossEncoder, StubEmbeddings

_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST = Path(__file__).with_name("atp_cases.json")


def required_cases(suite):
    cases = json.loads(_MANIFEST.read_text(encoding="utf-8"))[suite]
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("Empty or duplicate ATP cases")
    return tuple(cases)


class AutonomousSuite:
    def __init__(self, url, emit, cases):
        self.emit = emit
        self.expected = set(cases)
        self.collected = set()
        self.url = url
        self.passed = set()
        self.skipped = False

    def pytest_collection_finish(self, session):
        self.collected = {item.nodeid for item in session.items}
        if self.expected != self.collected or len(session.items) != len(self.expected):
            raise pytest.UsageError("ATP collection differs from the required cases")

    def pytest_deselected(self, items):
        self.skipped = True

    def complete(self):
        if self.skipped or not self.passed:
            return False
        return self.passed == self.collected == self.expected

    def pytest_runtest_logreport(self, report):
        if report.skipped or hasattr(report, "wasxfail"):
            self.skipped = True
            return
        if report.nodeid not in self.expected:
            self.skipped = True
            return
        if report.when == "call" and report.passed:
            if report.nodeid in self.passed:
                self.skipped = True
            self.passed.add(report.nodeid)
            self.emit(f"ATP PASS {report.nodeid} {report.duration:.2f}s")
        elif report.failed:
            self.emit(f"ATP FAIL {report.nodeid} {report.when}")

    def pytest_collectreport(self, report):
        if report.skipped:
            self.skipped = True

    @pytest.fixture(scope="session")
    def oracle_db_url(self):
        return self.url

    @pytest.fixture(autouse=True)
    def reset_config(self):
        clear_config_cache()
        yield
        clear_config_cache()

    @pytest.fixture
    def request_context(self):
        return RequestContext()

    @pytest_asyncio.fixture
    async def memory(self, request):
        clear_config_cache()
        inline = request.node.path.name in {
            "test_sessions_regressions.py",
            "test_sessions_metering_and_activity.py",
            "atp_smoke.py",
        }
        engine = MemoryEngine(
            db_url=self.url,
            memory_llm_provider="mock",
            memory_llm_model="mock",
            embeddings=StubEmbeddings(),
            cross_encoder=StubCrossEncoder("oracle", scores=[1.0] * 200, sigmoid_temperature=3.5),
            query_analyzer=DateparserQueryAnalyzer(),
            pool_min_size=1,
            pool_max_size=4,
            run_migrations=False,
            task_backend=SyncTaskBackend() if inline else WorkerTaskBackend(),
            skip_llm_verification=True,
        )
        try:
            await engine.initialize()
            yield engine
        finally:
            await engine.close()
            unregister_span_recorder(engine._llm_recorder)
            clear_config_cache()

    @pytest_asyncio.fixture
    async def api_client(self, memory):
        import httpx

        from hindsight_api.api import create_app

        transport = httpx.ASGITransport(app=create_app(memory, initialize_memory=False))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def _migrate(url, owner, emit):
    run_migrations(url, schema=owner)
    head = ScriptDirectory(str(_ROOT / "hindsight_api/alembic")).get_current_head()
    with oracledb.connect(**_oracle_connect_params(url)) as conn:
        if not head or conn.cursor().execute("SELECT version_num FROM alembic_version").fetchall() != [(head,)]:
            raise RuntimeError("ATP migration did not reach the unique Alembic head")
        emit(f"ATP migration verified at {head}")


def _run_tests(suite, cases):
    # No implicit fixtures, dotenv loading, xdist or marker selection.
    result = pytest.main(
        [
            "--noconftest",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-p",
            "pytest_asyncio.plugin",
            "-p",
            "pytest_timeout",
            "--timeout=480",
            "--tb=no",
            "--show-capture=no",
            "-x",
            "-v",
            *(str(_ROOT / case) for case in cases),
        ],
        plugins=[suite],
    )
    return result


def _verify_cleanup(url):
    with oracledb.connect(**_oracle_connect_params(url)) as conn:
        if conn.cursor().execute("SELECT COUNT(*) FROM banks").fetchone() != (0,):
            raise RuntimeError("ATP test banks remain")


def run(url, owner, emit, name):
    cases = required_cases(name)
    suite = AutonomousSuite(url, emit, cases)
    oracledb.defaults.fetch_lobs = False
    migrated = name not in {"backend", "indexes"}
    if migrated:
        _migrate(url, owner, emit)
    result = _run_tests(suite, cases)
    if result or not suite.complete():
        emit(f"ATP incomplete | status {int(result)} | {len(suite.passed)} passed | skipped={suite.skipped}")
        return 1
    if migrated:
        _verify_cleanup(url)
    emit(f"ATP complete | {name} | {len(suite.passed)} passed | 0 skipped")
    return 0
