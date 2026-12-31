"""Run the Oracle tests on a disposable Autonomous container (oracle/adb-free).

    ADB_FREE_STATE=<dir> python -m tests.oracle_container [pytest arguments]

ADB_FREE_STATE holds ``tls_wallet/`` and the ``ADMIN`` and ``WALLET`` password files of the
container. Only a loopback database without an OCI identity is accepted, so a cloud database
is refused even when its wallet is supplied. The signed acceptance stays in tests.oracle_atp.
"""

import json
import os
import re
import secrets
import sys
import warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlencode

import pytest
import pytest_asyncio

# The ordinary conftest refuses Oracle settings, so it is imported before any is set.
from tests.conftest import (  # noqa: F401  # fixtures re-exported to pytest
    _cleanup_leaked_span_recorders,
    _close_aiohttp_sessions,
    _reset_config_cache,
    _restore_global_metrics_collector,
    _teardown_memory_engine,
    api_client,
    cross_encoder,
    default_json_mode,
    embeddings,
    engine_query_analyzer,
    query_analyzer,
    request_context,
)
from tests.conftest import pytest_collection_modifyitems as close_sessions_after_async_tests

ALIAS = "myatp_tp"
LOOPBACK = {"localhost", "127.0.0.1"}
OWNER_PRIVILEGES = (
    "CREATE SESSION, CREATE TABLE, CREATE SEQUENCE, CREATE VIEW, CREATE PROCEDURE, "
    "CREATE TRIGGER, CREATE TYPE, CREATE PROPERTY GRAPH, CTXAPP"
)
# Creates its own tables, with names the migrated schema already uses.
UNMIGRATED = {"test_oracle_backend_integration.py"}
# They judge the wording of a real LLM; the container run uses the mock one.
NEEDS_REAL_LLM = {
    "tests/test_oracle_http_integration.py::TestOracleEndToEnd::test_full_lifecycle",
    "tests/test_oracle_integration.py::TestSearchRetrieval::test_search_with_limit",
}
# General tests that fail on Oracle, by reason.
KNOWN_FAILURES = Path(__file__).with_name("oracle_container_known.json")
# Not about the database, or about how PostgreSQL lays the rows out.
NOT_GENERAL = ("oracle", "hs_llm_mat", "hs_llm_core", "integration", "slow", "memory_backend_incompatible")
IDENTITY = """SELECT JSON_VALUE(cloud_identity, '$.DATABASE_OCID') FROM sys.v_$pdbs
    WHERE con_id = TO_NUMBER(SYS_CONTEXT('USERENV', 'CON_ID'))"""


@dataclass(frozen=True)
class Container:
    state: Path

    @classmethod
    def from_env(cls):
        container = cls(Path(os.environ["ADB_FREE_STATE"]).resolve())
        container.require_loopback()
        return container

    @property
    def wallet(self):
        return self.state / "tls_wallet"

    def secret(self, name):
        return (self.state / name).read_text(encoding="utf-8").strip()

    def require_loopback(self):
        hosts = set(re.findall(r"\(\s*host\s*=\s*([^)\s]+)", (self.wallet / "tnsnames.ora").read_text(), re.I))
        if not hosts or hosts - LOOPBACK:
            raise ValueError("The wallet must only point at a loopback container")

    def url(self, user, password):
        query = urlencode(
            {
                "dsn": ALIAS,
                "config_dir": self.wallet,
                "wallet_location": self.wallet,
                "wallet_password": self.secret("WALLET"),
            }
        )
        return f"oracle://{user}:{quote(password, safe='')}@/?{query}"

    def connect(self, user, password):
        import oracledb

        from hindsight_api.engine.db.oracle import _oracle_connect_params

        return oracledb.connect(**_oracle_connect_params(self.url(user, password)))


@contextmanager
def disposable_owner(container, *, candidate_plans: bool = False):
    """Each test file gets its own schema: their tables clash, and every bank reserves
    partitions of 8 MB per segment, which fills the 20 GB the image allows."""
    import oracledb

    owner, password = f"HS_TEST_{secrets.token_hex(5).upper()}", "Hs9" + secrets.token_hex(11)
    with container.connect("ADMIN", container.secret("ADMIN")) as admin:
        cursor = admin.cursor()
        if cursor.execute(IDENTITY).fetchone() != (None,):
            raise ValueError("Refusing a database with an OCI identity")
        cursor.execute(f'CREATE USER {owner} IDENTIFIED BY "{password}" DEFAULT TABLESPACE DATA')
    try:
        with container.connect("ADMIN", container.secret("ADMIN")) as admin:
            cursor = admin.cursor()
            cursor.execute(f"ALTER USER {owner} QUOTA UNLIMITED ON DATA")
            cursor.execute(f"GRANT {OWNER_PRIVILEGES} TO {owner}")
            cursor.execute(f"GRANT SELECT ON SYS.V_$VECTOR_INDEX TO {owner}")
            if candidate_plans:
                cursor.execute(f"GRANT READ ON SYS.V_$SESSION TO {owner}")
                cursor.execute(f"GRANT READ ON SYS.V_$SQL_PLAN TO {owner}")
        yield container.url(owner, password)
    finally:
        with container.connect("ADMIN", container.secret("ADMIN")) as admin:
            try:
                admin.cursor().execute(f"DROP USER {owner} CASCADE")
            except oracledb.DatabaseError as exc:
                warnings.warn(f"{owner} was not dropped: {exc.args[0].full_code}", stacklevel=2)


@pytest.fixture(scope="module")
def oracle_db_url(request):
    import oracledb

    from hindsight_api.migrations import run_migrations

    oracledb.defaults.fetch_lobs = False
    with disposable_owner(
        Container.from_env(), candidate_plans=request.path.name == "test_oracle_kb_candidate_plans.py"
    ) as url:
        if request.path.name not in UNMIGRATED:
            run_migrations(url)
        yield url


class PoolBridge:
    """The asyncpg pool calls tests make on ``memory._pool``, through the Oracle backend.

    Its connections translate PostgreSQL placeholders and types, as they do for the engine.
    """

    def __init__(self, backend):
        self._backend = backend

    def __getattr__(self, name):
        return getattr(self._backend.get_pool(), name)

    def acquire(self, **_):
        return self._backend.acquire()

    async def _call(self, method, query, *args):
        async with self._backend.acquire() as conn:
            return await getattr(conn, method)(query, *args)

    async def execute(self, query, *args):
        return await self._call("execute", query, *args)

    async def fetch(self, query, *args):
        return await self._call("fetch", query, *args)

    async def fetchrow(self, query, *args):
        return await self._call("fetchrow", query, *args)

    async def fetchval(self, query, *args):
        return await self._call("fetchval", query, *args)


@pytest_asyncio.fixture
async def oracle_memory(oracle_db_url, embeddings, cross_encoder, engine_query_analyzer):  # noqa: F811
    from hindsight_api import MemoryEngine
    from hindsight_api.engine.task_backend import SyncTaskBackend

    engine = MemoryEngine(
        db_url=oracle_db_url,
        memory_llm_provider="mock",
        memory_llm_api_key="",
        memory_llm_model="mock",
        embeddings=embeddings,
        cross_encoder=cross_encoder,
        query_analyzer=engine_query_analyzer,
        pool_min_size=1,
        pool_max_size=8,
        run_migrations=False,
        task_backend=SyncTaskBackend(),
    )
    await engine.initialize()
    yield engine
    await _teardown_memory_engine(engine)


@pytest.fixture
def memory(oracle_memory):
    oracle_memory._pool = PoolBridge(oracle_memory._backend)
    return oracle_memory


@pytest.fixture
def memory_no_llm_verify(memory):
    return memory


def signed_cases():
    suites = json.loads(Path(__file__).with_name("atp_cases.json").read_text(encoding="utf-8"))
    return {case for cases in suites.values() for case in cases}


def pytest_addoption(parser):
    parser.addoption("--general", action="store_true", help="Run the PostgreSQL engine tests on Oracle instead.")
    parser.addoption("--part", default="1/1", metavar="N/TOTAL", help="Run one part of the files, e.g. 2/4.")


def pytest_configure(config):
    # An xdist controller only spawns workers. Their conftest import must not see these settings.
    if getattr(config.option, "numprocesses", None) and not hasattr(config, "workerinput"):
        return
    os.environ.update(HINDSIGHT_API_DATABASE_BACKEND="oracle", HINDSIGHT_API_LLM_PROVIDER="mock")


def _files_of_part(items, part):
    """Split the files so that each part has about the same number of tests."""
    number, total = map(int, part.split("/"))
    loads = [0] * total
    chosen = set()
    for path, count in sorted(Counter(item.path for item in items).items(), key=lambda f: (-f[1], f[0])):
        lightest = loads.index(min(loads))
        loads[lightest] += count
        if lightest == number - 1:
            chosen.add(path)
    return chosen


def _known_failures():
    groups = json.loads(KNOWN_FAILURES.read_text(encoding="utf-8"))
    return {nodeid: reason for reason, nodeids in groups.items() for nodeid in nodeids}


def _is_general(item):
    fixtures = set(item.fixturenames)
    return "oracle_memory" in fixtures and not any(item.get_closest_marker(name) for name in NOT_GENERAL)


def _mark(item, known_reason):
    if known_reason.startswith("PostgreSQL only"):
        item.add_marker(pytest.mark.skip(reason=known_reason))
    elif known_reason:
        # Strict, so a test that starts passing has to leave the list. Any other error is a new failure.
        expected = KeyError if known_reason.startswith("Missing on Oracle") else AssertionError
        item.add_marker(pytest.mark.xfail(reason=known_reason, raises=expected, strict=True))
    if item.nodeid in NEEDS_REAL_LLM:
        item.add_marker(pytest.mark.skip(reason="needs a real LLM"))


def _selected(items, *, general, part):
    """The Oracle tests and every case of the signed acceptance, which has unmarked ones; or the general tests."""
    signed = signed_cases()

    def is_oracle(item):
        return item.get_closest_marker("oracle") or item.nodeid in signed

    kept = list(filter(_is_general if general else is_oracle, items))
    files = _files_of_part(kept, part)
    return [item for item in kept if item.path in files]


def pytest_collection_modifyitems(config, items):
    selected = _selected(items, general=config.getoption("--general"), part=config.getoption("--part"))
    chosen = set(selected)
    config.hook.pytest_deselected(items=[item for item in items if item not in chosen])
    items[:] = selected
    known = _known_failures()
    for item in items:
        _mark(item, known.get(item.nodeid, ""))
    close_sessions_after_async_tests(config, items)


def oracle_files():
    root = Path(__file__).parent
    marked = {f"tests/{p.name}" for p in root.glob("test_*.py") if "mark.oracle" in p.read_text(encoding="utf-8")}
    return sorted(marked | {case.split("::")[0] for case in signed_cases()})


def main(arguments):
    os.environ.update(HINDSIGHT_API_WORKER_ENABLED="false", PYTHON_DOTENV_DISABLED="1")
    # --noconftest: the ordinary conftest rejects Oracle runs by design.
    options = ["--noconftest", "-o", "addopts=", "-p", "tests.oracle_container", "--timeout=300"]
    # Options only: run every Oracle file. Naming a test narrows the run.
    named = any("tests/" in argument for argument in arguments)
    files = [] if named else ["tests"] if "--general" in arguments else oracle_files()
    return pytest.main([*options, *arguments, *files])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
