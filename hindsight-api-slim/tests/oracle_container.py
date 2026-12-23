"""Run the Oracle tests on a disposable Autonomous container (oracle/adb-free).

    ADB_FREE_STATE=<dir> python -m tests.oracle_container [pytest arguments]

ADB_FREE_STATE holds ``tls_wallet/`` and the ``ADMIN`` and ``WALLET`` password files of the
container. Only a loopback database without an OCI identity is accepted, so a cloud database
is refused even when its wallet is supplied. The signed acceptance stays in tests.oracle_atp.
"""

import os
import re
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlencode

import pytest
import pytest_asyncio

# The ordinary conftest refuses Oracle settings, so it is imported before any is set.
from tests.conftest import (  # noqa: F401  # fixtures re-exported to pytest
    _reset_config_cache,
    _teardown_memory_engine,
    cross_encoder,
    embeddings,
    engine_query_analyzer,
    query_analyzer,
    request_context,
)

ALIAS = "myatp_tp"
LOOPBACK = {"localhost", "127.0.0.1"}
OWNER_PRIVILEGES = (
    "CREATE SESSION, CREATE TABLE, CREATE SEQUENCE, CREATE VIEW, CREATE PROCEDURE, "
    "CREATE TRIGGER, CREATE TYPE, CREATE PROPERTY GRAPH, CTXAPP"
)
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


def create_owner(container):
    owner, password = f"HS_TEST_{secrets.token_hex(5).upper()}", "Hs9" + secrets.token_hex(11)
    with container.connect("ADMIN", container.secret("ADMIN")) as admin:
        cursor = admin.cursor()
        if cursor.execute(IDENTITY).fetchone() != (None,):
            raise ValueError("Refusing a database with an OCI identity")
        cursor.execute(f'CREATE USER {owner} IDENTIFIED BY "{password}" DEFAULT TABLESPACE DATA QUOTA 4G ON DATA')
        cursor.execute(f"GRANT {OWNER_PRIVILEGES} TO {owner}")
    return container.url(owner, password)


@pytest.fixture(scope="session")
def oracle_db_url():
    import oracledb
    from hindsight_api.migrations import run_migrations

    oracledb.defaults.fetch_lobs = False
    url = create_owner(Container.from_env())
    run_migrations(url)
    return url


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
    return oracle_memory


def oracle_files():
    root = Path(__file__).parent
    return sorted(str(p) for p in root.glob("test_*.py") if "mark.oracle" in p.read_text(encoding="utf-8"))


def main(arguments):
    os.environ.update(
        HINDSIGHT_API_DATABASE_BACKEND="oracle",
        HINDSIGHT_API_LLM_PROVIDER="mock",
        HINDSIGHT_API_WORKER_ENABLED="false",
        PYTHON_DOTENV_DISABLED="1",
    )
    # --noconftest: the ordinary conftest rejects Oracle runs by design.
    options = ["--noconftest", "-o", "addopts=", "-p", "tests.oracle_container", "-m", "oracle", "--timeout=300"]
    return pytest.main([*options, *(arguments or oracle_files())])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
