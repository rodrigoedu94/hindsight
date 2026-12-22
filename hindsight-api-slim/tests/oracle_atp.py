"""Preflight for one disposable Autonomous Transaction Processing test schema.

Keep this module independent of pytest, dotenv and the application. The allowlist
is supplied by the provisioner, separately from the unprivileged connection URL.
"""

import json
import logging
import os
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

SUITES = ("sessions", "backend", "indexes", "storage", "smoke")

# Mounted read-only by the trusted provisioner, outside both the checkout and the URL's environment.
_ALLOWLIST = Path("/run/secrets/hindsight-atp-test.json")
_IDENTITY = """SELECT SYS_CONTEXT('USERENV','CLOUD_SERVICE'), SYS_CONTEXT('USERENV','SERVICE_NAME'),
    JSON_VALUE(p.cloud_identity, '$.DATABASE_OCID'), SYS_CONTEXT('USERENV','SESSION_USER'),
    SYS_CONTEXT('USERENV','CURRENT_SCHEMA'), u.user_id,
    (SELECT COUNT(*) FROM sys.user_objects),
    (SELECT COUNT(*) FROM sys.session_roles WHERE role <> 'CTXAPP'),
    (SELECT COUNT(*) FROM sys.session_privs WHERE privilege NOT IN
        ('CREATE SESSION','CREATE TABLE','CREATE SEQUENCE','CREATE VIEW','CREATE PROCEDURE',
         'CREATE TRIGGER','CREATE TYPE','CREATE PROPERTY GRAPH')),
    SYS_CONTEXT('USERENV','ISDBA'), SYS_CONTEXT('USERENV','PROXY_USER'),
    v.product, v.version_full
    FROM sys.v_$pdbs p CROSS JOIN sys.user_users u CROSS JOIN sys.product_component_version v
    WHERE p.con_id=TO_NUMBER(SYS_CONTEXT('USERENV','CON_ID')) AND UPPER(v.product) LIKE 'ORACLE% DATABASE%'"""


def _oracle_setting(key, value):
    if key == "HINDSIGHT_TEST_REQUIRE_ATP" or key.startswith("HINDSIGHT_ATP_"):
        return True
    if key.startswith("ORACLE_TEST_"):
        return bool(value)
    if not key.startswith("HINDSIGHT_API_"):
        return False
    connection = key.endswith(("DATABASE_URL", "DATABASE_BACKEND"))
    return connection and (value or "").strip().lower().startswith("oracle")


def requested(env=None) -> bool:
    source = os.environ if env is None else env
    return any(_oracle_setting(key, value) for key, value in source.items())


def _required(value, pattern):
    if not re.fullmatch(pattern, value):
        raise ValueError("Invalid ATP test configuration")
    return value


@dataclass(frozen=True)
class AtpTarget:
    ocid: str
    host: str
    service: str
    user_id: int

    @classmethod
    def load(cls):
        policy = json.loads(_ALLOWLIST.read_text(encoding="utf-8"))
        return cls(
            _required(policy["ocid"].lower(), r"ocid1\.autonomousdatabase\.[a-z0-9-]+\.[a-z0-9-]+\.[a-z0-9]+"),
            _required(policy["host"].lower(), r"[a-z0-9.-]+\.[a-z]+"),
            _required(policy["service"].lower(), r"[a-z0-9_.-]+_tp\.[a-z0-9.-]+"),
            int(_required(os.environ["HINDSIGHT_ATP_TEST_USER_ID"], r"[1-9][0-9]*")),
        )

    def credentials(self):
        url = urlsplit(os.environ["HINDSIGHT_API_DATABASE_URL"])
        _required(url.scheme, r"oracle(?:\+oracledb)?")
        endpoint = (url.hostname, url.port, url.path.lower(), url.query, url.fragment)
        if endpoint != (self.host, 1521, "/" + self.service, "", ""):
            raise ValueError("Endpoint outside the test allowlist")
        owner = _required(url.username or "", r"HS_TEST_[A-Z0-9_]+_[A-F0-9]{10}")
        if not url.password:
            raise ValueError("Missing disposable owner password")
        return owner, unquote(url.password, errors="strict")


def _check_environment():
    if not __debug__:
        raise ValueError("ATP requires assertions enabled")
    _required(os.environ.get("HINDSIGHT_API_DATABASE_BACKEND", "oracle"), "oracle")
    allowed = {"HINDSIGHT_API_DATABASE_BACKEND", "HINDSIGHT_API_DATABASE_URL", "HINDSIGHT_ATP_TEST_USER_ID"}
    if any(k.startswith(("HINDSIGHT_API_", "HINDSIGHT_ATP_", "ORACLE_TEST_")) for k in os.environ.keys() - allowed):
        raise ValueError("Unexpected test or API settings")
    if {"PYTEST_ADDOPTS", "PYTEST_PLUGINS"}.intersection(os.environ):
        raise ValueError("External pytest overrides are not allowed")


def _verify(conn, target, owner):
    conn.call_timeout = 15000
    cursor = conn.cursor()
    cursor.execute("SET TRANSACTION READ ONLY")
    (row,) = cursor.execute(_IDENTITY).fetchall()
    cloud, service, ocid, login, schema, user_id, objects, roles, privileges, is_dba, proxy, product, version = row
    if (cloud, service.lower(), ocid.lower()) != ("OLTP", target.service, target.ocid):
        raise ValueError("Unverified ATP database")
    session = (login, schema, user_id, objects, roles, privileges, is_dba, proxy)
    if session != (owner, owner, target.user_id, 0, 0, 0, "FALSE", None):
        raise ValueError("Expected an empty, unprivileged test schema")
    if not all((product, version)):
        raise ValueError("Missing database version")
    print(
        f"Oracle Autonomous ATP | {product.strip()} {version} | OCI identity and disposable schema verified", flush=True
    )


def preflight():
    _check_environment()
    target = AtpTarget.load()
    owner, password = target.credentials()
    import oracledb

    dsn = oracledb.ConnectParams(
        host=target.host,
        port=1521,
        service_name=target.service,
        protocol="tcps",
        ssl_server_dn_match=True,
        retry_count=0,
        tcp_connect_timeout=10,
    ).get_connect_string()
    with oracledb.connect(user=owner, password=password, dsn=dsn) as conn:
        _verify(conn, target, owner)
    url = f"oracle://{owner}:{quote(password, safe='')}@/?dsn={quote(dsn, safe='')}"
    return url, owner


def _run(url, owner, emit, suite):
    os.environ.update(
        HINDSIGHT_API_DATABASE_URL=url,
        HINDSIGHT_API_DATABASE_BACKEND="oracle",
        HINDSIGHT_API_LLM_PROVIDER="mock",
        HINDSIGHT_API_RETAIN_LLM_PROVIDER="mock",
        HINDSIGHT_API_WORKER_ENABLED="false",
        PYTHON_DOTENV_DISABLED="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    from tests.oracle_atp_sessions import run

    return run(url, owner, emit, suite)


def main(suite="sessions"):
    previous = logging.root.manager.disable
    phase = "preflight"
    output = sys.stdout

    def emit(line):
        print(line, file=output, flush=True)

    try:
        if suite not in SUITES:
            raise ValueError("Unknown ATP suite")
        url, owner = preflight()
        phase = "migration/suite"
        # Neither driver/SQLAlchemy exceptions nor test capture are safe to publish.
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            return _run(url, owner, emit, suite)
    except BaseException as exc:
        code = re.search(r"\b(?:ORA|DPY|DPI)-[0-9]{4,5}\b", str(exc))
        print(f"ATP {phase} failed ({type(exc).__name__}) {code[0] if code else ''}", file=sys.stderr)
        return 2
    finally:
        logging.disable(previous)
