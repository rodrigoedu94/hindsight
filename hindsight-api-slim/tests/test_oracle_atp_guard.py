"""The mandatory Autonomous path must stop before importing the application or calling pytest."""

import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests import e2e_oracle_smoke as smoke
from tests import oracle_atp

_USER = "HS_TEST_133_AB01234567"
_SERVICE = "example_sandbox_tp.adb.example.test"
_OCID = "ocid1.autonomousdatabase.oc1.testregion." + "a" * 60
_URL = f"oracle://{_USER}:synthetic@adb.example.test:1521/{_SERVICE}"
_IDENTITY = (
    "OLTP",
    _SERVICE,
    _OCID,
    _USER,
    _USER,
    123,
    0,
    0,
    0,
    "FALSE",
    None,
    "Oracle AI Database 26ai Enterprise Edition",
    "23.26.4.1.0",
)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith(("HINDSIGHT_", "ORACLE_TEST_", "PYTEST_")):
            monkeypatch.delenv(key)
    policy = tmp_path / "test.json"
    policy.write_text(json.dumps({"ocid": _OCID, "service": _SERVICE, "host": "adb.example.test"}))
    monkeypatch.setattr(oracle_atp, "_ALLOWLIST", policy)
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", _URL)
    monkeypatch.setenv("HINDSIGHT_ATP_TEST_USER_ID", "123")
    monkeypatch.setattr(sys, "argv", ["e2e_oracle_smoke.py", "--require-atp"])
    driver = MagicMock()
    driver.ConnectParams.return_value.get_connect_string.return_value = "(protocol=tcps)"
    cursor = driver.connect.return_value.__enter__.return_value.cursor.return_value
    cursor.execute.return_value.fetchall.return_value = [_IDENTITY]
    monkeypatch.setitem(sys.modules, "oracledb", driver)
    return driver


@pytest.fixture
def no_launch(monkeypatch):
    forbidden = MagicMock(side_effect=AssertionError("unexpected launch"))

    monkeypatch.setattr("hindsight_api.pg0.EmbeddedPostgres.__init__", forbidden)
    monkeypatch.setattr("hindsight_api.engine.memory_engine.MemoryEngine.__init__", forbidden)
    monkeypatch.setattr("hindsight_api.migrations.run_migrations", forbidden)
    monkeypatch.setattr(pytest, "main", forbidden)
    yield
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "pg0",
        "pg0://local",
        "postgresql://db/test",
        "oracle-fake://db",
        "oracle://",
        _URL + "?dsn=another",
        _URL.replace(_USER, "ADMIN"),
        _URL.replace("adb.example.test:1521", "localhost:1521"),
    ],
)
def test_bad_target_fails_before_connect(value, isolated, no_launch, monkeypatch):
    if value is None:
        monkeypatch.delenv("HINDSIGHT_API_DATABASE_URL")
    else:
        monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", value)
    assert smoke.main() != 0
    isolated.connect.assert_not_called()


@pytest.mark.parametrize(
    "key",
    [
        "HINDSIGHT_ATP_TEST_OCID",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "ORACLE_TEST_DSN",
        "HINDSIGHT_API_MIGRATION_DATABASE_URL",
        "HINDSIGHT_API_READ_DATABASE_URL",
        "HINDSIGHT_API_DATABASE_SCHEMA",
        "HINDSIGHT_API_DATABASE_BACKEND",
        "ORACLE_TEST_SCHEMA_ADMIN_DSN",
    ],
)
def test_conflicting_configuration_cannot_redirect_the_gate(key, isolated, no_launch, monkeypatch):
    monkeypatch.setenv(key, "pg0")
    assert smoke.main() != 0
    isolated.connect.assert_not_called()


@pytest.mark.parametrize(
    "index,value",
    [
        (0, None),
        (0, "DWCS"),
        (1, "FREEPDB1"),
        (2, None),
        (2, _OCID + "b"),
        (3, "ADMIN"),
        (4, "OTHER"),
        (5, 999),
        (6, 1),
        (7, 1),
        (8, 1),
        (9, "TRUE"),
        (10, "PROXY"),
        (11, None),
        (12, None),
    ],
)
def test_untrusted_sql_identity_is_read_only(index, value, isolated, no_launch):
    row = list(_IDENTITY)
    row[index] = value
    cursor = isolated.connect.return_value.__enter__.return_value.cursor.return_value
    cursor.execute.return_value.fetchall.return_value = [tuple(row)]
    assert smoke.main() != 0
    statements = [args[0].strip().upper() for args, _ in cursor.execute.call_args_list]
    assert len(statements) == 2
    assert statements[0] == "SET TRANSACTION READ ONLY"
    assert statements[1].startswith("SELECT ") and "CLOUD_IDENTITY" in statements[1]


def test_failed_connection_is_fatal_and_redacted(isolated, no_launch, capsys):
    isolated.connect.side_effect = RuntimeError(_URL)
    assert smoke.main() != 0
    isolated.connect.assert_called_once()
    out, err = capsys.readouterr()
    assert "synthetic" not in out + err


def test_raw_pytest_cannot_start_the_ordinary_fixtures_in_atp_mode():
    root = Path(__file__).resolve().parents[1]
    program = """
import sys, pytest
class Sentinel:
    def find_spec(self, name, *args):
        if name.startswith("hindsight_api"):
            raise AssertionError("application imported before ATP refusal")
sys.meta_path.insert(0, Sentinel())
raise SystemExit(pytest.main(["-o", "addopts=", "-p", "no:cacheprovider", "tests/test_oracle_session_replay.py"]))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", program],
        cwd=root,
        env={"HINDSIGHT_TEST_REQUIRE_ATP": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert "ATP" in result.stderr and "application imported" not in result.stderr


def test_no_test_allowlist_fails_before_connect(isolated, no_launch):
    oracle_atp._ALLOWLIST.unlink()
    assert smoke.main() != 0
    isolated.connect.assert_not_called()


def test_preflight_and_suite_use_the_same_tcps_descriptor(isolated, monkeypatch):
    from hindsight_api.engine.db.oracle import _oracle_connect_params

    url, owner = oracle_atp.preflight()
    assert owner == _USER
    params = isolated.ConnectParams.call_args.kwargs
    assert params["protocol"] == "tcps" and params["ssl_server_dn_match"]
    assert params["service_name"] == _SERVICE
    assert _oracle_connect_params(url) == isolated.connect.call_args.kwargs


def test_migration_exception_is_sanitized(isolated, monkeypatch, capsys):
    def bad_migration(url, owner, emit, suite):
        print(_URL, file=sys.stderr)
        raise RuntimeError("ORA-01017 " + url)

    monkeypatch.setitem(sys.modules, "tests.oracle_atp_sessions", SimpleNamespace(run=bad_migration))
    # The CLI owns a fresh process, so undo the test's environment changes here.
    monkeypatch.setattr(oracle_atp.os, "environ", dict(os.environ))
    assert smoke.main() != 0
    out, err = capsys.readouterr()
    assert "ORA-01017" in err and "RuntimeError" in err
    assert all(word not in out + err for word in ("synthetic", _USER, _SERVICE, "oracle://"))


@pytest.mark.parametrize("outcome", ["empty", "skip", "xfail", "deselected", "incomplete", "passed"])
def test_required_suite_rejects_incomplete_results(outcome, isolated):
    from tests.oracle_atp_sessions import AutonomousSuite, required_cases

    cases = required_cases("sessions")
    suite = AutonomousSuite(_URL, lambda _: None, cases)
    suite.collected = set(cases)
    if outcome != "empty":
        suite.passed.update(suite.collected)
    if outcome == "incomplete":
        suite.collected.remove(suite.passed.pop())
    if outcome == "deselected":
        suite.pytest_deselected(["filtered"])
    if outcome == "skip":
        suite.pytest_runtest_logreport(SimpleNamespace(skipped=True))
    if outcome == "xfail":
        suite.pytest_runtest_logreport(SimpleNamespace(skipped=False, wasxfail=True))
    assert suite.complete() == (outcome == "passed")


@pytest.mark.parametrize("args", [[], ["--local"], ["--require-atp", "--suite", "other"]])
def test_cli_never_falls_back(args, isolated, no_launch, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["e2e_oracle_smoke.py", *args])
    assert smoke.main() == 2
    isolated.connect.assert_not_called()


@pytest.mark.parametrize(
    "key,value",
    [
        ("HINDSIGHT_ATP_TEST_USER_ID", "123"),
        ("HINDSIGHT_TEST_REQUIRE_ATP", "1"),
        ("HINDSIGHT_API_DATABASE_BACKEND", "oracle"),
        ("HINDSIGHT_API_DATABASE_URL", _URL),
        ("HINDSIGHT_API_MIGRATION_DATABASE_URL", _URL),
        ("ORACLE_TEST_DSN", "example.invalid:1521/example"),
        ("ORACLE_TEST_SCHEMA_ADMIN_DSN", _URL),
    ],
)
def test_dotenv_cannot_route_raw_pytest_to_oracle(tmp_path, key, value):
    # Reproduce the checkout layout with an actual workspace .env and an
    # explicit PG URL that previously lost to load_dotenv(override=True).
    tests = tmp_path / "api" / "tests"
    tests.mkdir(parents=True)
    for script in ("__init__.py", "oracle_atp.py", "conftest.py"):
        copyfile(Path(__file__).with_name(script), tests / script)
    (tmp_path / ".env").write_text(f"{key}={value}\n")
    (tests / "test_sentinel.py").write_text('raise AssertionError("collected tests")')
    result = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "tests/test_sentinel.py"],
        cwd=tests.parent,
        env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "HINDSIGHT_API_DATABASE_URL": "pg0://explicit"},
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert "ATP requires" in result.stderr
    assert "collected tests" not in result.stdout + result.stderr
    assert "synthetic" not in result.stderr


def test_unexpected_or_duplicate_case_cannot_replace_required_case(isolated):
    from tests.oracle_atp_sessions import AutonomousSuite

    suite = AutonomousSuite(_URL, lambda _: None, ["one", "two"])
    for items in ([], ["one", "other"], ["one", "two", "one"]):
        with pytest.raises(pytest.UsageError):
            suite.pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid=i) for i in items]))
