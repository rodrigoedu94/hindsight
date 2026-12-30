"""Run one ATP case group or canary against a disposable Autonomous container."""

import json
import logging
import os
import re
import sys
import warnings
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TextIO
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from tests.oracle_container import Container

SUITES = ("sessions", "backend", "indexes", "storage", "smoke", "canary")


@dataclass(frozen=True)
class Configuration:
    suite: str
    sha: str
    path: Path


@dataclass(frozen=True)
class Report:
    sha: str
    suite: str
    results: dict[str, str]
    complete: bool
    kind: str


class CaseResults:
    def __init__(self, expected: Sequence[str], results: dict[str, str]) -> None:
        self.expected = set(expected)
        if not self.expected or len(self.expected) != len(expected):
            raise ValueError("Expected cases must be unique and nonempty")
        self.results = results
        self.invalid = False

    def pass_case(self, name: str) -> None:
        if name not in self.expected or name in self.results:
            self.invalid = True
            return
        self.results[name] = "passed"

    def atp_event(self, line: str) -> None:
        match = re.fullmatch(r"ATP (?:PASS (.+) [0-9]+\.[0-9]{2}s|FAIL (.+) (?:setup|call|teardown))", line)
        if not match:
            self.invalid |= line.startswith(("ATP PASS ", "ATP FAIL "))
            return
        passed, failed = match.groups()
        if passed:
            self.pass_case(passed)
        elif failed in self.expected:
            self.results[failed] = "failed"
        else:
            self.invalid = True

    def passed_all(self) -> bool:
        return not self.invalid and self.results == dict.fromkeys(self.expected, "passed")


def _run_cases(suite: str, url: str, owner: str, results: dict[str, str]) -> bool:
    os.environ.update(
        HINDSIGHT_API_DATABASE_URL=url,
        HINDSIGHT_API_DATABASE_BACKEND="oracle",
        HINDSIGHT_API_LLM_PROVIDER="mock",
        HINDSIGHT_API_RETAIN_LLM_PROVIDER="mock",
        HINDSIGHT_API_WORKER_ENABLED="false",
        PYTHON_DOTENV_DISABLED="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    from hindsight_api.config import clear_config_cache

    clear_config_cache()
    if suite == "canary":
        from adb_canary import SCENARIOS, run

        cases = CaseResults(SCENARIOS, results)
        return run(url, owner, cases.pass_case) is None and cases.passed_all()

    from tests.oracle_atp_sessions import required_cases, run

    cases = CaseResults(required_cases(suite), results)
    return run(url, owner, cases.atp_event, suite) == 0 and cases.passed_all()


def _disposable_name(url: str) -> str:
    name = urlsplit(url).username or ""
    if not re.fullmatch(r"HS_TEST_[A-F0-9]{10}", name):
        raise ValueError("Unknown disposable schema")
    return name


def _prepare_owner(container: "Container", owner: str, suite: str) -> int:
    with container.connect("ADMIN", container.secret("ADMIN")) as admin:
        (user_id,) = (
            admin.cursor().execute("SELECT user_id FROM dba_users WHERE username = :name", name=owner).fetchone()
        )
        if suite == "canary":
            admin.cursor().execute(f"GRANT READ ON SYS.V_$PDBS TO {owner}")
        return user_id


def _verify_removed(container: "Container", owner: str, user_id: int | None) -> None:
    with container.connect("ADMIN", container.secret("ADMIN")) as admin:
        remaining = (
            admin.cursor()
            .execute("SELECT 1 FROM dba_users WHERE username = :name OR user_id = :id", name=owner, id=user_id)
            .fetchone()
        )
        if remaining is not None:
            raise RuntimeError("Disposable owner remains")


def _report(phase: str, error: BaseException, output: TextIO) -> None:
    code = re.search(r"\b(?:ORA|DPY|DPI)-[0-9]{4,5}\b", str(error))
    suffix = f" ({code[0]})" if code else ""
    print(f"ADB Free {phase} failed{suffix}", file=output, flush=True)


def _run_disposable(suite: str, results: dict[str, str], output: TextIO) -> bool:
    # Import the container helper before setting the Oracle environment. Its conftest refuses Oracle settings.
    from tests.oracle_container import Container, disposable_owner

    container = Container.from_env()
    owner = user_id = None
    complete = False
    phase = "provisioning"
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r"HS_TEST_[A-F0-9]+ was not dropped: ")
            with disposable_owner(container) as url:
                owner = _disposable_name(url)
                try:
                    user_id = _prepare_owner(container, owner, suite)
                    complete = _run_cases(suite, url, owner, results)
                except BaseException as error:
                    _report("suite", error, output)
                phase = "owner cleanup"
    except BaseException as error:
        _report(phase, error, output)
        complete = False

    if owner is not None:
        try:
            _verify_removed(container, owner, user_id)
        except BaseException as error:
            _report("owner removal verification", error, output)
            complete = False
    return complete


def _check_test_environment() -> None:
    if not __debug__:
        raise ValueError("Expected enabled assertions")
    if any(key.startswith(("HINDSIGHT_API_", "HINDSIGHT_ATP_", "ORACLE_TEST_")) for key in os.environ):
        raise ValueError("Unexpected API or Oracle test settings")
    if {"PYTEST_ADDOPTS", "PYTEST_PLUGINS"}.intersection(os.environ):
        raise ValueError("Unexpected pytest settings")


def _configuration(arguments: Sequence[str]) -> Configuration:
    if len(arguments) != 1 or arguments[0] not in SUITES:
        raise ValueError("Expected one suite")
    sha = os.environ.get("ADB_SHA", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Expected a complete commit SHA")
    result_path = Path(os.environ.get("ADB_RESULT", ""))
    if not result_path.is_absolute():
        raise ValueError("Expected an absolute result path")
    _check_test_environment()
    return Configuration(arguments[0], sha, result_path)


def _run_quietly(suite: str, results: dict[str, str], output: TextIO) -> bool:
    previous = logging.root.manager.disable
    try:
        os.environ.update(PYTHON_DOTENV_DISABLED="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink), redirect_stderr(sink):
            return _run_disposable(suite, results, output)
    except BaseException as error:
        _report("bootstrap", error, output)
        return False
    finally:
        logging.disable(previous)


def main(arguments: Sequence[str]) -> int:
    try:
        config = _configuration(arguments)
    except ValueError:
        print("Invalid ADB Free runner configuration", file=sys.stderr)
        return 2
    output = sys.stderr
    results: dict[str, str] = {}
    complete = _run_quietly(config.suite, results, output)

    result = Report(config.sha, config.suite, results, complete, "adb-free")
    try:
        config.path.write_text(json.dumps(asdict(result), sort_keys=True) + "\n", encoding="utf-8")
    except OSError:
        print("ADB Free result could not be written", file=output)
        return 2
    if not complete:
        print("ADB Free suite incomplete", file=output)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
