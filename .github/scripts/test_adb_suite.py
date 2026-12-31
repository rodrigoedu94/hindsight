import io
import json
import os
import sys
import tempfile
import unittest
import warnings
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import adb_suite

SHA = "a" * 40
OWNER = "HS_TEST_0123456789"
URL = f"oracle://{OWNER}:owner-secret@/?wallet_password=wallet-secret"
FIRST = "tests/test_oracle.py::test_one"
SECOND = "tests/test_oracle.py::test_two[param]"
SCENARIOS = ("migration", "rollback")


@dataclass
class Outcome:
    status: int
    report: adb_suite.Report
    output: str


class SuiteTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.result = Path(directory) / "results.json"
        self.events = [f"ATP PASS {case} 0.01s" for case in (FIRST, SECOND)]
        self.exit_code = 0
        self.suite_run = Mock(side_effect=self.emit_suite)
        self.canary_run = Mock(side_effect=self.pass_canary)
        self.leftover = None
        self.drop_warning = False
        self.admin_calls = []
        self.clear_cache = Mock()
        self.container = Mock(connect=self.connect_admin)
        modules = {
            "tests.oracle_container": SimpleNamespace(
                Container=SimpleNamespace(from_env=self.open_container), disposable_owner=self.disposable_owner
            ),
            "tests.oracle_atp_sessions": SimpleNamespace(required_cases=lambda _: (FIRST, SECOND), run=self.suite_run),
            "hindsight_api.config": SimpleNamespace(clear_config_cache=self.clear_cache),
            "adb_canary": SimpleNamespace(SCENARIOS=SCENARIOS, run=self.canary_run),
        }
        self.enterContext(patch.dict(sys.modules, modules))

    def open_container(self):
        self.assertEqual(os.environ.get("PYTHON_DOTENV_DISABLED"), "1")
        self.assertNotIn("HINDSIGHT_API_DATABASE_BACKEND", os.environ)
        return self.container

    @contextmanager
    def connect_admin(self, user, password):
        self.assertEqual(user, "ADMIN")
        yield SimpleNamespace(cursor=lambda: SimpleNamespace(execute=self.select_owner))

    def select_owner(self, sql, **binds):
        if sql.startswith("GRANT READ ON SYS.V_$PDBS"):
            self.assertEqual(sql, f"GRANT READ ON SYS.V_$PDBS TO {OWNER}")
            return None
        self.admin_calls.append(binds)
        answer = self.leftover if "OR user_id" in sql else (42,)
        return SimpleNamespace(fetchone=lambda: answer)

    @contextmanager
    def disposable_owner(self, container):
        self.assertIs(container, self.container)
        yield URL
        if self.drop_warning:
            warnings.warn(f"{OWNER} was not dropped: ORA-01940", stacklevel=2)

    def emit_suite(self, url, owner, emit, suite):
        self.clear_cache.assert_called_once()
        self.clear_cache.reset_mock()
        self.assertEqual((url, owner, suite), (URL, OWNER, "sessions"))
        self.assertEqual(os.environ["HINDSIGHT_API_DATABASE_URL"], URL)
        self.assertEqual(os.environ["HINDSIGHT_API_DATABASE_BACKEND"], "oracle")
        self.assertEqual(os.environ["HINDSIGHT_API_LLM_PROVIDER"], "mock")
        self.assertEqual(os.environ["HINDSIGHT_API_RETAIN_LLM_PROVIDER"], "mock")
        self.assertEqual(os.environ["HINDSIGHT_API_WORKER_ENABLED"], "false")
        self.assertEqual(os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"], "1")
        self.assertEqual(os.environ["PYTEST_PLUGINS"], "adb_suite")
        print(URL)
        for event in self.events:
            emit(event)
        return self.exit_code

    @staticmethod
    def pass_canary(url, owner, emit):
        for scenario in SCENARIOS:
            emit(scenario)

    def invoke(self, suite="sessions"):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, {"ADB_SHA": SHA, "ADB_RESULT": str(self.result)}, clear=True),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            status = adb_suite.main([suite])
        self.assertEqual(stdout.getvalue(), "")
        report = adb_suite.Report(**json.loads(self.result.read_text()))
        self.assertEqual((report.sha, report.suite, report.kind), (SHA, suite, "adb-free"))
        self.assertEqual(status == 0, report.complete)
        self.assertNotIn("secret", stderr.getvalue())
        return Outcome(status, report, stderr.getvalue())

    def test_records_complete_suite_and_checks_removal_by_name_and_id(self):
        result = self.invoke()
        self.assertEqual(result.status, 0)
        self.assertEqual(result.output, "")
        self.assertEqual(result.report.results, {FIRST: "passed", SECOND: "passed"})
        self.assertEqual(self.admin_calls, [{"name": OWNER}, {"name": OWNER, "id": 42}])

    def test_nonzero_result_blocks_complete_and_teardown_failure_overrides_pass(self):
        self.exit_code = 1
        result = self.invoke()
        self.assertFalse(result.report.complete)
        self.assertEqual(result.report.results, {FIRST: "passed", SECOND: "passed"})
        self.events.append(f"ATP FAIL {SECOND} teardown")
        result = self.invoke()
        self.assertFalse(result.report.complete)
        self.assertEqual(result.report.results, {FIRST: "passed", SECOND: "failed"})

    def test_skips_and_missing_cases_leave_incomplete_results(self):
        self.events.pop()
        self.exit_code = 1
        result = self.invoke()
        self.assertFalse(result.report.complete)
        self.assertEqual(result.report.results, {FIRST: "passed"})

    def test_unrecognized_and_duplicate_events_fail_coverage(self):
        for invalid in (FIRST, URL):
            self.events.append(f"ATP PASS {invalid} 0.01s")
            result = self.invoke()
            self.events.pop()
            self.assertFalse(result.report.complete)
            self.assertEqual(result.report.results, {FIRST: "passed", SECOND: "passed"})

    def test_failure_does_not_hide_the_next_case(self):
        options = SimpleNamespace(maxfail=1)
        adb_suite.pytest_configure(SimpleNamespace(option=options))
        self.assertEqual(options.maxfail, 0)
        self.events[0] = f"ATP FAIL {FIRST} call"
        self.exit_code = 1
        result = self.invoke()
        self.assertFalse(result.report.complete)
        self.assertEqual(result.report.results, {FIRST: "failed", SECOND: "passed"})

    def test_owner_cleanup_failure_blocks_a_passing_suite(self):
        self.leftover = (1,)
        result = self.invoke()
        self.assertFalse(result.report.complete)
        self.assertEqual(result.report.results, {FIRST: "passed", SECOND: "passed"})
        self.assertIn("ADB Free owner removal verification failed", result.output)

    def test_suite_and_drop_errors_report_only_safe_codes(self):
        self.suite_run.side_effect = RuntimeError(f"DPY-4011 with {URL}")
        self.drop_warning = True
        result = self.invoke()
        self.assertFalse(result.report.complete)
        self.assertEqual(result.report.results, {})
        self.assertIn("ADB Free suite failed (DPY-4011)", result.output)
        self.assertIn("ADB Free owner cleanup failed (ORA-01940)", result.output)
        self.assertNotIn(OWNER, result.output)
        self.assertEqual(len(self.admin_calls), 2)

    def test_canary_records_the_declared_scenarios(self):
        result = self.invoke("canary")
        self.assertTrue(result.report.complete)
        self.assertEqual(result.report.results, {"migration": "passed", "rollback": "passed"})
        self.suite_run.assert_not_called()

    def test_canary_requires_every_callback(self):
        self.canary_run.side_effect = lambda url, owner, emit: emit("migration")
        result = self.invoke("canary")
        self.assertFalse(result.report.complete)
        self.assertEqual(result.report.results, {"migration": "passed"})
