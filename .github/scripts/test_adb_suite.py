import io
import json
import os
import sys
import tempfile
import unittest
import warnings
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import adb_suite

SHA = "a" * 40
OWNER = "HS_TEST_0123456789"
URL = f"oracle://{OWNER}:owner-secret@/?wallet_password=wallet-secret"
FIRST = "tests/test_oracle.py::test_one"
SECOND = "tests/test_oracle.py::test_two[param]"
SCENARIOS = ("migration", "rollback")


class SuiteTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.result = Path(directory) / "results.json"
        self.expected = (FIRST, SECOND)
        self.suite_run = Mock(side_effect=self.pass_suite)
        self.canary_run = Mock(side_effect=self.pass_canary)
        self.leftover = None
        self.drop_warning = False
        self.admin_calls = []
        self.clear_cache = Mock()
        self.container = Mock()
        self.container.connect.side_effect = self.connect_admin
        self.container_class = Mock()
        self.container_class.from_env.side_effect = self.open_container
        tests = ModuleType("tests")
        tests.__path__ = []
        application = ModuleType("hindsight_api")
        application.__path__ = []
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "tests": tests,
                    "tests.oracle_container": SimpleNamespace(
                        Container=self.container_class, disposable_owner=self.disposable_owner
                    ),
                    "tests.oracle_atp_sessions": SimpleNamespace(
                        required_cases=lambda suite: self.expected, run=self.suite_run
                    ),
                    "hindsight_api": application,
                    "hindsight_api.config": SimpleNamespace(clear_config_cache=self.clear_cache),
                    "adb_canary": SimpleNamespace(SCENARIOS=SCENARIOS, run=self.canary_run),
                },
            )
        )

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

    @staticmethod
    def pass_suite(url, owner, emit, suite):
        emit(f"ATP PASS {FIRST} 0.01s")
        emit(f"ATP PASS {SECOND} 0.02s")
        return 0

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
        return status, json.loads(self.result.read_text()), stderr.getvalue()

    def test_records_complete_suite_and_checks_removal_by_name_and_id(self):
        def run(url, owner, emit, suite):
            self.clear_cache.assert_called_once()
            self.assertEqual(os.environ["HINDSIGHT_API_DATABASE_URL"], URL)
            self.assertEqual(os.environ["HINDSIGHT_API_DATABASE_BACKEND"], "oracle")
            self.assertEqual(os.environ["HINDSIGHT_API_LLM_PROVIDER"], "mock")
            self.assertEqual(os.environ["HINDSIGHT_API_RETAIN_LLM_PROVIDER"], "mock")
            self.assertEqual(os.environ["HINDSIGHT_API_WORKER_ENABLED"], "false")
            self.assertEqual(os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"], "1")
            self.assertEqual((url, owner, suite), (URL, OWNER, "sessions"))
            print(URL)
            return self.pass_suite(url, owner, emit, suite)

        self.suite_run.side_effect = run
        status, report, output = self.invoke()
        self.assertEqual(status, 0)
        self.assertEqual(output, "")
        self.assertEqual(
            report,
            {
                "kind": "adb-free",
                "sha": SHA,
                "suite": "sessions",
                "results": {FIRST: "passed", SECOND: "passed"},
                "complete": True,
            },
        )
        self.assertEqual(self.admin_calls, [{"name": OWNER}, {"name": OWNER, "id": 42}])

    def test_nonzero_result_blocks_complete_and_teardown_failure_overrides_pass(self):
        for teardown_failed in (False, True):
            with self.subTest(teardown_failed=teardown_failed):

                def run(url, owner, emit, suite):
                    self.pass_suite(url, owner, emit, suite)
                    if teardown_failed:
                        emit(f"ATP FAIL {SECOND} teardown")
                    return 1

                self.suite_run.side_effect = run
                status, report, _ = self.invoke()
                self.assertNotEqual(status, 0)
                self.assertFalse(report["complete"])
                self.assertEqual(
                    report["results"], {FIRST: "passed", SECOND: "failed" if teardown_failed else "passed"}
                )

    def test_skips_and_missing_cases_leave_incomplete_results(self):
        def run(url, owner, emit, suite):
            emit(f"ATP PASS {FIRST} 0.01s")
            return 1

        self.suite_run.side_effect = run
        status, report, _ = self.invoke()
        self.assertNotEqual(status, 0)
        self.assertFalse(report["complete"])
        self.assertEqual(report["results"], {FIRST: "passed"})

    def test_unrecognized_and_duplicate_events_fail_coverage(self):
        for invalid in (FIRST, URL):
            with self.subTest(invalid=invalid):

                def run(url, owner, emit, suite):
                    self.pass_suite(url, owner, emit, suite)
                    emit(f"ATP PASS {invalid} 0.01s")
                    return 0

                self.suite_run.side_effect = run
                status, report, output = self.invoke()
                self.assertNotEqual(status, 0)
                self.assertFalse(report["complete"])
                self.assertEqual(report["results"], {FIRST: "passed", SECOND: "passed"})
                self.assertNotIn("secret", output)

    def test_owner_cleanup_failure_blocks_a_passing_suite(self):
        self.leftover = (1,)
        status, report, output = self.invoke()
        self.assertNotEqual(status, 0)
        self.assertFalse(report["complete"])
        self.assertEqual(report["results"], {FIRST: "passed", SECOND: "passed"})
        self.assertIn("ADB Free owner removal verification failed", output)

    def test_suite_and_drop_errors_report_only_safe_codes(self):
        self.suite_run.side_effect = RuntimeError(f"DPY-4011 with {URL}")
        self.drop_warning = True
        status, report, output = self.invoke()
        self.assertNotEqual(status, 0)
        self.assertFalse(report["complete"])
        self.assertEqual(report["results"], {})
        self.assertIn("ADB Free suite failed (DPY-4011)", output)
        self.assertIn("ADB Free owner cleanup failed (ORA-01940)", output)
        self.assertNotIn("secret", output)
        self.assertNotIn(OWNER, output)
        self.assertEqual(len(self.admin_calls), 2)

    def test_canary_records_the_declared_scenarios(self):
        status, report, _ = self.invoke("canary")
        self.assertEqual(status, 0)
        self.assertTrue(report["complete"])
        self.assertEqual(report["results"], {"migration": "passed", "rollback": "passed"})
        self.suite_run.assert_not_called()

    def test_canary_requires_every_callback(self):
        self.canary_run.side_effect = lambda url, owner, emit: emit("migration")
        status, report, _ = self.invoke("canary")
        self.assertNotEqual(status, 0)
        self.assertFalse(report["complete"])
        self.assertEqual(report["results"], {"migration": "passed"})


if __name__ == "__main__":
    unittest.main()
