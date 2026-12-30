import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import adb_compare


class CompareTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.receipt = {"sha": "a" * 40, "suites": {"backend": {"case": "passed"}}, "scenarios": {"read": "passed"}}
        self.write("canary", {"read": "passed"})
        self.write("backend", {"case": "passed"})
        self.enterContext(redirect_stdout(io.StringIO()))

    def write(self, name, results, **changes):
        report = dict(kind="adb-free", sha=self.receipt["sha"], suite=name, results=results, complete=True)
        (self.directory / f"{name}.json").write_text(json.dumps(report | changes))

    def test_only_exact_results_match(self):
        self.assertTrue(adb_compare.compare(self.receipt, self.directory))
        for observed in ({}, {"other": "passed"}, {"case": "skipped"}, {"case": "passed", "extra": "passed"}):
            self.write("backend", observed)
            self.assertFalse(adb_compare.compare(self.receipt, self.directory))
        self.write("backend", {"case": "passed"}, complete=False)
        self.assertFalse(adb_compare.compare(self.receipt, self.directory))

    def test_missing_rollback_and_wrong_provenance(self):
        self.write("canary", {})
        self.assertFalse(adb_compare.compare(self.receipt, self.directory))
        for change in ({"sha": "b" * 40}, {"kind": "atp"}, {"suite": "backend"}):
            self.write("canary", {"read": "passed"}, **change)
            with self.assertRaises(ValueError):
                adb_compare.compare(self.receipt, self.directory)

    def test_session_scenario_needs_both_actual_replays(self):
        name = "tests/test_oracle_session_replay.py::test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn"
        cases = {f"{name}[failed]": "passed", f"{name}[cancelled]": "passed"}
        self.receipt["scenarios"]["session.fail_retry_once"] = "passed"
        self.receipt["suites"]["sessions"] = cases
        self.write("sessions", cases)
        self.assertTrue(adb_compare.compare(self.receipt, self.directory))
        self.write("sessions", {f"{name}[failed]": "passed"})
        self.assertFalse(adb_compare.compare(self.receipt, self.directory))
        del cases[f"{name}[cancelled]"]
        with self.assertRaises(ValueError):
            adb_compare.compare(self.receipt, self.directory)

    def test_missing_or_duplicate_reports(self):
        path = self.directory / "canary.json"
        path.write_text('{"complete":false,"complete":true}')
        with self.assertRaises(ValueError):
            adb_compare.compare(self.receipt, self.directory)
        path.unlink()
        with self.assertRaises(ValueError):
            adb_compare.compare(self.receipt, self.directory)
