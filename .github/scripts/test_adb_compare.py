import io
import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import adb_compare
import atp_receipt


class CompareTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.receipt = adb_compare.VerifiedResults("a" * 40, {"backend": {"case": "passed"}}, {"read": "passed"})
        self.write("canary", {"read": "passed"})
        self.write("backend", {"case": "passed"})
        self.enterContext(redirect_stdout(io.StringIO()))

    def write(self, name, results, **changes):
        report = adb_compare.Report(self.receipt.sha, name, results, True, "adb-free")
        (self.directory / f"{name}.json").write_text(json.dumps(asdict(replace(report, **changes))))

    def test_failed_group_is_preserved_and_rejected(self):
        report = adb_compare.Report(self.receipt.sha, "backend", {"case": "failed"}, False, "adb-free")
        (self.directory / "result").write_text(json.dumps(asdict(report)))
        with patch.object(adb_compare, "merge_results", return_value=self.receipt):
            with self.assertRaisesRegex(ValueError, "Failed suite"):
                adb_compare.checked_report(self.directory, self.receipt.sha, "backend")
        self.assertEqual(json.loads((self.directory / "backend.json").read_bytes()), asdict(report))

    def test_unexpected_output_cannot_be_published(self):
        report = adb_compare.Report(self.receipt.sha, "backend", {"case": "unexpected"}, True, "adb-free")
        (self.directory / "result").write_text(json.dumps(asdict(report)))
        (self.directory / "backend.json").unlink()
        with patch.object(adb_compare, "merge_results", return_value=self.receipt), self.assertRaises(ValueError):
            adb_compare.checked_report(self.directory, self.receipt.sha, "backend")
        self.assertFalse((self.directory / "backend.json").exists())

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
        self.receipt.scenarios["session.fail_retry_once"] = "passed"
        self.receipt.suites["sessions"] = cases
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


class MergeCompareTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.scripts = self.root / ".github/scripts"
        self.scripts.mkdir(parents=True)
        for name in ("adb_compare.py", "adb_suite.py", "atp_receipt.py"):
            shutil.copyfile(Path(__file__).with_name(name), self.scripts / name)
        self.reports = self.root / "reports"
        self.reports.mkdir()
        self.manifest_path = atp_receipt.CASES.relative_to(atp_receipt.ROOT)
        trusted_manifest = self.root / self.manifest_path
        trusted_manifest.parent.mkdir(parents=True)
        shutil.copyfile(atp_receipt.CASES, trusted_manifest)
        self.cases = json.loads(trusted_manifest.read_bytes())
        self.cases["backend"].append("tests/test_new.py::test_candidate_addition")
        self.git("init", "-q")
        self.sha = self.commit_manifest(self.cases)
        self.results = {suite: dict.fromkeys(names, "passed") for suite, names in self.cases.items()}
        self.results["canary"] = dict.fromkeys(atp_receipt.SCENARIOS, "passed")
        del self.results["canary"]["session.fail_retry_once"]
        for suite in self.results:
            self.write_report(suite)

    def git(self, *args, input=None):
        return subprocess.check_output(["git", *args], cwd=self.root, input=input, text=True).strip()

    def commit_manifest(self, cases):
        blob = self.git("hash-object", "-w", "--stdin", input=json.dumps(cases))
        self.git("update-index", "--add", "--cacheinfo", f"100644,{blob},{self.manifest_path}")
        tree = self.git("write-tree")
        return self.git(
            "-c", "user.name=Gate Test", "-c", "user.email=test@example.com", "commit-tree", tree, "-m", "Candidate"
        )

    def write_report(self, group, results=None, **changes):
        if results is None:
            results = self.results[group]
        report = adb_compare.Report(self.sha, group, results, True, "adb-free")
        (self.reports / f"{group}.json").write_text(json.dumps(asdict(replace(report, **changes))))

    def run_gate(self, sha=None):
        return subprocess.run(
            [
                "/usr/bin/python3",
                "-I",
                str(self.scripts / "adb_compare.py"),
                "--merge",
                self.sha if sha is None else sha,
                str(self.reports),
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_accepts_all_reports_for_the_candidate_object(self):
        result = self.run_gate()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 6)

    def test_rejects_invalid_commit_arguments(self):
        for sha in (self.sha[:12], self.sha.upper(), self.git("write-tree"), "0" * 40):
            with self.subTest(sha=sha):
                self.assertEqual(self.run_gate(sha).returncode, 1)

    def test_rejects_wrong_provenance_incomplete_and_altered_reports(self):
        backend = self.results["backend"]
        case = next(iter(backend))
        for changes in (
            {"sha": "a" * 40},
            {"kind": "atp"},
            {"suite": "canary"},
            {"complete": 1},
            {"complete": False},
            {"results": {name: status for name, status in backend.items() if name != case}},
            {"results": {**backend, case: "skipped"}},
            {"results": {**backend, case: "failed"}},
            {"results": {**backend, "extra": "passed"}},
        ):
            with self.subTest(fields=changes.keys()):
                self.write_report("backend", **changes)
                self.assertEqual(self.run_gate().returncode, 1)

    def test_rejects_missing_replays_and_canary_scenarios(self):
        for suite, prefix in (("sessions", "test_terminal_plan_requires_explicit_retry"), ("canary", "rollback.")):
            for case in self.results[suite]:
                if prefix in case:
                    with self.subTest(case=case):
                        remaining = self.results[suite].copy()
                        del remaining[case]
                        self.write_report(suite, results=remaining)
                        self.assertEqual(self.run_gate().returncode, 1)
            self.write_report(suite)

    def test_rejects_missing_extra_and_duplicate_report_entries(self):
        path = self.reports / "canary.json"
        (self.reports / "extra.json").write_bytes(path.read_bytes())
        self.assertEqual(self.run_gate().returncode, 1)
        (self.reports / "extra.json").unlink()
        text = path.read_text()
        path.write_text(text.replace('"rollback.read_new":', '"rollback.read_new":"passed", "rollback.read_new":'))
        self.assertEqual(self.run_gate().returncode, 1)
        path.unlink()
        self.assertEqual(self.run_gate().returncode, 1)

    def test_rejects_reduced_duplicate_or_extra_manifest_cases(self):
        names = self.cases["backend"]
        for candidate in (
            {**self.cases, "backend": names[1:]},
            {**self.cases, "backend": [*names, names[0]]},
            {**self.cases, "extra": ["other"]},
        ):
            sha = self.commit_manifest(candidate)
            for suite, cases in candidate.items():
                self.write_report(suite, dict.fromkeys(cases, "passed"), sha=sha)
            self.write_report("canary", sha=sha)
            self.assertEqual(self.run_gate(sha).returncode, 1)
