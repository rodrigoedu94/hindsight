import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import compare_junit

PASSED = '<testcase classname="t" name="a"/>'
FAILED = '<testcase classname="t" name="a"><failure message="assert"/></testcase>'
OTHER_PASSED = PASSED.replace('"a"', '"b"')
OTHER_FAILED = FAILED.replace('"a"', '"b"')
SKIPPED = '<testcase classname="t" name="b"><skipped/></testcase>'
NOT_COLLECTED = '<testcase classname="" name="t.b"><error message="collection failure"/></testcase>'
MOVE = {"source": "t", "target": "t_part", "tests": ["b"]}
MOVED = OTHER_PASSED.replace('"t"', '"t_part"')


class CompareTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_report(self, code: str, cases: str, part: int = 1) -> None:
        report = self.root / f"postgresql-{code}-{part}" / "junit.xml"
        report.parent.mkdir(exist_ok=True)
        report.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")

    def compare(self, base: str, branch: str, official: str = PASSED, **policy: object) -> int:
        for code, cases in {"base": base, "official": official, "branch": branch}.items():
            self.write_report(code, cases)
        accepted = self.root / "differences.json"
        accepted.write_text(json.dumps({"moves": [], **policy}))
        with contextlib.redirect_stdout(io.StringIO()):
            return compare_junit.main(str(self.root), "1", accepted)

    def test_base_and_new_failures(self) -> None:
        self.assertEqual(self.compare(PASSED, PASSED), 0)
        self.assertEqual(self.compare(PASSED, FAILED), 1)
        self.assertEqual(self.compare(PASSED + OTHER_FAILED, PASSED + OTHER_FAILED), 0)
        self.assertEqual(self.compare(PASSED, PASSED + OTHER_FAILED), 1)
        self.assertEqual(self.compare(PASSED + OTHER_PASSED, PASSED + SKIPPED), 1)

    def test_a_regression_the_base_already_has_counts_against_the_official_release(self) -> None:
        both_fail = PASSED + OTHER_FAILED
        self.assertEqual(self.compare(both_fail, both_fail, official=PASSED + OTHER_PASSED), 1)
        self.assertEqual(self.compare(PASSED, PASSED, official=PASSED + OTHER_PASSED), 1)

    def test_skipped_test_must_not_start_failing(self) -> None:
        failed, skipped = PASSED + OTHER_FAILED, PASSED + SKIPPED
        self.assertEqual(self.compare(skipped, failed), 1)
        self.assertEqual(self.compare(failed, failed, skipped), 1)
        self.assertEqual(self.compare(skipped, skipped, skipped), 0)
        self.assertEqual(self.compare(skipped, PASSED + OTHER_PASSED, skipped), 0)

    def test_only_identical_duplicates_are_idempotent_on_every_side(self) -> None:
        for code in ("base", "official", "branch"):
            self.write_report(code, PASSED + PASSED)
            self.write_report(code, PASSED, part=2)
            self.assertEqual(compare_junit.outcomes(self.root, code, 2), {"t::a": "passed"})
            for first, last in ((PASSED, FAILED), (FAILED, PASSED), (SKIPPED, OTHER_FAILED)):
                self.write_report(code, first)
                self.write_report(code, last, part=2)
                with self.subTest(code=code, first=first), self.assertRaisesRegex(SystemExit, "conflicting"):
                    compare_junit.outcomes(self.root, code, 2)

    def test_an_exception_expires_when_the_outcome_changes(self) -> None:
        failed, official = PASSED + OTHER_FAILED, PASSED + OTHER_PASSED
        reason = {"reason": ["t::b"]}
        self.assertEqual(self.compare(failed, failed, official, failed=reason), 0)
        self.assertEqual(self.compare(PASSED, PASSED, official, missing=reason), 0)
        for changed in (official, failed, PASSED + SKIPPED):
            self.assertEqual(self.compare(changed, changed, official, missing=reason), 1)
        self.assertEqual(self.compare(PASSED, PASSED, PASSED, missing=reason), 1)
        self.assertEqual(self.compare(official, failed, official, failed=reason), 1)

    def test_only_verified_one_to_one_moves_count(self) -> None:
        official = PASSED + OTHER_PASSED
        self.assertEqual(self.compare(PASSED, PASSED + MOVED, official), 1)
        self.assertEqual(self.compare(PASSED, PASSED + MOVED, official, moves=[MOVE]), 0)
        self.assertEqual(self.compare(official, PASSED + MOVED, official, moves=[MOVE]), 0)
        self.assertEqual(self.compare(official + MOVED, PASSED + MOVED, official, moves=[MOVE]), 1)
        wrong = MOVED.replace("t_part", "t_other")
        for branch in (PASSED, PASSED + wrong, official + MOVED):
            with self.assertRaisesRegex(SystemExit, "stale move"):
                self.compare(PASSED, branch, official, moves=[MOVE])
        already_there = PASSED + MOVED
        self.assertEqual(self.compare(already_there + OTHER_PASSED, already_there), 1)
        with self.assertRaisesRegex(SystemExit, "stale move"):
            self.compare(PASSED, already_there, official + MOVED, moves=[MOVE])

    def test_failed_or_skipped_moved_test_does_not_pass(self) -> None:
        for result in (OTHER_FAILED, SKIPPED):
            moved = PASSED + result.replace('"t"', '"t_part"')
            self.assertEqual(self.compare(moved, moved, PASSED + OTHER_PASSED, moves=[MOVE]), 1)

    def test_ambiguous_moves_and_exceptions_are_refused(self) -> None:
        for other in (MOVE, dict(MOVE, source="other"), dict(MOVE, target="other")):
            with self.assertRaisesRegex(SystemExit, "Ambiguous"):
                self.compare(PASSED, PASSED, moves=[MOVE, other])
        with self.assertRaisesRegex(SystemExit, "Ambiguous"):
            self.compare(PASSED, PASSED, moves=[MOVE], missing={"reason": ["t::b"]})
        with self.assertRaisesRegex(SystemExit, "Repeated"):
            self.compare(PASSED, PASSED, missing={"reason": ["t::b", "t::b"]})
        with self.assertRaisesRegex(SystemExit, "reason"):
            self.compare(PASSED, PASSED, missing={" ": ["t::b"]})

    def test_a_file_that_was_not_collected_is_refused_on_every_side(self) -> None:
        for side in ("base", "branch", "official"):
            cases = {"base": PASSED, "branch": PASSED, "official": PASSED, side: PASSED + NOT_COLLECTED}
            with self.subTest(side=side), self.assertRaisesRegex(SystemExit, "did not collect t.b"):
                self.compare(**cases)

    def test_absent_empty_or_incomplete_reports_are_refused(self) -> None:
        self.write_report("official", PASSED)
        with self.assertRaises(FileNotFoundError):
            compare_junit.outcomes(self.root, "official", 2)
        self.write_report("official", "", 2)
        with self.assertRaisesRegex(SystemExit, "no test cases"):
            compare_junit.outcomes(self.root, "official", 2)
        self.assertEqual(self.compare(FAILED, PASSED), 1)
        self.assertEqual(self.compare(PASSED, PASSED, FAILED), 1)


if __name__ == "__main__":
    unittest.main()
