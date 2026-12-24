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
NOT_COLLECTED = '<testcase classname="" name="t.b"><error message="collection failure"/></testcase>'


class CompareTest(unittest.TestCase):
    def compare(self, base, branch, official=PASSED, differences=()):
        with tempfile.TemporaryDirectory() as directory:
            for code, cases in {"base": base, "official": official, "branch": branch}.items():
                report = Path(directory) / f"postgresql-{code}-1" / "junit.xml"
                report.parent.mkdir()
                report.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
            accepted = Path(directory) / "differences.json"
            accepted.write_text(json.dumps({"reason": list(differences)}))
            with contextlib.redirect_stdout(io.StringIO()):
                return compare_junit.main(directory, "1", accepted)

    def test_only_a_test_the_base_passes_counts(self):
        self.assertEqual(self.compare(PASSED, PASSED), 0)
        self.assertEqual(self.compare(PASSED, FAILED), 1)
        self.assertEqual(self.compare(PASSED + OTHER_FAILED, PASSED + OTHER_FAILED), 0)

    def test_a_regression_the_base_already_has_counts_against_the_official_release(self):
        both_fail = PASSED + OTHER_FAILED
        self.assertEqual(self.compare(both_fail, both_fail, official=PASSED + OTHER_PASSED), 1)
        self.assertEqual(self.compare(PASSED, PASSED, official=PASSED + OTHER_PASSED), 1)

    def test_an_accepted_difference_must_still_be_one(self):
        both_fail, official = PASSED + OTHER_FAILED, PASSED + OTHER_PASSED
        self.assertEqual(self.compare(both_fail, both_fail, official, ["t::b"]), 0)
        self.assertEqual(self.compare(official, official, official, ["t::b"]), 1)

    def test_a_test_moved_to_a_part_of_its_split_module_is_followed(self):
        moved = {result: result.replace('"t"', '"t_part"') for result in (OTHER_PASSED, OTHER_FAILED)}
        official = PASSED + OTHER_PASSED
        self.assertEqual(self.compare(PASSED, PASSED + moved[OTHER_PASSED], official), 0)
        both_fail = PASSED + moved[OTHER_FAILED]
        self.assertEqual(self.compare(both_fail, both_fail, official), 1)
        already_there = PASSED + moved[OTHER_PASSED]
        self.assertEqual(self.compare(already_there + OTHER_PASSED, already_there), 1)

    def test_a_file_that_was_not_collected_is_refused_on_every_side(self):
        for side in ("base", "branch", "official"):
            cases = {"base": PASSED, "branch": PASSED, "official": PASSED, side: PASSED + NOT_COLLECTED}
            with self.subTest(side), self.assertRaisesRegex(SystemExit, "did not collect t.b"):
                self.compare(**cases)


if __name__ == "__main__":
    unittest.main()
