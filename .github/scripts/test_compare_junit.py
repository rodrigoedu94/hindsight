import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import compare_junit

PASSED = '<testcase classname="t" name="a"/>'
FAILED = '<testcase classname="t" name="a"><failure message="assert"/></testcase>'
NOT_COLLECTED = '<testcase classname="" name="t.b"><error message="collection failure"/></testcase>'


class CompareTest(unittest.TestCase):
    def compare(self, base, branch):
        with tempfile.TemporaryDirectory() as directory:
            for code, cases in {"base": base, "branch": branch}.items():
                report = Path(directory) / f"postgresql-{code}-1" / "junit.xml"
                report.parent.mkdir()
                report.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
            with contextlib.redirect_stdout(io.StringIO()):
                return compare_junit.main(directory, "1")

    def test_only_a_test_the_base_passes_counts(self):
        self.assertEqual(self.compare(PASSED, PASSED), 0)
        self.assertEqual(self.compare(PASSED, FAILED), 1)
        self.assertEqual(self.compare(PASSED + FAILED.replace('"a"', '"b"'), PASSED + FAILED.replace('"a"', '"b"')), 0)

    def test_a_file_that_was_not_collected_is_refused_on_either_side(self):
        for base, branch in ((PASSED + NOT_COLLECTED, PASSED), (PASSED, PASSED + NOT_COLLECTED)):
            with self.assertRaisesRegex(SystemExit, "did not collect t.b"):
                self.compare(base, branch)


if __name__ == "__main__":
    unittest.main()
