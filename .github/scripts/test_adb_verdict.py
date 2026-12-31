import unittest

from adb_verdict import verdict

SHA = "f" * 40
BASE = "a" * 40
BRANCH = "deploy/v1.3.2-26ai"
RUN = {
    "event": "workflow_run",
    "path": ".github/workflows/trusted-atp.yml",
    "head_sha": BASE,
    "head_branch": BRANCH,
    "display_title": "ADB merge " + SHA,
    "status": "completed",
    "conclusion": "success",
    "id": 35,
}


class VerdictTests(unittest.TestCase):
    def test_only_trusted_run_on_exact_commit(self):
        self.assertEqual(verdict([RUN], SHA, BASE, BRANCH), 35)
        for patch in (
            {"event": "pull_request"},
            {"event": "repository_dispatch"},
            {"head_sha": SHA},
            {"head_branch": "other"},
            {"path": ".github/workflows/pr-gate.yml"},
            {"display_title": "ADB merge " + BASE},
        ):
            with self.subTest(patch=patch):
                self.assertIsNone(verdict([RUN | patch], SHA, BASE, BRANCH))

    def test_no_reuse_after_failure_or_during_retry(self):
        for conclusion in ("skipped", "cancelled", "failure", None):
            with self.subTest(conclusion=conclusion), self.assertRaises(ValueError):
                verdict([RUN | {"conclusion": conclusion}, RUN], SHA, BASE, BRANCH)
        self.assertIsNone(verdict([RUN | {"status": "in_progress"}, RUN], SHA, BASE, BRANCH))
