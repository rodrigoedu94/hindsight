import json
import os
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

import adb_verdict
from adb_verdict import WorkflowRun, parse_runs, verdict

SHA = "f" * 40
BASE = "a" * 40
BRANCH = "deploy/v1.3.2-26ai"
RUN = WorkflowRun(
    event="workflow_run",
    path=".github/workflows/trusted-atp.yml",
    head_sha=BASE,
    head_branch=BRANCH,
    display_title="ADB merge " + SHA,
    status="completed",
    conclusion="success",
    id=35,
)


def response(*runs):
    return json.dumps({"workflow_runs": [asdict(run) for run in runs]}).encode()


class VerdictTests(unittest.TestCase):
    def test_only_trusted_run_on_exact_commit(self):
        self.assertEqual(verdict(parse_runs(response(RUN)), SHA, BASE, BRANCH), 35)
        for other in (
            replace(RUN, event="pull_request"),
            replace(RUN, event="repository_dispatch"),
            replace(RUN, head_sha=SHA),
            replace(RUN, head_branch="other"),
            replace(RUN, path=".github/workflows/pr-gate.yml"),
            replace(RUN, display_title="ADB merge " + BASE),
        ):
            with self.subTest(other=other):
                self.assertIsNone(verdict([other], SHA, BASE, BRANCH))

    def test_no_reuse_after_failure_or_during_retry(self):
        for conclusion in ("skipped", "cancelled", "failure", None):
            with self.subTest(conclusion=conclusion), self.assertRaises(ValueError):
                verdict([replace(RUN, conclusion=conclusion), RUN], SHA, BASE, BRANCH)
        pending = replace(RUN, status="in_progress", conclusion=None)
        self.assertIsNone(verdict([pending, RUN], SHA, BASE, BRANCH))

    def test_api_boundary(self):
        extended = asdict(RUN) | {"url": "https://example.org"}
        self.assertEqual(parse_runs(json.dumps({"workflow_runs": [extended]}).encode()), [RUN])
        for invalid in ({}, [{}], [extended | {"id": True}], [extended | {"conclusion": []}]):
            with self.subTest(invalid=invalid), self.assertRaises((KeyError, ValueError)):
                parse_runs(json.dumps({"workflow_runs": invalid}).encode())

    @patch.dict(os.environ, ATP_HEAD_SHA=SHA, ADB_BRANCH=BRANCH, GITHUB_REPOSITORY="owner/repo")
    def test_waits_for_the_container_and_stops_at_deadline(self):
        pending = response(replace(RUN, status="in_progress", conclusion=None))
        with (
            patch.object(adb_verdict.time, "sleep"),
            patch.object(adb_verdict.time, "monotonic", side_effect=[0, 0, 61 * 60, 0, 0, 90 * 60]),
            patch.object(
                adb_verdict.subprocess, "check_output", side_effect=[BASE, pending, response(RUN), BASE, pending]
            ),
            patch("builtins.print") as output,
        ):
            adb_verdict.main()
            output.assert_called_once_with(f"Verified https://github.com/owner/repo/actions/runs/35 for {SHA}")
            with self.assertRaisesRegex(SystemExit, "No matching"):
                adb_verdict.main()
