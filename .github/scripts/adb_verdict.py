"""Read only the default branch workflow's verdict, never a PR status or artifact."""

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, fields

WORKFLOW = ".github/workflows/trusted-atp.yml"
# Allow 60 minutes for the matrix plus scheduling, planning, comparison and publication.
WAIT_SECONDS = 90 * 60


@dataclass(frozen=True)
class WorkflowRun:
    event: str
    path: str
    head_sha: str
    head_branch: str | None
    display_title: str
    status: str
    conclusion: str | None
    id: int

    def __post_init__(self):
        if type(self.id) is not int or self.id <= 0:
            raise ValueError("Expected a positive workflow run ID")
        for field in fields(self):
            if not isinstance(getattr(self, field.name), field.type):
                raise ValueError(f"Invalid workflow run field: {field.name}")

    def matches(self, sha: str, trusted: str, branch: str) -> bool:
        return (
            self.event == "workflow_run"
            and self.path == WORKFLOW
            and self.head_sha == trusted
            and self.head_branch == branch
            and self.display_title == "ADB merge " + sha
        )


def parse_runs(response: bytes) -> list[WorkflowRun]:
    runs = json.loads(response)["workflow_runs"]
    if not isinstance(runs, list):
        raise ValueError("Expected a workflow run list")
    names = [field.name for field in fields(WorkflowRun)]
    return [WorkflowRun(**{key: run[key] for key in names}) for run in runs]


def verdict(runs: list[WorkflowRun], sha: str, trusted: str, branch: str) -> int | None:
    """Ignore old runs, diagnostics, PR workflows and lookalike status names."""
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Expected a full PR SHA")
    for run in runs:
        if not run.matches(sha, trusted, branch):
            continue
        if run.status != "completed":
            return None
        if run.conclusion != "success":
            raise ValueError("The trusted container run failed")
        return run.id
    return None


def main():
    sha = os.environ["ATP_HEAD_SHA"]
    trusted = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    repo = os.environ["GITHUB_REPOSITORY"]
    branch = os.environ["ADB_BRANCH"]
    endpoint = f"repos/{repo}/actions/workflows/trusted-atp.yml/runs?event=workflow_run&head_sha={trusted}&per_page=100"
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        response = subprocess.check_output(["gh", "api", endpoint], timeout=30)
        run = verdict(parse_runs(response), sha, trusted, branch)
        if run:
            print(f"Verified https://github.com/{repo}/actions/runs/{run} for {sha}")
            return
        time.sleep(15)
    raise SystemExit("No matching trusted container verdict")


if __name__ == "__main__":
    main()
