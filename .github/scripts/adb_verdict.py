"""Read only the default branch workflow's verdict, never a PR status or artifact."""

import json
import os
import re
import subprocess
import time

WORKFLOW = ".github/workflows/trusted-atp.yml"


def verdict(runs, sha, trusted, branch):
    """Ignore old runs, diagnostics, PR workflows and lookalike status names."""
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Expected a full PR SHA")
    identity = {
        "event": "workflow_run",
        "path": WORKFLOW,
        "head_sha": trusted,
        "head_branch": branch,
        "display_title": "ADB merge " + sha,
    }
    for run in runs:
        if not identity.items() <= run.items():
            continue
        if run["status"] != "completed":
            return None
        if run["conclusion"] != "success":
            raise ValueError("The trusted container run failed")
        return run["id"]
    return None


def main():
    sha = os.environ["ATP_HEAD_SHA"]
    trusted = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    repo = os.environ["GITHUB_REPOSITORY"]
    branch = os.environ["ADB_BRANCH"]
    endpoint = f"repos/{repo}/actions/workflows/trusted-atp.yml/runs?event=workflow_run&head_sha={trusted}&per_page=100"
    for _ in range(80):
        response = subprocess.check_output(["gh", "api", endpoint], timeout=30)
        run = verdict(json.loads(response)["workflow_runs"], sha, trusted, branch)
        if run:
            print(f"Verified https://github.com/{repo}/actions/runs/{run} for {sha}")
            return
        time.sleep(15)
    raise SystemExit("No matching trusted container verdict")


if __name__ == "__main__":
    main()
