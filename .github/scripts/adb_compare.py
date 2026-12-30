"""Compare extracted ADB Free reports with an existing signed note, offline.

    python .github/scripts/adb_compare.py SHA NOTE_FILE REPORT_DIRECTORY

Use the trusted checkout, ATP_TRUSTED_KEY and ATP_TARGET_FINGERPRINT from
the receipt verifier. Extract one run's JSON files into the directory.
This comparison cannot issue or replace an ATP receipt.
"""

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import atp_receipt
from adb_suite import Report


@dataclass(frozen=True)
class VerifiedResults:
    sha: str
    suites: dict[str, dict[str, str]]
    scenarios: dict[str, str]


def verified_note(sha: str, note: Path) -> VerifiedResults:
    cases = atp_receipt.candidate_cases(sha)
    tree = subprocess.check_output(["git", "rev-parse", f"{sha}^{{tree}}"], text=True).strip()
    trust = atp_receipt.Trust(os.environ["ATP_TRUSTED_KEY"], os.environ["ATP_TARGET_FINGERPRINT"], sha, tree)
    verified = atp_receipt.verify(note.read_bytes(), trust, cases)
    return VerifiedResults(verified["sha"], verified["suites"], verified["scenarios"])


def _expected_groups(receipt: VerifiedResults) -> dict[str, dict[str, str]]:
    scenarios = receipt.scenarios.copy()
    if "session.fail_retry_once" in scenarios:
        replay = "tests/test_oracle_session_replay.py::test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn"
        expected = scenarios.pop("session.fail_retry_once")
        for outcome in ("failed", "cancelled"):
            if receipt.suites["sessions"].get(f"{replay}[{outcome}]") != expected:
                raise ValueError("Missing terminal replay evidence in the signed sessions group")
    return {**receipt.suites, "canary": scenarios}


def compare(receipt: VerifiedResults, directory: Path) -> bool:
    groups = _expected_groups(receipt)
    if {path.stem for path in directory.glob("*.json")} != set(groups):
        raise ValueError("Expected exactly one report per suite and the canary")
    outcomes = [compare_group(directory, receipt.sha, name, expected) for name, expected in groups.items()]
    return all(outcomes)


def compare_group(directory: Path, sha: str, name: str, expected: dict[str, str]) -> bool:
    raw = atp_receipt.parse((directory / f"{name}.json").read_bytes())
    report = Report(**raw)
    if (report.kind, report.sha, report.suite) != ("adb-free", sha, name):
        raise ValueError(f"Wrong source, commit or suite for {name}")
    observed = report.results
    differences = {case for case in expected if observed.get(case) != expected[case]}
    extra = observed.keys() - expected.keys()
    complete = report.complete is True
    print(f"{name} {len(expected) - len(differences)}/{len(expected)} matched, {len(extra)} extra, complete={complete}")
    for case in sorted(differences):
        print(f"  mismatch or missing: {case}")
    return complete and observed == expected


if __name__ == "__main__":
    _, commit, note_file, reports = sys.argv
    sys.exit(0 if compare(verified_note(commit, Path(note_file)), Path(reports)) else 1)
