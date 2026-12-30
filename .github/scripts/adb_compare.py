"""Compare extracted ADB Free reports with an existing signed note, offline.

    python .github/scripts/adb_compare.py SHA NOTE_FILE REPORT_DIRECTORY

Use the trusted checkout, ATP_TRUSTED_KEY and ATP_TARGET_FINGERPRINT from
the receipt verifier. Extract one run's six JSON files into the directory.
This comparison cannot issue or replace an ATP receipt.
"""

import os
import subprocess
import sys
from pathlib import Path

import atp_receipt


def verified_note(sha, note):
    cases = atp_receipt.candidate_cases(sha)
    tree = subprocess.check_output(["git", "rev-parse", f"{sha}^{{tree}}"], text=True).strip()
    trust = atp_receipt.Trust(os.environ["ATP_TRUSTED_KEY"], os.environ["ATP_TARGET_FINGERPRINT"], sha, tree)
    return atp_receipt.verify(note.read_bytes(), trust, cases)


def compare(receipt, directory):
    groups = {**receipt["suites"], "canary": receipt["scenarios"]}
    if {path.stem for path in directory.glob("*.json")} != set(groups):
        raise ValueError("Expected exactly one report per suite and the canary")
    outcomes = [compare_group(directory, receipt["sha"], name, expected) for name, expected in groups.items()]
    return all(outcomes)


def compare_group(directory, sha, name, expected):
    report = atp_receipt.parse((directory / f"{name}.json").read_bytes())
    if (report["kind"], report["sha"], report["suite"]) != ("adb-free", sha, name):
        raise ValueError(f"Wrong source, commit or suite for {name}")
    observed = report["results"]
    differences = {case for case in expected if observed.get(case) != expected[case]}
    extra = observed.keys() - expected.keys()
    complete = report["complete"] is True
    print(f"{name} {len(expected) - len(differences)}/{len(expected)} matched, {len(extra)} extra, complete={complete}")
    for case in sorted(differences):
        print(f"  mismatch or missing: {case}")
    return complete and observed == expected


if __name__ == "__main__":
    _, commit, note_file, reports = sys.argv
    sys.exit(0 if compare(verified_note(commit, Path(note_file)), Path(reports)) else 1)
