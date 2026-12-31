"""Compare extracted ADB Free reports offline.

    python .github/scripts/adb_compare.py SHA NOTE_FILE REPORT_DIRECTORY
    python -I .github/scripts/adb_compare.py --merge SHA REPORT_DIRECTORY

Run from the trusted checkout and extract one trusted run's JSON files into the
directory. Signed-note comparison requires ATP_TRUSTED_KEY and
ATP_TARGET_FINGERPRINT. Merge comparison requires the candidate commit locally.
This comparison cannot issue or replace an ATP receipt.
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

if sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import atp_receipt  # noqa: E402
from adb_suite import SUITES, Report  # noqa: E402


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


def _candidate_manifest(sha: str) -> dict[str, list[str]]:
    atp_receipt._match(atp_receipt.SHA, sha)
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{sha}^{{commit}}"], text=True, timeout=45
    ).strip()
    if commit != sha:
        raise ValueError("Expected the SHA of the candidate commit object")
    cases = atp_receipt.candidate_cases(sha)
    if set(cases) != set(SUITES) - {"canary"}:
        raise ValueError("Expected the five ATP manifest suites")
    return cases


def merge_results(sha: str) -> VerifiedResults:
    cases = _candidate_manifest(sha)
    return VerifiedResults(
        sha,
        {suite: dict.fromkeys(names, "passed") for suite, names in cases.items()},
        dict.fromkeys(atp_receipt.SCENARIOS, "passed"),
    )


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
    _check_source(report, sha, name)
    observed = report.results
    differences = {case for case in expected if observed.get(case) != expected[case]}
    extra = observed.keys() - expected.keys()
    complete = report.complete is True
    print(f"{name} {len(expected) - len(differences)}/{len(expected)} matched, {len(extra)} extra, complete={complete}")
    for case in sorted(differences):
        print(f"  mismatch or missing: {case}")
    return complete and observed == expected


def _check_source(report: Report, sha: str, suite: str) -> None:
    atp_receipt._expect((report.kind, report.sha, report.suite), ("adb-free", sha, suite))


def _validate_report(report: Report, expected: dict[str, str]) -> None:
    atp_receipt._expect(set(report.results), set(expected))
    if set(report.results.values()) - {"passed", "failed"}:
        raise ValueError("Invalid isolated results")
    if type(report.complete) is not bool:
        raise ValueError("Invalid completion flag")
    if report.complete:
        atp_receipt._passed(expected, report.results)


def checked_report(directory: Path, sha: str, suite: str) -> None:
    """Publish only canonical, validated fields from the isolated process."""
    path = directory / "result"
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Oversized report")
    expected = _expected_groups(merge_results(sha))[suite]
    report = Report(**atp_receipt.parse(path.read_bytes()))
    _check_source(report, sha, suite)
    _validate_report(report, expected)
    (directory / f"{suite}.json").write_text(json.dumps(vars(report)), encoding="utf-8")
    if not report.complete:
        raise ValueError("Failed suite or cleanup")


if __name__ == "__main__":
    _, commit, note_file, reports = sys.argv
    expected = merge_results(note_file) if commit == "--merge" else verified_note(commit, Path(note_file))
    sys.exit(0 if compare(expected, Path(reports)) else 1)
