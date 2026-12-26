"""Compare PostgreSQL reports from the fork base, the official release and the branch.

    compare_junit.py <directory> <parts>

Each part is postgresql-{base,official,branch}-<part>/junit.xml. The manifest
records exact outcomes by reason and one-to-one moves between test modules.
"""

import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

DIFFERENCES = Path(__file__).with_name("fork_differences.json")
Results = dict[str, str]


def unique_ids(tests: list[str]) -> set[str]:
    if not isinstance(tests, list) or not tests:
        raise SystemExit("Expected a nonempty list of test IDs")
    ids = set(tests)
    if len(ids) != len(tests):
        raise SystemExit("Repeated exception or move")
    return ids


def outcome(case: ET.Element) -> str:
    tags = {child.tag for child in case}
    if tags & {"failure", "error"}:
        return "failed"
    return "skipped" if "skipped" in tags else "passed"


def test_id(case: ET.Element, report: Path) -> str:
    if case.find("./*[@message='collection failure']") is not None:
        raise SystemExit(f"{report.name} did not collect {case.get('name')}")
    return f"{case.attrib['classname']}::{case.attrib['name']}"


def report_cases(report: Path) -> Iterator[ET.Element]:
    cases = ET.parse(report / "junit.xml").findall(".//testcase")
    if not cases:
        raise SystemExit(f"{report.name} has no test cases")
    yield from cases


def outcomes(directory: Path, code: str, parts: int) -> Results:
    results: Results = {}
    for part in range(1, parts + 1):
        report = directory / f"postgresql-{code}-{part}"
        for case in report_cases(report):
            test = test_id(case, report)
            result = outcome(case)
            if results.setdefault(test, result) != result:
                raise SystemExit(f"{report.name} has conflicting results for {test}")
    return results


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise SystemExit("Duplicate field in fork differences")
    return fields


@dataclass
class Policy:
    expected: Results = field(default_factory=dict)
    moves: dict[str, str] = field(default_factory=dict)

    def add_move(self, source: str, target: str, tests: list[str]) -> None:
        if source == target:
            raise SystemExit(f"Invalid move: {source} -> {target}")
        for name in unique_ids(tests):
            old, new = f"{source}::{name}", f"{target}::{name}"
            if old in self.moves or new in self.moves.values():
                raise SystemExit(f"Ambiguous move: {old} -> {new}")
            self.moves[old] = new

    def accept(self, status: str, reason: str, tests: list[str]) -> None:
        if status not in {"missing", "failed", "skipped"}:
            raise SystemExit(f"Unknown difference: {status}")
        if not reason.strip():
            raise SystemExit("A difference needs a reason")
        ids = unique_ids(tests)
        if self.expected.keys() & ids:
            raise SystemExit(f"Repeated exception: {reason}")
        self.expected.update(dict.fromkeys(ids, status))

    def adjust_base(self, base: Results, branch: Results) -> Results:
        # A test that was already on the base under both names is not a move there.
        moved = {old: branch[new] for old, new in self.moves.items() if old in base and new not in base}
        return branch | moved


def policy_from(path: Path) -> Policy:
    config = json.loads(path.read_text(), object_pairs_hook=unique_fields)
    moves = config.pop("moves")
    policy = Policy()
    for status, groups in config.items():
        for reason, tests in groups.items():
            policy.accept(status, reason, tests)
    for move in moves:
        policy.add_move(**move)
    if policy.moves.keys() & policy.expected.keys():
        raise SystemExit("Ambiguous move and exception for the same test")
    return policy


def regressed(before: str, after: str) -> bool:
    if before == "skipped":
        return after == "failed"
    return before == "passed" and after != "passed"


def regressions(reference: Results, branch: Results) -> Results:
    problems = {}
    for test, before in reference.items():
        after = branch.get(test, "missing")
        if regressed(before, after):
            problems[test] = after
    return problems


def align_moves(official: Results, branch: Results, moves: dict[str, str]) -> Results:
    aligned = branch.copy()
    for old, new in moves.items():
        source_valid = official.get(old) == "passed" and old not in branch
        target_valid = new not in official and new in branch
        if not (source_valid and target_valid):
            raise SystemExit(f"Invalid or stale move: {old} -> {new}")
        aligned[old] = branch[new]
    return aligned


def official_problems(official: Results, aligned: Results, policy: Policy) -> list[str]:
    different = regressions(official, aligned)
    problems = []
    for test, expected in policy.expected.items():
        if official.get(test) != "passed" or different.pop(test, None) != expected:
            problems.append(f"stale or changed difference, expected {expected}: {test}")
    return problems + describe(different, "official")


def describe(changes: Results, reference: str) -> list[str]:
    return [f"{result}, regression against {reference}: {test}" for test, result in changes.items()]


def base_problems(base: Results, branch: Results) -> list[str]:
    new = [f"failed, new: {test}" for test in branch.keys() - base.keys() if branch[test] == "failed"]
    return new + describe(regressions(base, branch), "base")


def read_side(directory: str, code: str, parts: str) -> Results:
    results = outcomes(Path(directory), code, int(parts))
    print(f"{code:8}", dict(Counter(results.values())))
    return results


def main(directory: str, parts: str, differences: Path = DIFFERENCES) -> int:
    base = read_side(directory, "base", parts)
    official = read_side(directory, "official", parts)
    branch = read_side(directory, "branch", parts)
    policy = policy_from(Path(differences))
    aligned = align_moves(official, branch, policy.moves)
    problems = base_problems(base, policy.adjust_base(base, branch))
    problems.extend(official_problems(official, aligned, policy))
    print(*sorted(problems), sep="\n")
    return 1 if problems or not all("passed" in results.values() for results in (base, official)) else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
