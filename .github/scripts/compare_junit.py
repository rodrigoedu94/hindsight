"""Fail when a test that passes on a reference does not pass on this branch.

    compare_junit.py <directory> <parts>

Reads ``<directory>/postgresql-{base,official,branch}-<part>/junit.xml``. ``base`` is the fork's
default branch; ``official`` is the upstream release the fork is built on, so a regression the
fork already carries still counts. A file pytest could not collect is refused on every side: its
tests are absent, so they would not count as lost.

``fork_differences.json`` maps a reason to the official tests the fork fails or drops on purpose.
"""

import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

DIFFERENCES = Path(__file__).with_name("fork_differences.json")


def outcomes(directory, code, parts):
    results = {}
    for part in range(1, parts + 1):
        # A part without a report is an error, never an empty result.
        for case in ET.parse(directory / f"postgresql-{code}-{part}" / "junit.xml").iter("testcase"):
            if any(child.get("message") == "collection failure" for child in case):
                raise SystemExit(f"postgresql-{code}-{part} did not collect {case.get('name')}")
            tags = {child.tag for child in case}
            outcome = "failed" if tags & {"failure", "error"} else "skipped" if "skipped" in tags else "passed"
            results[f"{case.get('classname')}::{case.get('name')}"] = outcome
    return results


def outcome_on(branch, test, reference):
    """The outcome of a test, also when the fork split its module (test_x into test_x_*).

    A test the reference already has elsewhere is not the moved one.
    """
    if test in branch:
        return branch[test]
    module, name = test.split("::", 1)
    added = branch.keys() - reference.keys()
    moved = {branch[other] for other in added if other.startswith(f"{module}_") and other.endswith(f"::{name}")}
    return "missing" if not moved else "passed" if moved == {"passed"} else "failed"


def lost(reference, branch):
    outcomes = {test: outcome_on(branch, test, reference) for test, outcome in reference.items() if outcome == "passed"}
    return {test: outcome for test, outcome in outcomes.items() if outcome != "passed"}


def official_problems(official, branch, accepted):
    different = lost(official, branch)
    unexplained = [f"{different[test]}, passes on official: {test}" for test in different.keys() - accepted]
    stale = [f"no longer a difference, remove it from the list: {test}" for test in accepted - different.keys()]
    return unexplained + stale


def base_problems(base, branch):
    failed = {test for test, outcome in branch.items() if outcome == "failed"}
    new = [f"failed, new: {test}" for test in failed - base.keys()]
    return new + [f"{outcome}, passes on base: {test}" for test, outcome in lost(base, branch).items()]


def main(directory, parts, differences=DIFFERENCES):
    base, official, branch = (outcomes(Path(directory), code, int(parts)) for code in ("base", "official", "branch"))
    for code, results in (("base", base), ("official", official), ("branch", branch)):
        print(f"{code:8}", dict(Counter(results.values())))
    accepted = {test for tests in json.loads(Path(differences).read_text()).values() for test in tests}
    problems = base_problems(base, branch) + official_problems(official, branch, accepted)
    print(*sorted(problems), sep="\n")
    return 1 if problems or not all("passed" in results.values() for results in (base, official)) else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
