"""Fail when a test that passes on the base branch does not pass on this one.

    compare_junit.py <directory> <parts>

Reads ``<directory>/postgresql-{base,branch}-<part>/junit.xml``. A file pytest could not collect
is refused on either side: its tests are absent, so they would not count as lost.
"""

import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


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


def regressions(base, branch):
    passed = [test for test, outcome in base.items() if outcome == "passed"]
    lost = {test: branch.get(test, "missing") for test in passed if branch.get(test) != "passed"}
    new = {test: outcome for test, outcome in branch.items() if test not in base and outcome == "failed"}
    return {**lost, **new}


def main(directory, parts):
    base, branch = (outcomes(Path(directory), code, int(parts)) for code in ("base", "branch"))
    print("base  ", dict(Counter(base.values())))
    print("branch", dict(Counter(branch.values())))
    found = regressions(base, branch)
    for test, outcome in sorted(found.items()):
        print(f"{outcome}: {test}")
    return 1 if found or "passed" not in base.values() else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
