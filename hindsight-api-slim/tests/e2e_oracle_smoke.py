#!/usr/bin/env python3
"""Run a named acceptance suite on an isolated Autonomous test schema.

The trusted launcher supplies a new owner and a read-only identity policy.
Never bootstrap a database or use the developer fixtures from this command.
"""

import sys


def main() -> int:
    if not __package__:
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests import oracle_atp

    if sys.argv[1:] == ["--require-atp"]:
        return oracle_atp.main()
    if len(sys.argv) == 4 and sys.argv[1:3] == ["--require-atp", "--suite"]:
        if sys.argv[3] in oracle_atp.SUITES:
            return oracle_atp.main(sys.argv[3])
    print("Expected --require-atp [--suite NAME] for isolated Autonomous ATP", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
