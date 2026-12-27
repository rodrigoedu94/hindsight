# /// script
# dependencies = ["pyyaml==6.0.3"]
# ///
"""Run the workflow preflight with synthetic presence flags (LIN-657, Codex Astra, 2026-12-27 01:02 UTC)."""

import itertools
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

WORKFLOW = Path(__file__).parents[1] / "workflows" / "test.yml"
PROVIDERS = {
    "vertexai": "VERTEXAI",
    "gemini": "GEMINI",
    "openai": "OPENAI",
    "groq": "GROQ",
    "bedrock": "BEDROCK",
    "litellmrouter": "OPENAI",
}


def run_preflight(source: str, flags: dict[str, bool]) -> dict[str, Any]:
    with TemporaryDirectory() as directory:
        output = Path(directory) / "output"
        summary = Path(directory) / "summary"
        result = subprocess.run(
            [sys.executable, "-I", "-c", source],
            cwd=directory,
            env={
                **{key: json.dumps(value) for key, value in flags.items()},
                "GITHUB_OUTPUT": str(output),
                "GITHUB_STEP_SUMMARY": str(summary),
            },
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        pairs = (line.split("=", 1) for line in output.read_text().splitlines())
        missing = {key for key, present in flags.items() if not present}
        if missing:
            assert "::warning::" in result.stdout
            assert all(key in summary.read_text() for key in missing)
        return {name: json.loads(value) for name, value in pairs}


def verify_preflight(source: str, flags: dict[str, bool]) -> None:
    actual = run_preflight(source, flags)
    inference = flags["INFERENCE"]
    vision = inference and flags["VERTEXAI"]
    judge = flags["GEMINI"]
    assert actual["inference"] == inference
    assert actual["vision"] == vision
    assert actual["core"] == (vision and judge)
    assert actual["slim"] == (inference and flags["COHERE"])
    assert actual["judge"] == judge
    expected = [name for name, key in PROVIDERS.items() if judge and flags[key]]
    assert sorted(case["provider"] for case in actual["matrix"]) == sorted(expected)


def main() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    step = jobs["detect-changes"]["steps"][0]
    assert step["id"] == "providers"
    assert "github.event.pull_request.head.repo.full_name == github.repository" in step["if"]
    assert "has_vision" in jobs["test-pip-slim"]["if"]
    assert "has_slim" in jobs["test-pip-slim"]["if"]
    assert "has_" not in jobs["test-system"]["if"]
    names = list(step["env"])
    for values in itertools.product((False, True), repeat=len(names)):
        verify_preflight(step["run"], dict(zip(names, values, strict=True)))
    print(f"Validated {2 ** len(names)} provider combinations.")


if __name__ == "__main__":
    main()
