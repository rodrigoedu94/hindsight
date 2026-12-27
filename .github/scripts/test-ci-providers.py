# /// script
# requires-python = ">=3.11"
# dependencies = ["pydantic==2.12.5", "pyyaml==6.0.3"]
# ///
"""Run the workflow preflight with synthetic presence flags (LIN-657, Codex Astra, updated 2026-12-27 01:40 UTC)."""

import itertools
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from pydantic import BaseModel

WORKFLOW = Path(__file__).parents[1] / "workflows" / "test.yml"
PROVIDERS = {
    "vertexai": "VERTEXAI",
    "gemini": "GEMINI",
    "openai": "OPENAI",
    "groq": "GROQ",
    "bedrock": "BEDROCK",
    "litellmrouter": "OPENAI",
}


class MatrixEntry(BaseModel, strict=True, extra="forbid"):
    provider: str
    model: str
    api_key_secret: str | None = None


class Preflight(BaseModel, strict=True, extra="forbid"):
    inference: bool
    vision: bool
    core: bool
    slim: bool
    judge: bool
    matrix: list[MatrixEntry]


def run_preflight(source: str, names: list[str], available: set[str]) -> Preflight:
    with TemporaryDirectory() as directory:
        output = Path(directory) / "output"
        summary = Path(directory) / "summary"
        result = subprocess.run(
            [sys.executable, "-I", "-c", source],
            cwd=directory,
            env={
                **{name: json.dumps(name in available) for name in names},
                "GITHUB_OUTPUT": str(output),
                "GITHUB_STEP_SUMMARY": str(summary),
            },
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        pairs = (line.split("=", 1) for line in output.read_text().splitlines())
        missing = set(names) - available
        if missing:
            assert "::warning::" in result.stdout
            assert all(key in summary.read_text() for key in missing)
        return Preflight.model_validate({name: json.loads(value) for name, value in pairs})


def verify_preflight(actual: Preflight, available: set[str]) -> None:
    inference = "INFERENCE" in available
    vision = inference and "VERTEXAI" in available
    judge = "GEMINI" in available
    assert actual.inference == inference
    assert actual.vision == vision
    assert actual.core == (vision and judge)
    assert actual.slim == (inference and "COHERE" in available)
    assert actual.judge == judge
    expected = [name for name, key in PROVIDERS.items() if judge and key in available]
    assert sorted(case.provider for case in actual.matrix) == sorted(expected)


def main() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    step = jobs["detect-changes"]["steps"][0]
    assert step["id"] == "providers"
    assert "github.event.pull_request.head.repo.full_name == github.repository" in step["if"]
    assert "has_vision" in jobs["test-pip-slim"]["if"]
    assert "has_slim" in jobs["test-pip-slim"]["if"]
    assert "has_" not in jobs["test-system"]["if"]
    names = list(step["env"])
    assert set(names) == {"INFERENCE", "COHERE", *PROVIDERS.values()}
    for values in itertools.product((False, True), repeat=len(names)):
        available = set(itertools.compress(names, values))
        verify_preflight(run_preflight(step["run"], names, available), available)
    print(f"Validated {2 ** len(names)} provider combinations.")


if __name__ == "__main__":
    main()
