"""Public canary for a runner-provisioned, disposable Oracle schema."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

_SCRIPTS = Path(__file__).resolve().parent
_REVISION = rb"[0-9a-f]{12}"
_STAGE_TIMEOUT = 900
_RUNTIME_ENV = ("HOME", "LANG", "LC_ALL", "PATH", "LD_LIBRARY_PATH", "SSL_CERT_FILE", "SSL_CERT_DIR", "TMPDIR")
_STAGE_SCENARIOS = {
    "baseline": ("baseline.write_read",),
    "candidate": ("migration.preserve", "api.retain_recall", "worker.ack_complete"),
    "rollback": ("rollback.read_new", "rollback.write_read"),
}
SCENARIOS = tuple(scenario for scenarios in _STAGE_SCENARIOS.values() for scenario in scenarios)


def _validate_target(url, owner):
    try:
        target = urlsplit(url)
        valid = target.scheme in ("oracle", "oracle+oracledb") and target.username and target.password
    except ValueError:
        valid = False
    if not valid or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_$#]{0,127}", owner):
        raise ValueError("Canary requires an Oracle URL and an unquoted schema owner")


def _run_stage(stage, root, payload):
    env = {key: os.environ[key] for key in _RUNTIME_ENV if key in os.environ}
    env["PYTHONPATH"] = os.pathsep.join(map(str, (root, _SCRIPTS)))
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-P", "-s", str(_SCRIPTS / "adb_canary_stage.py"), stage],
            cwd=root,
            env=env,
            input=json.dumps(payload).encode("ascii"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_STAGE_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Oracle canary stage {stage} timed out") from None
    except OSError:
        raise RuntimeError(f"Could not start Oracle canary stage {stage}") from None
    if result.returncode or not re.fullmatch(_REVISION + rb"\n", result.stdout):
        raise RuntimeError(f"Oracle canary stage {stage} failed")
    return result.stdout.rstrip(b"\n").decode("ascii")


def _checkouts():
    candidate = Path.cwd()
    baseline = Path(os.environ.get("ADB_BASELINE", ""))
    if not baseline.is_absolute():
        raise ValueError("ADB_BASELINE must be an absolute path to the baseline API directory")
    baseline = baseline.resolve()
    if baseline == candidate or any(
        not (root / "hindsight_api" / "__init__.py").is_file() for root in (candidate, baseline)
    ):
        raise ValueError("Canary requires distinct candidate and baseline API checkouts")
    return candidate, baseline


def run(url, owner, emit):
    """Run the canary from the candidate API directory and emit passed scenario names."""
    _validate_target(url, owner)
    candidate, baseline = _checkouts()
    payload = {"url": url, "owner": owner.upper(), "revision": None}
    for stage, root in (("baseline", baseline), ("candidate", candidate), ("rollback", baseline)):
        stage_revision = _run_stage(stage, root, payload)
        if stage == "rollback" and stage_revision != payload["revision"]:
            raise RuntimeError("Oracle canary rollback changed the candidate revision")
        payload = {**payload, "revision": stage_revision}
        for scenario in _STAGE_SCENARIOS[stage]:
            emit(scenario)
