"""Offline verifier for the two signed statements issued by the trusted ATP runner."""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "hindsight-api-slim/tests/atp_cases.json"
NOTES = "refs/notes/hindsight-atp-v1"
SHA = r"[0-9a-f]{40}"
DIGEST = r"sha256:[0-9a-f]{64}"
SCENARIOS = (
    "baseline.write_read",
    "migration.preserve",
    "api.retain_recall",
    "worker.ack_complete",
    "session.fail_retry_once",
    "curation.runtime_restore",
    "rollback.read_new",
    "rollback.write_read",
    "client.python",
    "client.typescript",
    "ui.health",
)
# The three additional CI jobs cover entire suites, beyond fork acceptance.
FULL_SUITES = {
    "test-api-oracle": ["uv", "run", "pytest", "tests", "-v", "-m", "oracle", "-n0"],
    "test-python-client-oracle": ["uv", "run", "pytest", "tests", "-v", "-n0", "--timeout", "960"],
    "test-typescript-client-oracle": ["npm", "test"],
}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=_unique)


def _expect(actual, expected):
    if actual != expected or type(actual) is not type(expected):
        raise ValueError("ATP evidence mismatch")


def _match(pattern, value):
    if not re.fullmatch(pattern, value):
        raise ValueError("Invalid ATP evidence format")
    return value


def message(kind, data):
    body = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"hindsight/atp/v1/{kind}\n{body}".encode()


def _signed(envelope, key, kind):
    entry = envelope[kind]
    payload = entry["payload"]
    key.verify(base64.b64decode(entry["signature"], validate=True), message(kind, payload))
    return payload


def _passed(names, results):
    if not names or len(set(names)) != len(names):
        raise ValueError("Invalid ATP case list")
    _expect(results, {case: "passed" for case in names})


def _validate_database(receipt, target):
    _expect(receipt["target"], _match(DIGEST, target))
    _expect(receipt["service"], "OLTP")
    _match(r"Oracle (?:AI )?Database [0-9]+ai Enterprise Edition", receipt["engine"])
    _match(r"[0-9]+(?:\.[0-9]+){3,5}", receipt["version"])
    _match(r"[a-f0-9]{12}", receipt["alembic"])
    _match(DIGEST, receipt["baseline_digest"])
    if receipt["baseline_digest"] == receipt["image_digest"]:
        raise ValueError("Rollback must use a different image")


def _validate_cases(receipt, required):
    _expect(set(required), {"backend", "indexes", "sessions", "storage", "smoke"})
    _expect(set(receipt["suites"]), set(required))
    for suite, cases in required.items():
        _passed(cases, receipt["suites"][suite])
    _passed(SCENARIOS, receipt["scenarios"])
    expected = set(required) | {"canary"}
    _expect(set(receipt["cleanup"]), expected)
    for result in receipt["cleanup"].values():
        _expect(result["users"], 0)
        _expect(result["objects"], 0)


def _validate_full_suite(receipt, scope):
    report = receipt["full_suites"][scope]
    _expect(report["command"], FULL_SUITES[scope])
    _match(DIGEST, report["report_digest"])
    _expect(report["skipped"], 0)
    _expect(report["failed"], 0)
    _passed(report["selected"], report["results"])


@dataclass(frozen=True)
class Trust:
    signer: str
    target: str
    sha: str
    tree: str
    digest: str | None = None
    vm_sha: str | None = None


def verify(raw, trust: Trust, required, *, scope="release"):
    key = Ed25519PublicKey.from_public_bytes(base64.b64decode(trust.signer, validate=True))
    envelope = parse(raw)
    build = _signed(envelope, key, "build")
    _expect(build["sha"], _match(SHA, trust.sha))
    _expect(build["tree"], _match(SHA, trust.tree))
    _match(SHA, build["vm_sha"])
    _match(DIGEST, build["image_digest"])
    if trust.digest is not None:
        _expect(build["image_digest"], _match(DIGEST, trust.digest))
    if trust.vm_sha is not None:
        _expect(build["vm_sha"], _match(SHA, trust.vm_sha))
    receipt = _signed(envelope, key, "acceptance")
    for field in ("sha", "tree", "image_digest", "vm_sha"):
        _expect(receipt[field], build[field])
    _validate_database(receipt, trust.target)
    _validate_cases(receipt, required)
    if scope == "all":
        for suite in FULL_SUITES:
            _validate_full_suite(receipt, suite)
    elif scope != "release":
        _validate_full_suite(receipt, scope)
    return receipt


def _git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, timeout=45).strip()


def _case_names(names):
    if not isinstance(names, list) or not names:
        raise ValueError("Invalid ATP case list")
    unique = {_match(r".+", name) for name in names}
    if len(names) != len(unique):
        raise ValueError("Duplicate ATP case name")
    return unique


def candidate_cases(sha):
    """Read the candidate as data. The trusted checkout sets the minimum coverage."""
    path = CASES.relative_to(ROOT).as_posix()
    manifest = parse(_git("cat-file", "blob", f"{_match(SHA, sha)}:{path}"))
    if not isinstance(manifest, dict):
        raise ValueError("Invalid ATP manifest")
    suites = {suite: _case_names(names) for suite, names in manifest.items()}
    for suite, names in parse(CASES.read_bytes()).items():
        if not _case_names(names).issubset(suites.get(suite, set())):
            raise ValueError("Candidate reduced required ATP coverage")
    return manifest


class MissingNote(ValueError):
    pass


def _note_id(sha: str) -> str:
    _git("fetch", "--no-tags", "--no-recurse-submodules", "origin", f"{NOTES}:{NOTES}")
    try:
        return _match(SHA, _git("notes", f"--ref={NOTES}", "list", sha).decode("ascii"))
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 1:
            raise MissingNote(f"Sem nota ATP para {sha} em {NOTES}.") from exc
        raise


def verify_head(*, vm_sha: str | None = None, digest: str | None = None) -> None:
    sha = _match(SHA, os.environ["ATP_HEAD_SHA"])
    tree = _git("rev-parse", "--verify", f"{sha}^{{tree}}").decode("ascii")
    trust = Trust(os.environ["ATP_TRUSTED_KEY"], os.environ["ATP_TARGET_FINGERPRINT"], sha, tree, digest, vm_sha)
    note = _note_id(sha)
    result = verify(
        _git("cat-file", "blob", note),
        trust,
        candidate_cases(sha),
        scope=os.environ["ATP_SCOPE"],
    )
    print(f"Verified ATP | {sha} | {result['image_digest']} | {result['engine']} {result['version']}")
    print(f"Árvore {tree} | ai-vm {result['vm_sha']} | nota {note}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--integrated",
        nargs=2,
        metavar=("VM_SHA", "IMAGE_DIGEST"),
        default=(None, None),
        help="Exigir a revisão do ai-vm e o digest OCI escolhidos para o commit integrado.",
    )
    vm_sha, digest = parser.parse_args().integrated
    try:
        verify_head(vm_sha=vm_sha, digest=digest)
    except MissingNote as exc:
        print(f"::error::{exc}", file=sys.stderr)
        sys.exit(1)
    except (OSError, subprocess.SubprocessError, InvalidSignature, ValueError, KeyError, TypeError) as exc:
        print(
            f"::error::ATP release blocked ({type(exc).__name__}). Check trusted build and acceptance evidence.",
            file=sys.stderr,
        )
        sys.exit(1)
