"""Exercise the same signature and identity checks used by the Actions jobs."""

import base64
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import atp_receipt as gate
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

SHA = "a" * 40
TREE = "b" * 40
IMAGE = "sha256:" + "c" * 64
TARGET = "sha256:" + "d" * 64
OTHER = "sha256:" + "e" * 64
CASES = gate.parse(gate.CASES.read_bytes())


def _ok(names):
    return dict.fromkeys(names, "passed")


def _key(key):
    public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return base64.b64encode(public).decode()


class TestATPReceipt(unittest.TestCase):
    def setUp(self):
        self.issuer = Ed25519PrivateKey.generate()
        self.signer = _key(self.issuer)
        self.build = dict(sha=SHA, tree=TREE, image_digest=IMAGE, vm_sha="f" * 40)
        self.run = dict(
            **self.build,
            target=TARGET,
            service="OLTP",
            engine="Oracle AI Database 26ai Enterprise Edition",
            version="23.26.4.1.0",
            baseline_digest=OTHER,
            alembic="123456789abc",
            scenarios=_ok(gate.SCENARIOS),
            suites={name: _ok(cases) for name, cases in CASES.items()},
            cleanup={name: dict(users=0, objects=0) for name in [*CASES, "canary"]},
        )

    def signed(self, kind, data):
        signature = self.issuer.sign(gate.message(kind, data))
        return dict(payload=data, signature=base64.b64encode(signature).decode())

    def envelope(self, run=None):
        acceptance = self.signed("acceptance", self.run if run is None else run)
        return json.dumps(dict(build=self.signed("build", self.build), acceptance=acceptance))

    def verify(self, raw, **options):
        trust = gate.Trust(self.signer, TARGET, SHA, TREE, options.pop("digest", None))
        return gate.verify(raw, trust, CASES, **options)

    def test_valid_signed_pair_is_reusable_only_for_the_exact_build(self):
        raw = self.envelope()
        self.assertEqual(self.verify(raw, digest=IMAGE), self.run)
        self.assertEqual(self.verify(raw), self.run)
        with self.assertRaises(ValueError):
            self.verify(raw, digest=OTHER)

    def test_caller_cannot_replace_the_verification_key(self):
        raw = self.envelope()
        self.signer = _key(Ed25519PrivateKey.generate())
        with self.assertRaises(InvalidSignature):
            self.verify(raw)

    def test_unsigned_missing_or_edited_proof_fails(self):
        raw = self.envelope()
        for invalid in ("", "{}", json.dumps(self.run), raw.replace(SHA, TREE), raw.replace("passed", "skip")):
            with self.subTest(length=len(invalid)), self.assertRaises((KeyError, ValueError, InvalidSignature)):
                self.verify(invalid)
        with self.assertRaises(ValueError):
            self.verify('{"build":{},' + raw[1:])

    def test_signed_wrong_context_fails(self):
        for key, value in (
            ("sha", TREE),
            ("tree", SHA),
            ("vm_sha", SHA),
            ("image_digest", OTHER),
            ("target", OTHER),
            ("service", "DW"),
            ("engine", "Oracle Database Free"),
            ("version", ""),
            ("alembic", None),
            ("baseline_digest", IMAGE),
        ):
            with self.subTest(key=key), self.assertRaises((TypeError, ValueError)):
                self.verify(self.envelope({**self.run, key: value}))
        self.build["sha"] = self.run["sha"] = TREE
        with self.assertRaises(ValueError):
            self.verify(self.envelope())

    def test_squash_requires_its_own_signed_pair_even_with_the_same_tree(self) -> None:
        head_note = self.envelope()
        squash = "1" * 40
        for tree in (TREE, "2" * 40):
            trust = gate.Trust(self.signer, TARGET, squash, tree, digest=IMAGE, vm_sha=self.build["vm_sha"])
            self.build.update(sha=squash, tree=tree)
            self.run.update(self.build)
            exact = self.envelope()
            with self.subTest(tree=tree):
                self.assertEqual(gate.verify(exact, trust, CASES), self.run)
                for invalid in (head_note, self.envelope({**self.run, "sha": SHA})):
                    with self.assertRaises(ValueError):
                        gate.verify(invalid, trust, CASES)
                with self.assertRaises(InvalidSignature):
                    gate.verify(exact.replace("passed", "skipped"), trust, CASES)

    def test_signed_skips_renamed_cases_and_residual_objects_fail(self):
        for status in ("xfail", "skipped", "failed", "pending", "missing", "substitution"):
            run = copy.deepcopy(self.run)
            results = run["suites"]["sessions"]
            case = next(iter(results))
            del results[case]
            if status == "substitution":
                results["unrelated"] = "passed"
            elif status != "missing":
                results[case] = status
            with self.subTest(status=status), self.assertRaises(ValueError):
                self.verify(self.envelope(run))
        for field in ("users", "objects"):
            run = copy.deepcopy(self.run)
            run["cleanup"]["canary"][field] = 1
            with self.assertRaises(ValueError):
                self.verify(self.envelope(run))

    def test_each_release_scenario_is_individually_required(self):
        for name in gate.SCENARIOS:
            run = copy.deepcopy(self.run)
            del run["scenarios"][name]
            with self.subTest(scenario=name), self.assertRaises(ValueError):
                self.verify(self.envelope(run))

    def test_full_api_and_client_suites_need_independent_reports(self):
        for scope, command in gate.FULL_SUITES.items():
            with self.subTest(scope=scope), self.assertRaises(KeyError):
                self.verify(self.envelope(), scope=scope)
            report = dict(
                command=command,
                report_digest=OTHER,
                skipped=0,
                failed=0,
                selected=["full-suite-case"],
                results={"full-suite-case": "passed"},
            )
            run = {**self.run, "full_suites": {scope: report}}
            self.verify(self.envelope(run), scope=scope)
            for field, wrong in (("selected", []), ("command", ["true"]), ("failed", 1), ("skipped", 1)):
                with self.subTest(scope=scope, field=field), self.assertRaises(ValueError):
                    self.verify(
                        self.envelope({**self.run, "full_suites": {scope: {**report, field: wrong}}}), scope=scope
                    )

    def test_trusted_manifest_is_a_floor_and_the_candidate_is_data(self):
        extended = copy.deepcopy(CASES)
        extended["sessions"].append("test_session.py::test_new_case")
        with patch.object(gate, "_git", return_value=json.dumps(extended).encode()) as git:
            self.assertEqual(gate.candidate_cases(SHA), extended)
            git.assert_called_once_with("cat-file", "blob", f"{SHA}:hindsight-api-slim/tests/atp_cases.json")
        with self.assertRaises(ValueError):
            gate.verify(self.envelope(), gate.Trust(self.signer, TARGET, SHA, TREE), extended)
        self.run["suites"]["sessions"] = _ok(extended["sessions"])
        self.assertEqual(gate.verify(self.envelope(), gate.Trust(self.signer, TARGET, SHA, TREE), extended), self.run)

    def test_missing_candidate_manifest_never_uses_the_trusted_copy(self):
        with patch.object(gate, "_git", side_effect=subprocess.CalledProcessError(128, ["git", "cat-file"])):
            with self.assertRaises(subprocess.CalledProcessError):
                gate.candidate_cases(SHA)

    def test_a_candidate_cannot_narrow_or_corrupt_the_required_manifest(self):
        for mutation in ("drop-suite", "drop-case", "bad-type", "duplicates", "empty"):
            candidate = copy.deepcopy(CASES)
            if mutation == "drop-suite":
                del candidate["sessions"]
            elif mutation == "drop-case":
                candidate["sessions"].pop()
            elif mutation == "bad-type":
                candidate["extra"] = "not a test list"
            elif mutation == "duplicates":
                candidate["sessions"].append(candidate["sessions"][0])
            else:
                candidate["extra"] = []
            with (
                self.subTest(mutation=mutation),
                patch.object(gate, "_git", return_value=json.dumps(candidate).encode()),
            ):
                with self.assertRaises(ValueError):
                    gate.candidate_cases(SHA)

    def test_all_client_evidence_is_required_for_the_full_gate(self):
        suites = {}
        for scope, command in gate.FULL_SUITES.items():
            suites[scope] = dict(
                command=command, report_digest=OTHER, selected=["one"], results=_ok(["one"]), skipped=0, failed=0
            )
        self.run["full_suites"] = suites
        self.assertEqual(self.verify(self.envelope(), scope="all"), self.run)
        for scope in suites:
            with self.subTest(omitted=scope), self.assertRaises(KeyError):
                incomplete = {k: v for k, v in suites.items() if k != scope}
                self.verify(self.envelope({**self.run, "full_suites": incomplete}), scope="all")

    def test_default_verifier_ignores_candidate_code_and_checks_its_actual_manifest(self):
        with tempfile.TemporaryDirectory() as sandbox:
            root = Path(sandbox)
            source, verifier = root / "source", root / "trusted"
            env = dict(PATH="/usr/bin:/bin", HOME=sandbox, GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")

            def git(*args, cwd=source, data=None):
                return subprocess.check_output(
                    ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
                    cwd=cwd,
                    env=env,
                    text=True,
                    input=data,
                    stderr=subprocess.DEVNULL,
                    timeout=20,
                ).strip()

            script = Path(".github/scripts/atp_receipt.py")
            manifest = gate.CASES.relative_to(gate.ROOT)
            (source / script).parent.mkdir(parents=True)
            (source / manifest).parent.mkdir(parents=True)
            git("init", "-q", "-b", "trusted")
            (source / script).write_bytes(Path(gate.__file__).read_bytes())
            (source / manifest).write_bytes(gate.CASES.read_bytes())
            git("add", "--", str(script), str(manifest))
            git("commit", "-qm", "trusted verifier")
            git("clone", "-q", "--no-local", str(source), str(verifier), cwd=root)
            git("switch", "-qc", "candidate")
            (source / script).write_text("raise SystemExit(0)\\n")
            extended = copy.deepcopy(CASES)
            extended["sessions"].append("test_new.py::test_candidate")
            (source / manifest).write_text(json.dumps(extended))
            git("add", "--", str(script), str(manifest))
            git("commit", "-qm", "candidate with a different verifier and manifest")
            head, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
            git("fetch", "--no-tags", "--no-recurse-submodules", "--depth=1", "origin", head, cwd=verifier)
            self.build.update(sha=head, tree=tree)
            self.run.update(self.build)
            env.update(
                ATP_HEAD_SHA=head, ATP_TRUSTED_KEY=self.signer, ATP_TARGET_FINGERPRINT=TARGET, ATP_SCOPE="release"
            )

            def check(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [sys.executable, "-I", str(script), *args],
                    env=env,
                    cwd=verifier,
                    timeout=25,
                    capture_output=True,
                    text=True,
                )

            self.assertNotEqual(check().returncode, 0)
            git("notes", "--ref=" + gate.NOTES, "add", "-m", "unrelated", "HEAD^")
            missing = check()
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn(f"Sem nota ATP para {head}", missing.stderr)
            git("notes", "--ref=" + gate.NOTES, "add", "-F", "-", head, data=self.envelope())
            self.assertNotEqual(check().returncode, 0)
            self.run["suites"]["sessions"] = _ok(extended["sessions"])
            git("notes", "--ref=" + gate.NOTES, "edit", "-F", "-", head, data=self.envelope())
            result = check()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(head, result.stdout)
            self.assert_integrated_pins(check, git("notes", "--ref=" + gate.NOTES, "list", head))
            self.assertEqual((verifier / script).read_bytes(), Path(gate.__file__).read_bytes())
            self.assertEqual(git("status", "--porcelain", cwd=verifier), "")

    def assert_integrated_pins(self, check: Callable[..., subprocess.CompletedProcess[str]], note: str) -> None:
        vm = self.build["vm_sha"]
        pinned = check("--integrated", vm, IMAGE)
        self.assertEqual(pinned.returncode, 0, pinned.stderr)
        for identity in (self.build["tree"], vm, IMAGE, note):
            self.assertIn(identity, pinned.stdout)
        for pins in ((vm, OTHER), (SHA, IMAGE), (vm,), ()):
            with self.subTest(pins=pins):
                self.assertNotEqual(check("--integrated", *pins).returncode, 0)

    def test_missing_remote_note_or_pin_cannot_be_a_pass(self):
        env = dict(ATP_HEAD_SHA=SHA, ATP_TRUSTED_KEY=self.signer, ATP_TARGET_FINGERPRINT=TARGET, ATP_SCOPE="release")
        err = subprocess.CalledProcessError(1, "git")
        with patch.dict(os.environ, env, clear=True), patch.object(gate, "_git", side_effect=[TREE.encode(), err]):
            with self.assertRaises(subprocess.CalledProcessError):
                gate.verify_head()
        del env["ATP_TRUSTED_KEY"]
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(gate, "_git", side_effect=[TREE.encode(), b"", self.envelope()]),
        ):
            with self.assertRaises(KeyError):
                gate.verify_head()
