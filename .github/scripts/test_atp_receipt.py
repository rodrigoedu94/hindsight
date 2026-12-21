"""Exercise the same signature and identity checks used by the Actions jobs."""

import base64
import copy
import json
import os
import subprocess
import unittest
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
