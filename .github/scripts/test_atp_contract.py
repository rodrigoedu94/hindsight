"""Mutation tests for the fork's acceptance jobs and executable Python entrypoints."""

import ast
import copy
import re
import unittest
from pathlib import Path

import yaml
from atp_receipt import CASES, ROOT, parse

SHA_EXPR = "${{ github.event.pull_request.head.sha || github.sha }}"
COMMAND = "/usr/bin/python3 -I .github/scripts/atp_receipt.py"
TEST_COMMAND = "/usr/bin/python3 -I -m unittest discover -s .github/scripts -p 'test_atp_*.py'"
FORK = "oracle-integration-fork"
ORACLE = "oracle-integration"
PR = "pr-gate"
RELEASE_JOBS = {
    FORK: {ORACLE: "release"},
    PR: {"atp-evidence": "release"},
    "test": {key: key for key in ("test-api-oracle", "test-python-client-oracle", "test-typescript-client-oracle")},
}
FORBIDDEN = re.compile(r"freepdb1|oracle[ _-]*free|database/free|\bpg0\b|embeddedpostgres|postgres(?:ql)?://", re.I)


class WorkflowLoader(yaml.BaseLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError("duplicate job or workflow key")
        return result


def _require(ok):
    if not ok:
        raise ValueError("ATP acceptance contract changed")


def _workflow(name):
    path = ROOT / ".github/workflows" / (name + ".yml")
    return yaml.load(path.read_text(), Loader=WorkflowLoader)


def _check_evidence(job, scope):
    _require(set(job) - {"name"} == {"runs-on", "timeout-minutes", "permissions", "steps"})
    _require(job["runs-on"] == "ubuntu-latest")
    _require(job["permissions"] == {"contents": "read"})
    checkout, verify = job["steps"]
    _require(
        checkout
        == {
            "name": "Checkout for evidence verification",
            "uses": "actions/checkout@11d5960a326750d5838078e36cf38b85af677262",
            "with": {"ref": SHA_EXPR},
        }
    )
    _require(
        verify
        == {
            "name": "Verify signed Autonomous ATP build and acceptance",
            "env": {
                "ATP_HEAD_SHA": SHA_EXPR,
                "ATP_TRUSTED_KEY": "${{ vars.HINDSIGHT_ATP_PUBLIC_KEY }}",
                "ATP_TARGET_FINGERPRINT": "${{ vars.HINDSIGHT_ATP_TARGET }}",
                "ATP_SCOPE": scope,
            },
            "run": COMMAND,
        }
    )


def _check_required(job):
    _require(job["name"] == "Deterministic Quality Gate")
    _require(job["needs"] == ["atp-evidence"])
    _require(job["if"] == "${{ always() }}")
    _require(set(job) == {"name", "runs-on", "timeout-minutes", "steps", "if", "needs"})
    _require(job["runs-on"] == "ubuntu-latest")
    _require({"name": "Test ATP acceptance contract", "run": TEST_COMMAND} in job["steps"])
    _require(
        job["steps"][-1]
        == {
            "name": "Require the ATP verdict",
            "env": {"ATP_VERDICT": "${{ needs.atp-evidence.result }}"},
            "run": 'test "$ATP_VERDICT" = success',
        }
    )


def check_workflows(workflows):
    for name, scopes in RELEASE_JOBS.items():
        workflow = workflows[name]
        _require(not {"env", "defaults"}.intersection(workflow))
        trigger = workflow["on"]
        _require("workflow_dispatch" in trigger)
        for key, scope in scopes.items():
            _check_evidence(workflow["jobs"][key], scope)
    _require(workflows[FORK]["jobs"][ORACLE]["name"] == "Oracle Integration (Deterministic Fork)")
    _check_required(workflows[PR]["jobs"][PR])
    for name in (FORK, PR):
        triggers = workflows[name]["on"]["pull_request"]
        _require(set(triggers) == {"types"})
        _require({"opened", "synchronize", "reopened", "ready_for_review"} <= set(triggers["types"]))
    _require("labeled" in workflows[FORK]["on"]["pull_request"]["types"])


def check_code(source):
    fields = {ast.Constant: "value", ast.Name: "id", ast.Attribute: "attr", ast.ImportFrom: "module", ast.alias: "name"}
    for node in ast.walk(ast.parse(source)):
        key = fields.get(type(node))
        if key:
            value = getattr(node, key)
            if isinstance(value, str):
                _require(not FORBIDDEN.search(value))


class TestATPContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflows = {k: _workflow(k) for k in RELEASE_JOBS}

    def test_current_entrypoints(self):
        check_workflows(self.workflows)
        for name in ("e2e_oracle_smoke.py", "oracle_atp.py", "oracle_atp_sessions.py"):
            check_code((CASES.parent / name).read_text())
        check_code(Path(__file__).with_name("atp_receipt.py").read_text())

    def test_live_acceptance_has_the_required_behavior(self):
        manifest = parse(CASES.read_bytes())
        critical = {
            "backend": {"test_for_update_skip_locked", "test_concurrent_reads"},
            "indexes": {"test_approx_mode_reads_the_vector_index"},
            "sessions": {
                "test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn[failed]",
                "test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn[cancelled]",
                "test_concurrent_syncs_after_lost_reply_share_one_committed_batch",
                "test_stale_worker_retry_cannot_reopen_finished_or_reclaimed_work",
            },
            "storage": {
                "test_oracle_bulk_archive_round_trip_with_causal_link",
                "test_oracle_archive_large_causal_snapshot",
                "test_oracle_knowledge_bank_operations_and_mcp_e2e",
            },
            "smoke": {"test_bank_retain_recall_and_mental_model"},
        }
        for name, required in critical.items():
            with self.subTest(suite=name):
                self.assertFalse(required - {case.split("::")[-1] for case in manifest[name]})

    def test_mutated_jobs_are_rejected(self):
        for workflow, scopes in RELEASE_JOBS.items():
            for key in scopes:
                for patch in (
                    {"if": "false"},
                    {"continue-on-error": "true"},
                    {"services": {"db": {"image": "registry/database/free"}}},
                    {"needs": ["optional"]},
                ):
                    mutated = copy.deepcopy(self.workflows)
                    mutated[workflow]["jobs"][key].update(patch)
                    with self.subTest(job=key, change=patch), self.assertRaises(ValueError):
                        check_workflows(mutated)

    def test_replacing_receipt_with_a_marker_is_rejected(self):
        for patch in ({"run": "echo passed"}, {"run": "exit 0"}, {"if": "false"}, {"continue-on-error": "true"}):
            mutated = copy.deepcopy(self.workflows)
            mutated[FORK]["jobs"][ORACLE]["steps"][-1].update(patch)
            with self.assertRaises(ValueError):
                check_workflows(mutated)

    def test_required_gate_cannot_skip_or_ignore_a_failed_verifier(self):
        for patch in ({"needs": []}, {"name": "Another gate"}, {"if": "success()"}, {"continue-on-error": "true"}):
            mutated = copy.deepcopy(self.workflows)
            mutated[PR]["jobs"][PR].update(patch)
            with self.assertRaises(ValueError):
                check_workflows(mutated)
        mutated = copy.deepcopy(self.workflows)
        mutated[PR]["jobs"][PR]["steps"].pop()
        with self.assertRaises(ValueError):
            check_workflows(mutated)

    def test_executable_fallbacks_are_rejected_without_matching_docs(self):
        check_code("# no database/free or pg0 fallback allowed")
        for source in (
            "url = 'localhost:1521/FREEPDB1'",
            "image = 'registry/database/free:latest'",
            "url = env.get('URL', 'pg0://local')",
            "from hindsight_api.pg0 import EmbeddedPostgres",
            "engine = EmbeddedPostgres()",
            "start('Oracle Free')",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                check_code(source)
