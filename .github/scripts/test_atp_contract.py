"""Mutation tests for the fork's acceptance jobs and executable Python entrypoints."""

import ast
import copy
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml
from atp_receipt import CASES, ROOT, parse

SHA_EXPR = "${{ github.event.pull_request.head.sha || github.sha }}"
TRUSTED_REF = "refs/heads/${{ github.event.repository.default_branch }}"
VERIFY_SHA = "${{ github.event.workflow_run.head_sha }}"
VERIFY_SCOPE = "${{ steps.candidate.outputs.scope }}"
PR_RUN = (
    "${{ github.event.workflow_run.event == 'pull_request' && "
    "github.event.workflow_run.path == '.github/workflows/pr-gate.yml' }}"
)
PUBLISH_IF = "${{ always() && needs.candidate.outputs.scope && vars.HINDSIGHT_ATP_STATUS_ENABLED == 'true' }}"
FETCH = 'git fetch --no-tags --no-recurse-submodules --depth=1 origin "$ATP_HEAD_SHA"\n'
CONTAINER = (
    'if [[ "$GITHUB_EVENT_NAME" == pull_request && -f .github/scripts/adb_verdict.py ]]; then\n'
    "  /usr/bin/python3 -I .github/scripts/adb_verdict.py\n"
)
POST_MERGE = (
    'elif [[ "$GITHUB_EVENT_NAME" == push && "$GITHUB_REF" == "refs/heads/$ADB_BRANCH" ]]; then\n'
    '  test "$(git rev-parse HEAD)" = "$ATP_HEAD_SHA"\n'
    '  echo "Post-merge checks on the default branch, no PR verdict"\n'
)
RECEIPT = "else\n  /usr/bin/python3 -I .github/scripts/atp_receipt.py\nfi\n"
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


def _check_evidence(job, scope, *, post_merge=False):
    _require(set(job) - {"name"} == {"runs-on", "timeout-minutes", "permissions", "steps"})
    _require(job["runs-on"] == "ubuntu-latest")
    _require(job["permissions"] == {"contents": "read", "actions": "read"})
    _require(job["timeout-minutes"] == "95")
    checkout, verify = job["steps"]
    _require(
        checkout
        == {
            "name": "Checkout for evidence verification",
            "uses": "actions/checkout@11d5960a326750d5838078e36cf38b85af677262",
            "with": {"ref": TRUSTED_REF, "persist-credentials": "false"},
        }
    )
    _require(
        verify
        == {
            "name": "Verify Oracle evidence for this revision",
            "env": {
                "GH_TOKEN": "${{ github.token }}",
                "ADB_BRANCH": "${{ github.event.repository.default_branch }}",
                "ATP_HEAD_SHA": SHA_EXPR,
                "ATP_TRUSTED_KEY": "${{ vars.HINDSIGHT_ATP_PUBLIC_KEY }}",
                "ATP_TARGET_FINGERPRINT": "${{ vars.HINDSIGHT_ATP_TARGET }}",
                "ATP_SCOPE": scope,
            },
            "run": FETCH + CONTAINER + (POST_MERGE if post_merge else "") + RECEIPT,
        }
    )


def _check_trusted_verifier(job: dict) -> None:
    job = copy.deepcopy(job)
    _require(job.pop("if", None) == PR_RUN)
    _require(job.pop("outputs", None) == {"scope": VERIFY_SCOPE})
    _require(job["permissions"].pop("pull-requests", None) == "read")
    _require(
        job["steps"].pop(0)
        == {
            "name": "Confirm the open pull request and its target",
            "id": "candidate",
            "uses": "actions/github-script@3a2844b7e9c422d3c10d287c895573f7108da1b3",
            "with": {"script": CONFIRM_TARGET},
        }
    )
    _require(
        job
        == {
            "steps": [],
            "name": "Confirm candidate",
            "runs-on": "ubuntu-latest",
            "timeout-minutes": "5",
            "permissions": {"contents": "read"},
        }
    )


def _check_app_token(job):
    _require(set(job) == {"name", "needs", "if", "runs-on", "timeout-minutes", "environment", "steps"})
    _require(job["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] == "5")
    _require(job["environment"] == {"name": "hindsight-atp-status", "deployment": "false"})
    token, report = job["steps"]
    _require(set(token) == {"name", "id", "uses", "with"} and token["id"] == "app")
    _require(token["uses"] == "actions/create-github-app-token@acaece7d8da19e4b5d04e168913c70a76932682e")
    _require(
        token["with"]
        == {
            "client-id": "${{ vars.HINDSIGHT_ATP_STATUS_CLIENT_ID }}",
            "private-key": "${{ secrets.HINDSIGHT_ATP_STATUS_PRIVATE_KEY }}",
            "permission-statuses": "write",
        }
    )
    _require(set(report) == {"name", "uses", "env", "with"})
    _require(report["uses"] == "actions/github-script@3a2844b7e9c422d3c10d287c895573f7108da1b3")
    _require(set(report["with"]) == {"github-token", "script"})
    _require(report["with"]["github-token"] == "${{ steps.app.outputs.token }}")
    return report


def _check_publisher(job):
    report = _check_app_token(job)
    _require(job["needs"] == ["candidate", "verify"])
    _require(job["if"] == PUBLISH_IF)
    _require(
        report["env"]
        == {"VERDICT": "${{ needs.verify.result }}", "ATP_REQUIRED_SCOPE": "${{ needs.candidate.outputs.scope }}"}
    )
    _require(report["with"]["script"] == PUBLISH_STATUS)


CONFIRM_TARGET = """const run = context.payload.workflow_run
const pulls = await github.paginate(github.rest.pulls.list, {
  ...context.repo, state: "open", per_page: 100,
})
const targets = new Set(pulls.filter(pr =>
  pr.state === "open" && pr.head.sha === run.head_sha &&
  pr.head.repo?.id === run.head_repository.id && pr.base.repo.id === context.payload.repository.id &&
  ["oracle-26ai", "main"].includes(pr.base.ref)
).map(pr => pr.base.ref))
if (targets.size !== 1) throw new Error("O SHA precisa de um único destino de PR confirmado")
core.setOutput("scope", targets.has("main") ? "all" : "release")
"""

PUBLISH_STATUS = """const run = context.payload.workflow_run
const scope = process.env.ATP_REQUIRED_SCOPE === "all" ? "full" : "release"
await github.rest.repos.createCommitStatus({
  ...context.repo,
  sha: run.head_sha,
  state: process.env.VERDICT === "success" ? "success" : "failure",
  context: "Hindsight ADB / " + scope,
  target_url: process.env.GITHUB_SERVER_URL + "/" + process.env.GITHUB_REPOSITORY + "/actions/runs/" + context.runId,
})
"""

PUBLISH_DEPLOY = """await github.rest.repos.createCommitStatus({
  ...context.repo,
  sha: process.env.ATP_HEAD_SHA,
  state: "success",
  context: "Hindsight ATP / release",
  description: "ai-vm " + process.env.VM_SHA.slice(0, 12) + " | " + process.env.IMAGE_DIGEST,
  target_url: process.env.GITHUB_SERVER_URL + "/" + process.env.GITHUB_REPOSITORY + "/actions/runs/" + context.runId,
})
"""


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
            "name": "Require the Oracle verdict",
            "env": {"ORACLE_VERDICT": "${{ needs.atp-evidence.result }}"},
            "run": 'test "$ORACLE_VERDICT" = success',
        }
    )


def check_workflows(workflows):
    for name, scopes in RELEASE_JOBS.items():
        workflow = workflows[name]
        _require(not {"env", "defaults"}.intersection(workflow))
        trigger = workflow["on"]
        _require("workflow_dispatch" in trigger)
        for key, scope in scopes.items():
            _check_evidence(workflow["jobs"][key], scope, post_merge=name == PR)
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

    def test_privileged_workflow_runs_only_the_default_branch_verifier(self):
        trusted = _workflow("trusted-atp")
        _require(set(trusted) == {"name", "run-name", "on", "permissions", "jobs", "concurrency"})
        self.assertEqual(trusted["on"], {"workflow_run": {"workflows": ["pr-gate"], "types": ["in_progress"]}})
        self.assertEqual(trusted["concurrency"], {"group": "trusted-atp-" + VERIFY_SHA, "cancel-in-progress": "false"})
        _require(trusted["permissions"] == {})
        jobs = trusted["jobs"]
        _require(set(jobs) == {"candidate", "verify", "publish"})
        _check_trusted_verifier(jobs["candidate"])
        self.assertEqual(
            jobs["verify"],
            {
                "needs": "candidate",
                "permissions": {"contents": "read"},
                "uses": "./.github/workflows/oracle-adb-free.yml",
                "with": {"candidate": VERIFY_SHA},
            },
        )
        adb = _workflow("oracle-adb-free")["jobs"]
        self.assertEqual(adb["isolated"]["strategy"]["fail-fast"], "false")
        self.assertEqual(adb["compare"]["needs"], ["manifest", "isolated"])
        self.assertIn('test "${{ needs.isolated.result }}" = success', adb["compare"]["steps"][0]["run"])
        self.assertIn('adb_compare.py --merge "$ADB_SHA" reports', adb["compare"]["steps"][-1]["run"])
        require_app = adb["compare"]["steps"][-2]
        self.assertEqual(
            require_app["if"], "github.event_name == 'workflow_run' && vars.HINDSIGHT_ATP_STATUS_ENABLED != 'true'"
        )
        self.assertTrue(require_app["run"].endswith("exit 1\n"))
        _check_publisher(jobs["publish"])

    def test_rejects_candidate_checkout_or_any_extra_verification_step(self):
        for workflow, scopes in RELEASE_JOBS.items():
            for key, scope in scopes.items():
                job = copy.deepcopy(self.workflows[workflow]["jobs"][key])
                job["steps"][0]["with"]["ref"] = SHA_EXPR
                with self.subTest(job=key), self.assertRaises(ValueError):
                    _check_evidence(job, scope, post_merge=workflow == PR)
        job = _workflow("trusted-atp")["jobs"]["candidate"]
        job["steps"].append({"run": "echo unexpected"})
        with self.assertRaises(ValueError):
            _check_trusted_verifier(job)

    def test_push_checks_cover_only_the_permanent_branches(self):
        self.assertEqual(self.workflows[PR]["on"]["push"], {"branches": ["main", "oracle-26ai", "deploy/**"]})

    def test_only_default_branch_push_can_omit_oracle_evidence(self):
        branch = "oracle-26ai"
        command = self.workflows[PR]["jobs"]["atp-evidence"]["steps"][1]["run"]
        command = command.removeprefix(FETCH).replace("$(git rev-parse HEAD)", "current")
        command = command.replace("/usr/bin/python3 -I .github/scripts/", "echo ")
        for event, ref, head, expected in (
            ("pull_request", "refs/pull/140/merge", "candidate", "adb_verdict.py"),
            ("workflow_dispatch", "refs/heads/feature", "candidate", "atp_receipt.py"),
            ("workflow_dispatch", f"refs/heads/{branch}", "current", "atp_receipt.py"),
            ("push", "refs/heads/deploy/other", "candidate", "atp_receipt.py"),
            ("push", f"refs/heads/{branch}", "current", "Post-merge checks"),
            ("push", f"refs/heads/{branch}", "stale", None),
        ):
            env = {"GITHUB_EVENT_NAME": event, "GITHUB_REF": ref, "ADB_BRANCH": branch, "ATP_HEAD_SHA": head}
            with self.subTest(event=event, ref=ref, head=head):
                result = subprocess.run(["bash", "-ec", command], cwd=ROOT, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, int(expected is None))
                self.assertTrue(result.stdout.startswith(expected) if expected else not result.stdout)

    def test_rejects_removing_the_receipt_fallback(self):
        for name, scopes in RELEASE_JOBS.items():
            for key, scope in scopes.items():
                job = copy.deepcopy(self.workflows[name]["jobs"][key])
                step = job["steps"][1]
                step["run"] = step["run"].replace(RECEIPT, "fi\n")
                with self.subTest(job=key), self.assertRaises(ValueError):
                    _check_evidence(job, scope, post_merge=name == PR)

    def test_publisher_requires_opt_in_and_reports_failed_verifications(self):
        job = _workflow("trusted-atp")["jobs"]["publish"]
        for condition in ("${{ always() }}", "${{ vars.HINDSIGHT_ATP_STATUS_ENABLED == 'true' }}", "false"):
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                _check_publisher({**job, "if": condition})

    def test_no_publisher_checkout_or_unconditional_success(self):
        job = _workflow("trusted-atp")["jobs"]["publish"]
        modified = copy.deepcopy(job)
        modified["steps"].insert(0, {"uses": "actions/checkout@v4"})
        with self.assertRaises(ValueError):
            _check_publisher(modified)
        for field, replacement in (("run.head_sha", "context.sha"), ('"failure"', '"success"')):
            mutated = copy.deepcopy(job)
            mutated["steps"][1]["with"]["script"] = PUBLISH_STATUS.replace(field, replacement)
            with self.subTest(field=field), self.assertRaises(ValueError):
                _check_publisher(mutated)

    def test_deploy_status_needs_a_verified_receipt_from_the_default_branch(self):
        deploy = _workflow("deploy-atp")
        self.assertEqual(set(deploy["on"]), {"workflow_dispatch"})
        self.assertEqual(deploy["permissions"], {})
        self.assertEqual(set(deploy["jobs"]), {"verify", "publish"})
        verify, publish = deploy["jobs"]["verify"], deploy["jobs"]["publish"]
        default_branch = "${{ github.ref == format('refs/heads/{0}', github.event.repository.default_branch) }}"
        self.assertEqual(verify["if"], default_branch)
        self.assertEqual(verify["permissions"], {"contents": "read"})
        self.assertNotIn("environment", verify)
        checkout, check = verify["steps"]
        self.assertEqual(
            checkout["with"], {"ref": "${{ github.sha }}", "fetch-depth": "0", "persist-credentials": "false"}
        )
        self.assertNotIn("continue-on-error", check)
        report = _check_app_token(publish)
        self.assertEqual(publish["needs"], "verify")
        self.assertEqual(
            publish["if"],
            "${{ needs.verify.result == 'success' && vars.HINDSIGHT_ATP_STATUS_ENABLED == 'true' }}",
        )
        self.assertEqual(
            report["env"],
            {
                "ATP_HEAD_SHA": "${{ inputs.candidate }}",
                "VM_SHA": "${{ inputs.vm_sha }}",
                "IMAGE_DIGEST": "${{ inputs.image_digest }}",
            },
        )
        self.assertEqual(report["with"]["script"], PUBLISH_DEPLOY)

    def test_deploy_check_refuses_commits_outside_the_default_branch(self):
        command = _workflow("deploy-atp")["jobs"]["verify"]["steps"][1]["run"]
        command = command.replace("/usr/bin/python3 -I .github/scripts/", "echo ")
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        with tempfile.TemporaryDirectory() as repo:

            def git(*args):
                return subprocess.check_output(["git", *identity, *args], cwd=repo, text=True).strip()

            git("init", "-q", "-b", "main")
            git("commit", "-q", "--allow-empty", "-m", "integrated")
            integrated = git("rev-parse", "HEAD")
            stray = git("commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "stray")
            git("commit", "-q", "--allow-empty", "-m", "tip")
            vm, digest = "b" * 40, "sha256:" + "c" * 64
            for sha, vm_sha, image, accepted in (
                (integrated, vm, digest, True),
                (git("rev-parse", "HEAD"), vm, digest, True),
                (stray, vm, digest, False),
                ("d" * 40, vm, digest, False),
                (integrated[:12], vm, digest, False),
                ("HEAD", vm, digest, False),
                (integrated, "--help", digest, False),
                (integrated, vm, "latest", False),
            ):
                env = {"PATH": os.environ["PATH"], "ATP_HEAD_SHA": sha, "VM_SHA": vm_sha, "IMAGE_DIGEST": image}
                with self.subTest(sha=sha, vm_sha=vm_sha, image=image):
                    result = subprocess.run(["bash", "-ec", command], cwd=repo, env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode == 0, accepted, result.stderr)
                    expected = f"atp_receipt.py --integrated {vm_sha} {image}\n" if accepted else ""
                    self.assertEqual(result.stdout, expected)

    def test_live_acceptance_has_the_required_behavior(self):
        manifest = parse(CASES.read_bytes())
        self.assertGreaterEqual(len(set().union(*manifest.values())), 78)
        critical = {
            "backend": {"test_for_update_skip_locked", "test_concurrent_reads"},
            "indexes": {"test_approx_mode_reads_the_vector_index"},
            "sessions": {
                "test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn[failed]",
                "test_terminal_plan_requires_explicit_retry_and_preserves_the_next_turn[cancelled]",
                "test_concurrent_syncs_after_lost_reply_share_one_committed_batch",
                "test_defer_matches_each_processing_claim",
                "test_session_search_number_boundaries",
                "test_partial_defer_replay_preserves_reclaimed_primary",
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
