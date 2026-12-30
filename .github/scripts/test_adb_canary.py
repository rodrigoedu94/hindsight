import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import adb_canary
import adb_canary_stage

_URL = "oracle://CANARY:fake-password@/?dsn=test&wallet_password=fake-wallet"


class CanaryTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.candidate, self.baseline = (Path(tmp) / name for name in ("candidate", "baseline"))
        for root in (self.candidate, self.baseline):
            package = root / "hindsight_api"
            package.mkdir(parents=True)
            (package / "__init__.py").touch()
        self.enterContext(patch.dict(os.environ, {"ADB_BASELINE": str(self.baseline)}))
        self.enterContext(patch.object(Path, "cwd", return_value=self.candidate))
        self.restore = self.enterContext(patch.object(adb_canary, "restore"))
        self.emitted = []

    def test_emits_in_order_and_passes_revision_to_next_checkout(self):
        with patch.object(adb_canary, "_run_stage", side_effect=["a" * 12, "b" * 12, "b" * 12]) as child:
            adb_canary.run(_URL, "canary", self.emitted.append)

        self.assertEqual(tuple(self.emitted), adb_canary.SCENARIOS)
        self.restore.assert_called_once_with(_URL, "CANARY")
        self.assertEqual(
            [call.args for call in child.call_args_list],
            [
                ("baseline", self.baseline, adb_canary.StageInput(_URL, "CANARY", None)),
                ("candidate", self.candidate, adb_canary.StageInput(_URL, "CANARY", "a" * 12)),
                ("rollback", self.baseline, adb_canary.StageInput(_URL, "CANARY", "b" * 12)),
            ],
        )

    def test_failed_candidate_stops_before_rollback(self):
        with patch.object(adb_canary, "_run_stage", side_effect=["a" * 12, RuntimeError("candidate failed")]) as child:
            with self.assertRaisesRegex(RuntimeError, "candidate failed"):
                adb_canary.run(_URL, "CANARY", self.emitted.append)

        self.assertEqual(child.call_count, 2)
        self.assertEqual(self.emitted, ["baseline.write_read"])
        self.restore.assert_not_called()

    def test_rollback_revision_drift_blocks_rollback_evidence(self):
        with patch.object(adb_canary, "_run_stage", side_effect=["a" * 12, "b" * 12, "a" * 12]):
            with self.assertRaisesRegex(RuntimeError, "rollback changed"):
                adb_canary.run(_URL, "CANARY", self.emitted.append)
        self.assertEqual(tuple(self.emitted), adb_canary.SCENARIOS[:-2])

    def test_runtime_failure_blocks_rollback(self):
        self.restore.side_effect = RuntimeError("runtime failure")
        with patch.object(adb_canary, "_run_stage", return_value="a" * 12) as child:
            with self.assertRaisesRegex(RuntimeError, "runtime failure"):
                adb_canary.run(_URL, "CANARY", self.emitted.append)
        self.assertEqual(child.call_count, 2)
        self.assertEqual(self.emitted, ["baseline.write_read"])

    def test_rejects_same_checkout(self):
        with patch.dict(os.environ, {"ADB_BASELINE": str(self.candidate)}):
            with self.assertRaisesRegex(ValueError, "distinct"):
                adb_canary.run(_URL, "CANARY", self.emitted.append)
        self.assertEqual(self.emitted, [])

    def test_subprocess_only_receives_url_on_stdin_and_error_is_sanitized(self):
        failure = subprocess.CompletedProcess([], 1, stdout=_URL.encode())
        with (
            patch.dict(os.environ, {"PYTHONPATH": "/foreign", "HINDSIGHT_API_DATABASE_URL": _URL}),
            patch.object(subprocess, "run", return_value=failure) as launch,
        ):
            with self.assertRaisesRegex(RuntimeError, "^Oracle canary stage candidate failed$"):
                adb_canary._run_stage("candidate", self.candidate, adb_canary.StageInput(_URL, "CANARY", "a" * 12))

        args, settings = launch.call_args
        self.assertEqual(args[0][0], sys.executable)
        self.assertEqual(settings["cwd"], self.candidate)
        self.assertEqual(settings["env"]["PYTHONPATH"].split(os.pathsep)[0], str(self.candidate))
        self.assertNotIn("/foreign", settings["env"]["PYTHONPATH"])
        self.assertNotIn(_URL, str(settings["env"]))
        self.assertNotIn(_URL, str(args))
        self.assertEqual(json.loads(settings["input"])["url"], _URL)
        self.assertEqual(settings["stderr"], subprocess.DEVNULL)

    def test_child_rejects_package_outside_selected_checkout(self):
        foreign_package = self.baseline / "hindsight_api"
        (self.candidate / "hindsight_api" / "__init__.py").unlink()
        (self.candidate / "hindsight_api").rmdir()
        (self.candidate / "hindsight_api").symlink_to(foreign_package, target_is_directory=True)

        script = Path(adb_canary_stage.__file__).resolve()
        result = subprocess.run(
            [sys.executable, "-S", "-P", str(script), "baseline"],
            cwd=self.candidate,
            env={"PYTHONPATH": os.pathsep.join(map(str, (self.candidate, script.parent)))},
            input=json.dumps({"url": _URL, "owner": "CANARY", "revision": None}).encode(),
            capture_output=True,
            timeout=10,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"Wrong API origin", result.stderr)

    def test_baseline_recall_runs_before_client_and_server_exit(self):
        server = MagicMock()
        session = MagicMock()
        client = session.__aenter__.return_value
        client.get = AsyncMock(return_value=MagicMock(content=b"{}"))
        health = SimpleNamespace(status="healthy", database="connected")
        modules = {
            "adb_health": SimpleNamespace(ApiHealth=MagicMock(model_validate_json=MagicMock(return_value=health))),
            "httpx": SimpleNamespace(AsyncClient=MagicMock(return_value=session)),
        }

        async def recall(active, document):
            self.assertIs(active, client)
            self.assertEqual(document, "baseline")
            session.__aexit__.assert_not_awaited()
            server.__aexit__.assert_not_awaited()

        with (
            patch.dict(sys.modules, modules),
            patch.object(adb_canary_stage, "_server", return_value=server),
            patch.object(adb_canary_stage, "_retain") as retain,
            patch.object(adb_canary_stage, "_recall", side_effect=recall) as read,
        ):
            asyncio.run(adb_canary_stage._exercise("baseline", _URL))
        retain.assert_awaited_once_with(client, "baseline")
        read.assert_awaited_once_with(client, "baseline")
        session.__aexit__.assert_awaited_once()
        server.__aexit__.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
