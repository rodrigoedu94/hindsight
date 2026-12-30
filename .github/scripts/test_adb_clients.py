"""Offline contract checks for the client canary."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import adb_clients

_BASE = "http://127.0.0.1:8888"
_BANK = "canary"
_DOCUMENT = "candidate"
_CONTENT = "Synthetic canary content"


class ClientCanaryTests(unittest.IsolatedAsyncioTestCase):
    def test_requires_http_loopback_origin(self):
        self.assertEqual(adb_clients._loopback_url(f"{_BASE}/"), _BASE)
        self.assertEqual(adb_clients._loopback_url("http://[::1]:8888"), "http://[::1]:8888")
        for url in ("http://192.0.2.1:8888", "https://127.0.0.1:8888", f"{_BASE}/path", "http://127.0.0.1"):
            with self.subTest(url=url), self.assertRaisesRegex(RuntimeError, "loopback"):
                adb_clients._loopback_url(url)

    async def test_document_and_recall_require_the_same_document(self):
        row = SimpleNamespace(bank_id=_BANK, id=_DOCUMENT, original_text=_CONTENT, memory_unit_count=1)
        hit = SimpleNamespace(document_id=_DOCUMENT, text=_CONTENT)
        client = SimpleNamespace(
            documents=SimpleNamespace(get_document=AsyncMock(return_value=row)),
            arecall=AsyncMock(return_value=SimpleNamespace(results=[hit])),
        )
        await adb_clients._check_python_document(client, _BANK, _DOCUMENT, _CONTENT)
        hit.document_id = "different-document"
        with self.assertRaisesRegex(RuntimeError, "Python SDK recall check failed"):
            await adb_clients._check_python_document(client, _BANK, _DOCUMENT, _CONTENT)
        row.memory_unit_count = 0
        with self.assertRaisesRegex(RuntimeError, "Python SDK document check failed"):
            await adb_clients._check_python_document(client, _BANK, _DOCUMENT, _CONTENT)

    async def test_session_reuses_append_and_checks_counts_and_pagination(self):
        async def detail(_bank, session_id):
            return SimpleNamespace(
                session_id=session_id,
                message_count=1,
                turn_count=1,
                settings=SimpleNamespace(document=False, thoughts=False),
            )

        page = SimpleNamespace(items=[], more=False)
        sessions = SimpleNamespace(
            append_session=AsyncMock(return_value=SimpleNamespace(thoughts=[], checking=False)),
            get_session=AsyncMock(side_effect=detail),
            list_session_turns=AsyncMock(return_value=page),
        )
        turn = SimpleNamespace(seq=1, id="canary-message", role="user", content=_CONTENT)
        page.items.append(SimpleNamespace(actual_instance=turn))
        request_model = SimpleNamespace(from_dict=dict)
        await adb_clients._check_python_session(sessions, request_model, _BANK, _CONTENT)
        first, retry = sessions.append_session.await_args_list
        self.assertEqual(first, retry)
        self.assertEqual(first.args[2]["messages"], [{"id": turn.id, "role": turn.role, "content": turn.content}])

        page.more = True
        with self.assertRaisesRegex(RuntimeError, "session replay check failed"):
            await adb_clients._check_python_session(sessions, request_model, _BANK, _CONTENT)

    async def test_child_is_reaped_when_the_check_fails(self):
        with self.assertRaisesRegex(RuntimeError, "^probe failed$"):
            async with adb_clients._node_process(
                (sys.executable, "-c", "import time; time.sleep(60)"), cwd=Path.cwd(), env={}
            ) as child:
                raise RuntimeError("probe failed")
        self.assertIsNotNone(child.returncode)

    async def test_panel_supplies_only_explicit_environment_and_checks_dataplane(self):
        process = MagicMock()
        http = MagicMock(return_value=MagicMock())
        aiohttp = SimpleNamespace(ClientSession=http, ClientTimeout=dict)
        with (
            patch.dict(os.environ, {"HINDSIGHT_API_DATABASE_URL": "synthetic-private-value"}),
            patch.dict(sys.modules, {"aiohttp": aiohttp}),
            patch.object(adb_clients, "_node_process", return_value=process) as launch,
            patch.object(adb_clients, "_panel_health") as probe,
        ):
            probe.return_value = SimpleNamespace(
                status="ok",
                service="hindsight-control-plane",
                dataplane=SimpleNamespace(status="connected", url=_BASE),
            )
            await adb_clients._verify_panel("node", Path.cwd(), _BASE)
            env = launch.call_args.kwargs["env"]
            self.assertEqual(
                set(env), {"HOSTNAME", "PORT", "HINDSIGHT_CP_DATAPLANE_API_URL", "NEXT_TELEMETRY_DISABLED"}
            )
            self.assertEqual(env["HOSTNAME"], "127.0.0.1")
            self.assertEqual(probe.call_args.args[2], f"http://127.0.0.1:{env['PORT']}/api/health")
            probe.return_value.dataplane.url = "http://127.0.0.1:9999"
            with self.assertRaisesRegex(RuntimeError, "Panel dataplane differs"):
                await adb_clients._verify_panel("node", Path.cwd(), _BASE)
            self.assertEqual(process.__aexit__.await_count, 2)

    def test_typescript_entry_uses_candidate_sdk_and_rejects_duplicate_turns(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "Install Node.js to run the offline TypeScript canary test")
        with tempfile.TemporaryDirectory() as temporary:
            dist = Path(temporary) / "hindsight-clients" / "typescript" / "dist"
            dist.mkdir(parents=True)
            (dist / "index.mjs").write_text(_STUB_SDK, encoding="utf-8")
            for content, exit_code in ((_CONTENT, 0), ("duplicate", 1)):
                result = subprocess.run(
                    [node, adb_clients._SCRIPT, _BASE, _BANK, _DOCUMENT, content],
                    cwd=temporary,
                    env={},
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                self.assertEqual((result.returncode, result.stdout, result.stderr), (exit_code, b"", b""))


_STUB_SDK = """
import assert from "node:assert/strict";
export const createConfig = (config) => config;
export const createClient = (config) => {
  assert.equal(config.baseUrl, "http://127.0.0.1:8888");
  assert.equal(config.throwOnError, true);
  return config;
};
const appends = [];
export const sdk = {
  getDocument({path}) {
    assert.deepEqual(path, {bank_id: "canary", document_id: "candidate"});
    return {data: {id: path.document_id, bank_id: path.bank_id, memory_unit_count: 1,
                   original_text: process.argv[5]}};
  },
  recallMemories({path, body}) {
    assert.equal(path.bank_id, "canary");
    assert.equal(body.query, process.argv[5]);
    return {data: {results: [{document_id: "candidate", text: body.query}]}};
  },
  appendSession({path, body}) {
    appends.push({path, body});
    return {data: {thoughts: [], checking: false}};
  },
  getSession({path}) {
    assert.equal(appends.length, 2);
    assert.deepEqual(appends[0], appends[1]);
    assert.deepEqual(appends[0].path, path);
    return {data: {session_id: path.session_id, message_count: 1, turn_count: 1, settings: appends[0].body.session}};
  },
  listSessionTurns({path}) {
    assert.deepEqual(appends[0].path, path);
    const turn = {...appends[0].body.messages[0], seq: 1};
    return {data: {items: process.argv[5] === "duplicate" ? [turn, turn] : [turn], more: false}};
  },
};
"""
