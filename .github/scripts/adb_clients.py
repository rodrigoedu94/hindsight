"""Exercise the candidate clients against the canary API already on loopback."""

import asyncio
import ipaddress
import shutil
import socket
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

_TIMEOUT = 60
_MESSAGE_ID = "canary-message"
_SCRIPT = Path(__file__).with_name("adb_client.mjs").resolve()


def _loopback_url(url):
    try:
        parsed = urlsplit(url)
        address = ipaddress.ip_address(parsed.hostname)
        if not address.is_loopback or not parsed.port:
            raise ValueError
        host = f"[{parsed.hostname}]" if address.version == 6 else parsed.hostname
        authority = f"{host}:{parsed.port}"
        if (parsed.scheme, parsed.netloc) == ("http", authority):
            if parsed[2:] in (("", "", ""), ("/", "", "")):
                return f"http://{authority}"
    except ValueError:
        pass
    raise RuntimeError("Client canary requires a numeric loopback HTTP origin with a port")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


async def _verify_python(base_url, bank, document, content):
    root = Path.cwd().resolve().parent
    import hindsight_client
    import hindsight_client_api
    from hindsight_client_api.models import SessionAppendRequest

    for package in (hindsight_client, hindsight_client_api):
        source = root / "hindsight-clients" / "python" / package.__name__ / "__init__.py"
        require(Path(package.__file__).resolve() == source, "Python SDK origin differs")

    client = hindsight_client.Hindsight(base_url=base_url, max_attempts=1, timeout=_TIMEOUT)
    try:
        async with asyncio.timeout(_TIMEOUT):
            await _check_python_document(client, bank, document, content)
            await _check_python_session(client.sessions, SessionAppendRequest, bank, content)
    finally:
        await client.aclose()


def check_document(row, bank, document, content):
    require(
        (row.bank_id, row.id, row.original_text) == (bank, document, content) and row.memory_unit_count > 0,
        "Document fields differ",
    )


def check_recall(recalled, document, content):
    require(
        any(item.document_id == document and content in item.text for item in recalled.results),
        "Synthetic item absent from recall",
    )


async def _check_python_document(client, bank, document, content):
    check_document(await client.documents.get_document(bank, document), bank, document, content)
    recalled = await client.arecall(bank, content, types=["world", "experience"])
    check_recall(recalled, document, content)


async def _check_python_session(sessions, request_model, bank, content):
    session_id = f"adb-python-{uuid4().hex}"
    request = request_model.from_dict(
        {
            "session": {"thoughts": False, "document": False},
            "messages": [{"id": _MESSAGE_ID, "role": "user", "content": content}],
        }
    )
    for _ in range(2):
        ack = await sessions.append_session(bank, session_id, request)
        require(isinstance(ack.thoughts, list) and type(ack.checking) is bool, "Invalid session acknowledgement")
    detail = await sessions.get_session(bank, session_id)
    require(
        (detail.session_id, detail.message_count, detail.turn_count) == (session_id, 1, 1),
        "Unexpected session counts",
    )
    require(detail.settings.thoughts is False and detail.settings.document is False, "Settings changed")
    page = await sessions.list_session_turns(bank, session_id, from_seq=1, limit=2)
    require(len(page.items) == 1 and not page.more, "Unexpected turns")
    turn = page.items[0].actual_instance
    require((turn.seq, turn.id, turn.role, turn.content) == (1, _MESSAGE_ID, "user", content), "Turn differs")


@asynccontextmanager
async def _node_process(command, *, cwd, env):
    child = await asyncio.create_subprocess_exec(
        *command,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        yield child
    finally:
        if child.returncode is None:
            with suppress(ProcessLookupError):
                child.terminate()
        try:
            await asyncio.wait_for(child.wait(), timeout=5)
        except TimeoutError:
            with suppress(ProcessLookupError):
                child.kill()
            await child.wait()


def _panel_port():
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        return reserved.getsockname()[1]


async def _verify_panel(node, root, base_url):
    import aiohttp

    standalone = root / "hindsight-control-plane" / "standalone"
    port = _panel_port()
    env = {
        "HOSTNAME": "127.0.0.1",
        "PORT": str(port),
        "HINDSIGHT_CP_DATAPLANE_API_URL": base_url,
        "NEXT_TELEMETRY_DISABLED": "1",
    }
    url = f"http://127.0.0.1:{port}/api/health"
    async with _node_process((node, standalone / "server.js"), cwd=standalone, env=env) as child:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5), trust_env=False) as http:
            async with asyncio.timeout(_TIMEOUT):
                health = await _panel_health(http, child, url)
        require(health.status == "ok" and health.service == "hindsight-control-plane", "Panel identity differs")
        dataplane = health.dataplane
        require(dataplane.status == "connected" and dataplane.url == base_url, "Panel dataplane differs")


async def _panel_health(http, child, url):
    from adb_health import PanelHealth
    from aiohttp import ClientConnectorError

    while child.returncode is None:
        try:
            async with http.get(url, allow_redirects=False) as response:
                require(response.status == 200, "Panel returned an unexpected health status")
                return PanelHealth.model_validate(await response.json(), strict=True)
        except ClientConnectorError:
            await asyncio.sleep(0.1)
    raise RuntimeError("Panel exited before becoming ready")


async def verify(base_url: str, bank: str, document: str, content: str) -> None:
    """Verify the stored item, replay a session per SDK, and probe the built panel."""
    base_url = _loopback_url(base_url)
    root = Path.cwd().resolve().parent
    executable = shutil.which("node")
    require(executable is not None, "Client canary requires Node.js on PATH")
    node = Path(executable).absolute()

    await _verify_python(base_url, bank, document, content)
    async with _node_process((node, _SCRIPT, base_url, bank, document, content), cwd=root, env={}) as child:
        require(await asyncio.wait_for(child.wait(), _TIMEOUT) == 0, "TypeScript SDK exited with an error")
    await _verify_panel(node, root, base_url)
