"""URL query strings in CLI provider errors must not reach logs or exceptions."""

from __future__ import annotations

import json
import logging
from typing import NamedTuple
from unittest.mock import patch

import pytest

from hindsight_api.engine.llm_interface import LLMInterface
from hindsight_api.engine.providers.antigravity_llm import AntigravityLLM
from hindsight_api.engine.providers.cursor_llm import CursorLLM, redact_url_queries

SECRET = "s3cr3t-session-token"
LOGIN_URL = f"https://accounts.example.com/verify/start?session={SECRET}&continue=x#state={SECRET}"
SAFE_URL = "https://accounts.example.com/verify/start?[redacted]"
MESSAGE = f"Your current account is not eligible. Verify at {LOGIN_URL} then retry"


class _FakeProc:
    def __init__(self, stdout: str, stderr: str, returncode: int) -> None:
        self._output = stdout.encode(), stderr.encode()
        self.returncode = returncode

    async def communicate(self, payload: bytes | None = None) -> tuple[bytes, bytes]:
        return self._output


def _agy_error(error: str) -> str:
    return json.dumps({"event": "result", "result": {"status": "ERROR", "error": error}})


def _cursor_error(error: str) -> str:
    return json.dumps({"type": "result", "is_error": True, "result": error})


# The CLI keeps only the last 2000 characters of its diagnostics. Here the cut falls inside the
# URL, before its query, so redacting after truncating would no longer recognise a URL.
TRUNCATED_TAIL = f"{LOGIN_URL} {'.' * 1920}"


class _Case(NamedTuple):
    provider_cls: type[LLMInterface]
    stdout: str
    stderr: str
    returncode: int


CASES = {
    "antigravity-result": _Case(AntigravityLLM, _agy_error(MESSAGE), "", 1),
    "antigravity-json-detail": _Case(AntigravityLLM, _agy_error(json.dumps({"url": LOGIN_URL, "code": 403})), "", 1),
    "antigravity-stderr": _Case(AntigravityLLM, "", MESSAGE, 1),
    "antigravity-truncated": _Case(AntigravityLLM, "", TRUNCATED_TAIL, 1),
    "cursor-result": _Case(CursorLLM, _cursor_error(MESSAGE), "", 0),
    "cursor-stderr": _Case(CursorLLM, "", MESSAGE, 1),
    "cursor-truncated": _Case(CursorLLM, "", TRUNCATED_TAIL, 1),
    "cursor-no-result": _Case(CursorLLM, MESSAGE, "", 0),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
@pytest.mark.asyncio
async def test_cli_errors_never_expose_url_queries(case: _Case, caplog: pytest.LogCaptureFixture) -> None:
    async def spawn(*_args: object, **_kwargs: object) -> _FakeProc:
        return _FakeProc(case.stdout, case.stderr, case.returncode)

    with patch.object(case.provider_cls, "_resolve_binary", return_value="/usr/bin/cli"):
        llm = case.provider_cls(provider="cli", api_key="", base_url="", model="m")

    with patch("asyncio.create_subprocess_exec", spawn), caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError) as raised:
            await llm.call(messages=[{"role": "user", "content": "hi"}], max_retries=1, initial_backoff=0)

    assert [r.levelname for r in caplog.records if r.levelno >= logging.WARNING] == ["WARNING", "ERROR"]
    for text in (str(raised.value), caplog.text):
        assert SECRET not in text


@pytest.mark.asyncio
async def test_redacted_error_keeps_host_path_and_structure() -> None:
    detail = json.dumps({"url": LOGIN_URL, "code": 403, "quoted": f'open "{LOGIN_URL}" now'})

    async def spawn(*_args: object, **_kwargs: object) -> _FakeProc:
        return _FakeProc(_agy_error(detail), "", 1)

    with patch.object(AntigravityLLM, "_resolve_binary", return_value="/usr/bin/agy"):
        llm = AntigravityLLM(provider="antigravity", api_key="", base_url="", model="m")

    with patch("asyncio.create_subprocess_exec", spawn), pytest.raises(RuntimeError) as raised:
        await llm.call(messages=[{"role": "user", "content": "hi"}], max_retries=0)

    message = str(raised.value).removeprefix("agy reported an error: ")
    assert json.loads(message) == {"url": SAFE_URL, "code": 403, "quoted": f'open "{SAFE_URL}" now'}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"https://a.com/v?name=O'Brien&session={SECRET}", "https://a.com/v?[redacted]"),
        (f"https://a.com/o'brien?session={SECRET}", "https://a.com/o'brien?[redacted]"),
        (rf"https://a.com/v?a=1\\u0026session={SECRET}", "https://a.com/v?[redacted]"),
        (rf"https:\/\/a.com\/v?next=\/home&session={SECRET}", r"https:\/\/a.com\/v?[redacted]"),
        (f"(open '<https://a.com/v?session={SECRET}>').", "(open '<https://a.com/v?[redacted]>')."),
        (f"see https://a.com/v?session={SECRET}, then", "see https://a.com/v?[redacted], then"),
        (f"https://a.com/cb#access_token={SECRET}.", "https://a.com/cb#[redacted]."),
        ("no query: https://a.com/docs. Why? Because #1", "no query: https://a.com/docs. Why? Because #1"),
    ],
)
def test_redact_url_queries(text: str, expected: str) -> None:
    assert redact_url_queries(text) == expected
