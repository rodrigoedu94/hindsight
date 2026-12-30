"""A System One gateway can serve different decision models at the same URL."""

import pytest
from aiohttp import web

from hindsight_api.engine.aiohttp_session import UpstreamHTTPError
from tests.aiohttp_stub import stub_server
from tests.test_decision_model_config import (
    _QUESTIONS,
    _client,
    _config,
)


async def test_system_one_does_not_fall_back_to_a_direct_endpoint_on_auth_failure():
    async def refuse(request: web.Request) -> web.Response:
        return web.json_response({"error": "invalid gateway key"}, status=401)

    async with stub_server(refuse) as url:
        with pytest.raises(UpstreamHTTPError) as exc:
            await _client("systemone", url, "gemini-decision-2").ask("q", _QUESTIONS, scope="decision_test")
    assert exc.value.status_code == 401
    assert exc.value.url == f"{url}/v1/systemone"


def test_system_one_settings_follow_each_operations_model(monkeypatch):
    env = {
        "HINDSIGHT_API_DECISION_MODEL_PROVIDER": "systemone",
        "HINDSIGHT_API_DECISION_MODEL_API_KEY": "k",
        "HINDSIGHT_API_DECISION_MODEL_BASE_URL": "https://gateway.invalid",
        "HINDSIGHT_API_DECISION_MODEL_MODEL": "gemini/gemini-decision-2",
        "HINDSIGHT_API_CONSOLIDATION_DECISION_MODEL_MODEL": "jev-latest",
        "HINDSIGHT_API_RECALL_DECISION_MODEL_MODEL": "custom-gemini-decision-2",
    }
    config = _config(monkeypatch, env)
    jev = config.decision_model_config("consolidation")
    unknown = config.decision_model_config("recall")
    assert jev is not None and unknown is not None
    assert jev.tokenizer == "jev" and jev.max_request_tokens == 26_000
    assert unknown.tokenizer is None and unknown.max_request_tokens == 26_000
    config = _config(
        monkeypatch,
        {
            **env,
            "HINDSIGHT_API_DECISION_MODEL_TOKENIZER": "o200k_base",
            "HINDSIGHT_API_DECISION_MODEL_MAX_REQUEST_TOKENS": "40000",
            "HINDSIGHT_API_DECISION_MODEL_MAX_QUESTIONS": "25",
        },
    )
    for operation in ("reflect", "consolidation"):
        explicit = config.decision_model_config(operation)
        assert explicit is not None
        assert explicit.tokenizer == "o200k_base"
        assert explicit.max_request_tokens == 40_000
        assert explicit.max_questions == 25


@pytest.mark.parametrize("missing", ["MODEL", "API_KEY", "BASE_URL"])
def test_system_one_requires_its_own_endpoint_model_and_key(monkeypatch, missing: str):
    env = {
        "HINDSIGHT_API_DECISION_MODEL_PROVIDER": "systemone",
        "HINDSIGHT_API_DECISION_MODEL_API_KEY": "k",
        "HINDSIGHT_API_DECISION_MODEL_BASE_URL": "https://gateway.invalid",
        "HINDSIGHT_API_DECISION_MODEL_MODEL": "gemini-decision-2",
        "HINDSIGHT_API_LLM_PROVIDER": "gemini",
        "HINDSIGHT_API_LLM_API_KEY": "direct-key",
    }
    field = f"HINDSIGHT_API_DECISION_MODEL_{missing}"
    del env[field]
    with pytest.raises(ValueError, match=field):
        _config(monkeypatch, env).decision_model_config("reflect")
