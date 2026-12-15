"""Google's Decisions API as a decision model provider (upstream #7396/#7540)."""

import pytest

from hindsight_api.engine.decision_model import DecisionQuestion, DecisionRefusedError
from tests.aiohttp_stub import stub_server
from tests.test_decision_model_config import _QUESTIONS, _client, _config, _Upstream


async def test_gemini_posts_system_one_questions_to_the_decisions_api_and_reads_its_answers():
    """Google's Decisions API (#7396): the same question kinds keyed the same way, under ``input``,
    instructions as one string, keyed with x-goog-api-key, not a bearer token."""
    reply = {
        "answers": {
            "urgent": {"type": "noul", "noul": 0.9, "confidence": 0.9},
            "team": {
                "type": "choice",
                "choice": "ops",
                "probabilities": {"billing": 0.2, "ops": 0.8},
                "confidence": 0.8,
            },
            "severity": {
                "type": "score",
                "score": 1.6,
                "legend": {"0": "None", "1": "Minor", "2": "Critical"},
                "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
                "confidence": 0.7,
            },
        },
        "usage": {"total_input_tokens": 211, "total_tokens": 211, "total_output_tokens": 0},
    }
    upstream = _Upstream(reply=reply)
    questions = {**_QUESTIONS, "pair": DecisionQuestion(type="noul", instructions={"task": "same?", "a": "x"})}
    async with stub_server(upstream.handle) as base_url:
        response = await _client("gemini", base_url, "gemini-decision-1").ask(
            {"ticket": "Checkout is down"}, questions, scope="decision_test"
        )

    assert upstream.paths == ["/v1beta/decisions"]
    assert upstream.headers[0]["x-goog-api-key"] == "k" and upstream.auth == [""]
    body = upstream.bodies[0]
    assert body["model"] == "gemini-decision-1"
    assert body["input"] == '{"ticket": "Checkout is down"}'
    assert body["questions"]["team"] == {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": "Payments", "ops": None},
    }
    assert body["questions"]["pair"]["instructions"] == '{"task": "same?", "a": "x"}'
    assert response.answers["urgent"].noul == 0.9
    assert response.answers["team"].choice == "ops" and response.answers["team"].probabilities["ops"] == 0.8
    assert response.answers["severity"].score == 1.6
    assert response.usage.input_tokens == 211


async def test_gemini_blocked_input_raises():
    """A blocked input answers nothing: an empty answer map must not read as every question skipped."""
    upstream = _Upstream(reply={"answers": {}, "prompt_feedback": {"block_reason": "safety"}})
    async with stub_server(upstream.handle) as base_url:
        with pytest.raises(DecisionRefusedError, match="safety"):
            await _client("gemini", base_url, "gemini-decision-1").ask("q", _QUESTIONS, scope="decision_test")


def test_gemini_defaults_and_borrows_the_gemini_llm_key(monkeypatch):
    """One Google key serves both when the LLM is Gemini; an explicit decision key still wins."""
    env = {
        "HINDSIGHT_API_DECISION_MODEL_PROVIDER": "gemini",
        "HINDSIGHT_API_LLM_PROVIDER": "gemini",
        "HINDSIGHT_API_LLM_API_KEY": "llm-key",
    }
    reflect = _config(monkeypatch, env).decision_model_config("reflect")
    assert (reflect.provider, reflect.model, reflect.base_url, reflect.api_key) == (
        "gemini",
        "gemini-decision-1",
        "https://generativelanguage.googleapis.com",
        "llm-key",
    )
    assert (
        _config(monkeypatch, {**env, "HINDSIGHT_API_DECISION_MODEL_API_KEY": "own"})
        .decision_model_config("recall")
        .api_key
        == "own"
    )


def test_gemini_does_not_borrow_another_providers_llm_key(monkeypatch):
    env = {
        "HINDSIGHT_API_DECISION_MODEL_PROVIDER": "gemini",
        "HINDSIGHT_API_LLM_PROVIDER": "openai",
        "HINDSIGHT_API_LLM_API_KEY": "openai-key",
    }
    with pytest.raises(ValueError, match="HINDSIGHT_API_DECISION_MODEL_API_KEY"):
        _config(monkeypatch, env).decision_model_config("recall")


async def test_omniroute_posts_google_questions_to_its_decisions_route_with_a_bearer_key():
    """OmniRoute's /v1/decisions (LIN-537): Google's body for Gemini Decision 1, a bearer key, and
    "" for an option with no description, since the gateway validates descriptions as strings."""
    upstream = _Upstream(reply={"answers": {"team": {"choice": "ops"}}, "usage": {"total_input_tokens": 7}})
    async with stub_server(upstream.handle) as base_url:
        response = await _client("omniroute", base_url, "gemini/gemini-decision-1").ask(
            "Checkout is down", _QUESTIONS, scope="decision_test"
        )

    assert upstream.paths == ["/v1/decisions"]
    assert upstream.auth == ["Bearer k"] and "x-goog-api-key" not in upstream.headers[0]
    body = upstream.bodies[0]
    assert body["model"] == "gemini/gemini-decision-1" and body["input"] == "Checkout is down"
    assert body["questions"]["team"]["criteria"] == {"billing": "Payments", "ops": ""}
    assert response.answers["team"].choice == "ops" and response.usage.input_tokens == 7


async def test_omniroute_sends_openai_models_in_openai_decisions_shape():
    reply = {"answers": [{"type": "choice", "name": "team", "choice": "ops"}]}
    upstream = _Upstream(reply=reply)
    async with stub_server(upstream.handle) as base_url:
        await _client("omniroute", base_url, "openai/gpt-6-luna").ask("q", _QUESTIONS, scope="decision_test")

    assert upstream.paths == ["/v1/decisions"]
    assert isinstance(upstream.bodies[0]["questions"], list)


def test_omniroute_needs_the_gateway_url_and_defaults_to_gemini_decision_1(monkeypatch):
    env = {
        "HINDSIGHT_API_CONSOLIDATION_DECISION_MODEL_PROVIDER": "omniroute",
        "HINDSIGHT_API_CONSOLIDATION_DECISION_MODEL_API_KEY": "gateway-key",
    }
    with pytest.raises(ValueError, match="BASE_URL"):
        _config(monkeypatch, env).decision_model_config("consolidation")
    env["HINDSIGHT_API_CONSOLIDATION_DECISION_MODEL_BASE_URL"] = "http://omniroute:20128"
    setup = _config(monkeypatch, env).decision_model_config("consolidation")
    assert (setup.provider, setup.model, setup.base_url, setup.api_key, setup.max_request_tokens) == (
        "omniroute",
        "gemini-decision-1",
        "http://omniroute:20128",
        "gateway-key",
        220_000,
    )
