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
