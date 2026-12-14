"""Wave-4 HS_RERANK_1 calibration: the Oracle in-DB reranker's sigmoid temperature.

Deterministic: the cross-encoder members are scripted logits, so these assert the exact
normalization ``1 / (1 + exp(-logit / T))`` and that failover keeps the serving member's ``T``.
"""

from __future__ import annotations

import math
import uuid

import pytest

from hindsight_api._oracle_config import DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE, OracleRerankerConfig
from hindsight_api.engine.cross_encoder import MultiCrossEncoder
from hindsight_api.engine.oracle_indb import OracleInDbCrossEncoder
from hindsight_api.engine.search.reranking import CrossEncoderReranker
from hindsight_api.engine.search.types import MergedCandidate, RetrievalResult
from tests.oracle_wave4_support import StubCrossEncoder


def _make_candidates(n: int) -> list[MergedCandidate]:
    return [
        MergedCandidate(
            retrieval=RetrievalResult(id=str(uuid.uuid4()), text=f"Fact {i}", fact_type="world"),
            rrf_score=1.0 / (i + 1),
        )
        for i in range(n)
    ]


def _sigmoid(logits: list[float], temperature: float) -> list[float]:
    return [1.0 / (1.0 + math.exp(-x / temperature)) for x in logits]


async def _normalized_scores(cross_encoder: StubCrossEncoder | MultiCrossEncoder, n: int) -> list[float]:
    reranker = CrossEncoderReranker(cross_encoder=cross_encoder)
    reranker._initialized = True
    results = (await reranker.rerank("oracle query", _make_candidates(n))).results
    return [r.cross_encoder_score_normalized for r in results]


def test_wave4c_oracle_reranker_config_reads_and_validates_sigmoid_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    """OracleRerankerConfig defaults sigmoid_temperature to 3.5 and rejects non-positive values."""
    monkeypatch.delenv("HINDSIGHT_API_RERANKER_ORACLE_SIGMOID_TEMPERATURE", raising=False)
    cfg = OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")
    assert cfg.sigmoid_temperature == pytest.approx(DEFAULT_RERANKER_ORACLE_SIGMOID_TEMPERATURE)
    assert cfg.sigmoid_temperature == pytest.approx(3.5)

    monkeypatch.setenv("HINDSIGHT_API_RERANKER_ORACLE_SIGMOID_TEMPERATURE", "2.5")
    assert OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_").sigmoid_temperature == pytest.approx(2.5)

    monkeypatch.setenv("HINDSIGHT_API_RERANKER_ORACLE_SIGMOID_TEMPERATURE", "0")
    with pytest.raises(ValueError, match="finite number > 0"):
        OracleRerankerConfig.from_env("HINDSIGHT_API_RERANKER_")

    with pytest.raises(ValueError, match="sigmoid_temperature"):
        OracleInDbCrossEncoder(database_url=None, sigmoid_temperature=-1.0)


@pytest.mark.asyncio
async def test_wave4c_oracle_sigmoid_calibration_preserves_order_and_separation() -> None:
    """T=3.5 calibration scales raw logits while passing [0, 1] probabilities through without double-sigmoid."""
    raw_logits = [7.0, 5.0, 3.5, 0.8, 0.2, -3.5]
    norms = await _normalized_scores(
        StubCrossEncoder("oracle", scores=raw_logits, sigmoid_temperature=3.5), len(raw_logits)
    )
    assert norms == pytest.approx(_sigmoid(raw_logits, 3.5), rel=1e-6)
    assert all(a > b for a, b in zip(norms, norms[1:], strict=False))
    assert norms[0] - norms[2] > 0.14
    assert norms[2] * 1.10 < norms[0]

    # Calibrated ONNX models returning probabilities in [0, 1] must NOT be double-sigmoid compressed.
    unit_probs = [0.8, 0.2]
    unit_norms = await _normalized_scores(StubCrossEncoder("oracle", scores=unit_probs, sigmoid_temperature=3.5), 2)
    assert unit_norms == pytest.approx(unit_probs, rel=1e-6)

    # Models explicitly flagging raw logits still apply temperature-scaled sigmoid even on [0, 1] values.
    explicit_logit_encoder = StubCrossEncoder("oracle", scores=unit_probs, sigmoid_temperature=3.5)
    explicit_logit_encoder.outputs_raw_logits = True  # type: ignore[attr-defined]
    explicit_norms = await _normalized_scores(explicit_logit_encoder, 2)
    assert explicit_norms == pytest.approx(_sigmoid(unit_probs, 3.5), rel=1e-6)


@pytest.mark.asyncio
async def test_wave4c_failover_chain_preserves_effective_oracle_temperature() -> None:
    """MultiCrossEncoder failover propagates the serving member's configured sigmoid_temperature."""
    raw_logits = [6.0, 2.0]
    chains = [
        (
            MultiCrossEncoder(
                [
                    StubCrossEncoder("tei", error=RuntimeError("tei down")),
                    StubCrossEncoder("oracle", scores=raw_logits, sigmoid_temperature=2.2),
                ]
            ),
            2.2,
        ),
        (
            MultiCrossEncoder(
                [
                    StubCrossEncoder("oracle", error=RuntimeError("primary oracle down"), sigmoid_temperature=1.5),
                    StubCrossEncoder("oracle", scores=raw_logits, sigmoid_temperature=5.0),
                ]
            ),
            5.0,
        ),
    ]
    for chain, expected_temp in chains:
        reranker = CrossEncoderReranker(cross_encoder=chain)
        reranker._initialized = True
        res = await reranker.rerank("query", _make_candidates(2))
        assert res.provider_name == "oracle"
        assert [r.cross_encoder_score_normalized for r in res.results] == pytest.approx(
            _sigmoid(raw_logits, expected_temp), rel=1e-6
        )
