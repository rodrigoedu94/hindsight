"""Unit tests for Wave-3 Oracle PGQ quality (recency ordering + super-hub pruning) and reranking double-sigmoid fix."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from hindsight_api.engine.db.ops import UpdatedWindow
from hindsight_api.engine.memories.ora.pgq import (
    _build_observation_expansion_sql,
    _ObsExpansionSpec,
    build_pgq_entity_expansion_cte,
)
from hindsight_api.engine.search.reranking import _normalize_cross_encoder_scores


class _StubEncoder:
    def __init__(self, *, sigmoid_temperature: float = 3.5, outputs_raw_logits: bool | None = None) -> None:
        self.provider_name = "oracle"
        self.sigmoid_temperature = sigmoid_temperature
        if outputs_raw_logits is not None:
            self.outputs_raw_logits = outputs_raw_logits


def test_pgq_entity_expansion_prunes_super_hubs_and_orders_by_recency() -> None:
    window = UpdatedWindow(after=datetime(2026, 1, 1, tzinfo=timezone.utc), before=None, first_param_index=4)
    cte = build_pgq_entity_expansion_cte("hindsight_memory_graph", '"HS".memory_units', 5, window)

    assert "LOWER(e.canonical_name) NOT IN ('user', 'usuário', 'usuario', 'assistant', 'system')" in cte
    assert "LOWER(e.canonical_name) NOT LIKE 'knowledge:%'" in cte
    assert 'FROM "HS".entities ent' in cte
    assert "ent.entity_kind = 'label'" in cte
    assert "ORDER BY sort_ts DESC NULLS LAST, unit_id DESC" in cte
    assert "ORDER BY unit_id DESC" not in cte


def test_pgq_observation_expansion_prunes_super_hubs_and_orders_by_recency() -> None:
    window = UpdatedWindow(after=None, before=None, first_param_index=3)
    sql = _build_observation_expansion_sql(
        _ObsExpansionSpec(
            graph_name="hindsight_memory_graph",
            mu_table="memory_units",
            os_table="observation_sources",
            ue_table="unit_entities",
            safe_limit=5,
            window=window,
            max_causal_hops=2,
        )
    )

    assert "LOWER(e.canonical_name) NOT IN ('user', 'usuário', 'usuario', 'assistant', 'system')" in sql
    assert "LOWER(e.canonical_name) NOT LIKE 'knowledge:%'" in sql
    assert "ent.entity_kind = 'label'" in sql
    assert "ORDER BY SYS_EXTRACT_UTC(mu_src.updated_at) DESC NULLS LAST, ue.unit_id DESC" in sql
    assert "ORDER BY ue.unit_id DESC" not in sql


def test_normalize_cross_encoder_scores_avoids_double_sigmoid_on_oracle_probabilities() -> None:
    probs = [0.95, 0.50, 0.05]
    encoder = _StubEncoder(sigmoid_temperature=3.5)

    out = _normalize_cross_encoder_scores(probs, served_provider="oracle", cross_encoder=encoder)
    assert out == pytest.approx(probs)


def test_normalize_cross_encoder_scores_applies_scaled_sigmoid_to_raw_logits() -> None:
    logits = [6.0, 0.5, -4.0]
    encoder = _StubEncoder(sigmoid_temperature=3.5)

    out = _normalize_cross_encoder_scores(logits, served_provider="oracle", cross_encoder=encoder)
    expected = [1.0 / (1.0 + math.exp(-x / 3.5)) for x in logits]
    assert out == pytest.approx(expected, rel=1e-6)


def test_normalize_cross_encoder_scores_honors_explicit_outputs_raw_logits_flag() -> None:
    unit_logits = [0.9, 0.1]
    encoder = _StubEncoder(sigmoid_temperature=3.5, outputs_raw_logits=True)

    out = _normalize_cross_encoder_scores(unit_logits, served_provider="oracle", cross_encoder=encoder)
    expected = [1.0 / (1.0 + math.exp(-x / 3.5)) for x in unit_logits]
    assert out == pytest.approx(expected, rel=1e-6)


@pytest.mark.asyncio
async def test_oracle_indb_encoder_auto_detects_raw_logits_vs_probabilities_and_keeps_scale_consistent() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from hindsight_api.engine.oracle_indb import OracleInDbCrossEncoder

    raw_enc = OracleInDbCrossEncoder(database_url=None, sigmoid_temperature=3.5)
    raw_enc._database_url = "oracle://u:p@host:1521/svc"
    raw_enc._client = MagicMock()
    raw_enc._client.verify_mining_model = AsyncMock()
    raw_enc._client.fetch_single = AsyncMock(return_value=6.25)
    await raw_enc.initialize()
    assert raw_enc.outputs_raw_logits is True

    # Identical score 0.2 maps identically whether batch stays in [0, 1] or contains -1.0.
    unit_batch = _normalize_cross_encoder_scores([0.2, 0.8], served_provider="oracle", cross_encoder=raw_enc)
    mixed_batch = _normalize_cross_encoder_scores([0.2, -1.0], served_provider="oracle", cross_encoder=raw_enc)
    assert unit_batch[0] == pytest.approx(mixed_batch[0], rel=1e-9)
    assert unit_batch[0] == pytest.approx(1.0 / (1.0 + math.exp(-0.2 / 3.5)), rel=1e-6)

    # Probe inside [0, 1] (e.g. 0.7) must NOT falsely latch outputs_raw_logits=False;
    # subsequent out-of-range inference [-4.0, 6.0] must normalize into (0, 1) and latch True.
    ambig_enc = OracleInDbCrossEncoder(database_url=None, sigmoid_temperature=3.5)
    ambig_enc._database_url = "oracle://u:p@host:1521/svc"
    ambig_enc._client = MagicMock()
    ambig_enc._client.verify_mining_model = AsyncMock()
    ambig_enc._client.fetch_single = AsyncMock(return_value=0.7)
    ambig_enc._client.fetch_json_table_batch = AsyncMock(return_value=[-4.0, 6.0])
    await ambig_enc.initialize()
    assert ambig_enc.outputs_raw_logits is None

    # Calibrated [0, 1] batch passes through while semantics remain unset.
    assert _normalize_cross_encoder_scores(
        [0.2, 0.8], served_provider="oracle", cross_encoder=ambig_enc
    ) == pytest.approx([0.2, 0.8], rel=1e-9)

    # Out-of-range raw logits normalize to (0, 1) and latch outputs_raw_logits=True.
    # Non-finite NaN alone must NOT latch outputs_raw_logits=True.
    ambig_enc._client.fetch_single = AsyncMock(return_value=float("nan"))
    await ambig_enc._predict([("q", "d_nan")])
    assert ambig_enc.outputs_raw_logits is None
    assert _normalize_cross_encoder_scores(
        [0.2, 0.8], served_provider="oracle", cross_encoder=ambig_enc
    ) == pytest.approx([0.2, 0.8], rel=1e-9)

    # Leading or trailing NaN in a batch must not depend on element order.
    nan_first = _normalize_cross_encoder_scores([float("nan"), 0.2], served_provider="oracle", cross_encoder=ambig_enc)
    nan_second = _normalize_cross_encoder_scores([0.2, float("nan")], served_provider="oracle", cross_encoder=ambig_enc)
    assert nan_first[1] == pytest.approx(nan_second[0], rel=1e-9)

    raw_scores = await ambig_enc._predict([("q", "d1"), ("q", "d2")])
    assert ambig_enc.outputs_raw_logits is True
    norm_raw = _normalize_cross_encoder_scores(raw_scores, served_provider="oracle", cross_encoder=ambig_enc)
    assert all(0.0 < s < 1.0 for s in norm_raw)
    after_latch = _normalize_cross_encoder_scores([0.2, 0.8], served_provider="oracle", cross_encoder=ambig_enc)
    assert after_latch[0] == pytest.approx(1.0 / (1.0 + math.exp(-0.2 / 3.5)), rel=1e-6)

    # Even explicit outputs_raw_logits=False still normalizes out-of-range scores defensively.
    explicit_prob = OracleInDbCrossEncoder(database_url=None, sigmoid_temperature=3.5, outputs_raw_logits=False)
    assert _normalize_cross_encoder_scores(
        [0.2, 0.8], served_provider="oracle", cross_encoder=explicit_prob
    ) == pytest.approx([0.2, 0.8], rel=1e-9)
    defensive = _normalize_cross_encoder_scores([-4.0, 6.0], served_provider="oracle", cross_encoder=explicit_prob)
    assert all(0.0 < s < 1.0 for s in defensive)


def test_oracle_reranker_config_reads_outputs_raw_logits_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from hindsight_api._oracle_config import OracleRerankerConfig

    monkeypatch.delenv("TEST_RR_ORACLE_OUTPUTS_RAW_LOGITS", raising=False)
    assert OracleRerankerConfig.from_env("TEST_RR_").outputs_raw_logits is None

    monkeypatch.setenv("TEST_RR_ORACLE_OUTPUTS_RAW_LOGITS", "true")
    assert OracleRerankerConfig.from_env("TEST_RR_").outputs_raw_logits is True

    monkeypatch.setenv("TEST_RR_ORACLE_OUTPUTS_RAW_LOGITS", "false")
    assert OracleRerankerConfig.from_env("TEST_RR_").outputs_raw_logits is False

    monkeypatch.setenv("TEST_RR_ORACLE_OUTPUTS_RAW_LOGITS", "maybe")
    with pytest.raises(ValueError, match="ORACLE_OUTPUTS_RAW_LOGITS"):
        OracleRerankerConfig.from_env("TEST_RR_")
