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
