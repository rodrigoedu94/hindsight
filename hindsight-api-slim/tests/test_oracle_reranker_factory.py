"""Oracle settings belong to the selected reranker member, including in a mixed chain."""

import os
from dataclasses import replace
from unittest.mock import patch

import pytest

from hindsight_api.config import HindsightConfig
from hindsight_api.engine.cross_encoder import RRFPassthroughCrossEncoder, create_cross_encoder
from hindsight_api.engine.oracle_indb import OracleInDbCrossEncoder


def test_oracle_fallback_retains_its_own_model_batch_size_and_temperature():
    settings = {
        "HINDSIGHT_API_RERANKER_PROVIDER": "rrf",
        "HINDSIGHT_API_RERANKER_ORACLE_MODEL": "HS_PRIMARY",
        "HINDSIGHT_API_RERANKER_1_PROVIDER": "oracle",
        "HINDSIGHT_API_RERANKER_1_ORACLE_MODEL": "HS_SECONDARY",
        "HINDSIGHT_API_RERANKER_1_ORACLE_BATCH_SIZE": "13",
        "HINDSIGHT_API_RERANKER_1_ORACLE_SIGMOID_TEMPERATURE": "2.25",
        "HINDSIGHT_API_RERANKER_1_MAX_TOKENS_PER_CANDIDATE": "127",
    }
    with patch.dict(os.environ, settings, clear=True):
        config = HindsightConfig.from_env()
        primary, secondary = config.reranker_chain()
        with patch("hindsight_api.config.get_config", return_value=config):
            assert isinstance(create_cross_encoder(primary), RRFPassthroughCrossEncoder)
            model = create_cross_encoder(replace(secondary, provider="OrAcLe"))
    assert isinstance(model, OracleInDbCrossEncoder)
    assert model.model_name == "HS_SECONDARY"
    assert model.batch_size == 13
    assert model.sigmoid_temperature == 2.25
    assert model.max_tokens_per_candidate == 127


def test_unknown_provider_does_not_fall_back_to_oracle():
    with patch.dict(os.environ, {}, clear=True):
        member = HindsightConfig.from_env().reranker_chain()[0]
    with pytest.raises(ValueError, match="Unknown reranker provider: oracle-missing"):
        create_cross_encoder(replace(member, provider="oracle-missing"))
