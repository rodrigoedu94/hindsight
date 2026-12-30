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


@pytest.mark.asyncio
async def test_oracle_defaults_and_serving_member_after_failover() -> None:
    from hindsight_api.engine.cross_encoder import _served_member, create_cross_encoder_from_env

    settings = {"HINDSIGHT_API_RERANKER_PROVIDER": "oracle", "HINDSIGHT_API_RERANKER_1_PROVIDER": "rrf"}
    with patch.dict(os.environ, settings, clear=True):
        with patch("hindsight_api.config.get_config", return_value=HindsightConfig.from_env()):
            chain = create_cross_encoder_from_env()

    pairs = [("q", "second"), ("q", "first")]
    with (
        patch.object(OracleInDbCrossEncoder, "initialize"),
        patch.object(OracleInDbCrossEncoder, "predict", side_effect=[[0.2, 0.9], RuntimeError("offline")]) as predict,
    ):
        assert await chain.predict(pairs) == [0.2, 0.9]
        primary = _served_member.get()
        assert isinstance(primary, OracleInDbCrossEncoder)
        assert primary.model_name == "HS_RERANK_1"
        assert primary.batch_size == 32
        assert primary.max_concurrent == 4
        assert primary.max_chars == 4000
        assert primary.query_focus_window is True
        assert primary.timeout == 60
        assert primary.retry_policy is not None

        assert await chain.predict(pairs) == [0.5, 0.5]
        fallback = _served_member.get()
        assert isinstance(fallback, RRFPassthroughCrossEncoder)
        assert fallback.retry_policy is None
        assert await chain.predict(pairs) == [0.5, 0.5]
        assert predict.await_count == 2


@pytest.mark.parametrize("provider", ["cohere", "openrouter", "siliconflow", "nvidia", "alibaba", "zeroentropy"])
def test_missing_fallback_key_names_only_the_indexed_setting(provider: str) -> None:
    settings = {"HINDSIGHT_API_RERANKER_PROVIDER": "rrf", "HINDSIGHT_API_RERANKER_1_PROVIDER": provider}
    with patch.dict(os.environ, settings, clear=True):
        member = HindsightConfig.from_env().reranker_chain()[1]
    with pytest.raises(ValueError) as error:
        create_cross_encoder(member)
    assert str(error.value) == (
        f"HINDSIGHT_API_RERANKER_1_{provider.upper()}_API_KEY is required "
        f"when HINDSIGHT_API_RERANKER_1_PROVIDER is '{provider}'"
    )
