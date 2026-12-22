"""Construct a single reranker from its own configuration, before applying retry policy."""

from collections.abc import Callable

from ..config import (
    DEFAULT_DECISION_MODEL_MAX_REQUEST_TOKENS,
    DEFAULT_RERANKER_COHERE_TIMEOUT,
    DEFAULT_RERANKER_HINDSIGHT_MODEL,
    DEFAULT_RERANKER_TYPESAFE_BASE_URL,
    DEFAULT_RERANKER_TYPESAFE_MAX_CONCURRENT,
    DEFAULT_RERANKER_TYPESAFE_MODEL,
    HINDSIGHT_INFERENCE_URL,
    RerankerMemberConfig,
)
from . import cross_encoder as encoders
from .decision_model import DecisionModel
from .remote_retry import RetryPolicy


def _require_api_key(member: RerankerMemberConfig, key: str | None) -> str:
    if key:
        return key
    provider = member.provider.lower()
    setting = member.env_name(f"{provider.upper()}_API_KEY")
    raise ValueError(f"{setting} is required when {member.env_name('PROVIDER')} is '{provider}'")


def _tei(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    url = member.tei_url
    if not url:
        raise ValueError(f"{member.env_name('TEI_URL')} is required when {member.env_name('PROVIDER')} is 'tei'")
    return encoders.RemoteTEICrossEncoder(
        base_url=url,
        timeout=member.tei_http_timeout,
        batch_size=member.tei_batch_size,
        max_concurrent=member.tei_max_concurrent,
    )


def _local(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    local = encoders.LocalSTCrossEncoder(
        model_name=member.local_model,
        max_concurrent=member.local_max_concurrent,
        force_cpu=member.local_force_cpu,
        trust_remote_code=member.local_trust_remote_code,
        fp16=member.local_fp16,
        bucket_batching=member.local_bucket_batching,
        batch_size=member.local_batch_size,
        timeout=member.local_timeout,
    )
    from ..config import get_config

    if not get_config().local_models_shared:
        return local
    # Imported here: shared_models imports this module.
    from .shared_models import SharedLocalCrossEncoder

    return SharedLocalCrossEncoder(local)


def _cohere(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    api_key = _require_api_key(member, member.cohere_api_key)
    return encoders.CohereCrossEncoder(
        api_key=api_key,
        model=member.cohere_model,
        base_url=member.cohere_base_url,
        timeout=member.cohere_timeout,
        max_concurrent=member.cohere_max_concurrent,
    )


def _openrouter(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    api_key = member.openrouter_api_key
    if not api_key:
        shared = ", HINDSIGHT_API_OPENROUTER_API_KEY, or HINDSIGHT_API_LLM_API_KEY" if member.index == 0 else ""
        raise ValueError(
            f"{member.env_name('OPENROUTER_API_KEY')}{shared} is required "
            f"when {member.env_name('PROVIDER')} is 'openrouter'"
        )
    return encoders.CohereCrossEncoder(
        api_key=api_key,
        model=member.openrouter_model,
        base_url=member.openrouter_base_url,
        timeout=member.openrouter_timeout,
        extra_body=member.openrouter_extra_body,
    )


def _flashrank(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    return encoders.FlashRankCrossEncoder(
        model_name=member.flashrank_model,
        cache_dir=member.flashrank_cache_dir,
        cpu_mem_arena=member.flashrank_cpu_mem_arena,
        batch_size=member.flashrank_batch_size,
    )


def _onnx(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    onnx = member.onnx
    return encoders.OnnxCrossEncoder(
        model_id=onnx.model_id,
        model_path=onnx.model_path,
        tokenizer_name_or_path=onnx.tokenizer_name_or_path,
        onnx_file=onnx.file,
        max_tokens=onnx.max_tokens,
        batch_size=onnx.batch_size,
        threads=onnx.threads,
        max_concurrent=onnx.max_concurrent,
        cpu_mem_arena=onnx.cpu_mem_arena,
        timeout=onnx.timeout,
    )


def _litellm(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    return encoders.LiteLLMCrossEncoder(
        api_base=member.litellm_api_base,
        api_key=member.litellm_api_key,
        model=member.litellm_model,
        timeout=member.litellm_timeout,
    )


def _litellm_sdk(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    return encoders.LiteLLMSDKCrossEncoder(
        api_key=member.litellm_sdk_api_key or None,
        model=member.litellm_sdk_model,
        api_base=member.litellm_sdk_api_base,
        timeout=member.litellm_sdk_timeout,
    )


def _zeroentropy(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    api_key = _require_api_key(member, member.zeroentropy_api_key)
    return encoders.ZeroEntropyCrossEncoder(
        api_key=api_key,
        model=member.zeroentropy_model,
        base_url=member.zeroentropy_base_url,
        timeout=member.zeroentropy_timeout,
    )


def _siliconflow(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    api_key = _require_api_key(member, member.siliconflow_api_key)
    return encoders.SiliconFlowCrossEncoder(
        api_key=api_key,
        model=member.siliconflow_model,
        base_url=member.siliconflow_base_url,
        timeout=member.siliconflow_timeout,
    )


def _nvidia(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    api_key = _require_api_key(member, member.nvidia_api_key)
    return encoders.NvidiaCrossEncoder(
        api_key=api_key,
        model=member.nvidia_model,
        base_url=member.nvidia_base_url,
        timeout=member.nvidia_timeout,
        batch_size=member.nvidia_batch_size,
        max_concurrent=member.nvidia_max_concurrent,
    )


def _google(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    project_id = member.google_project_id
    if not project_id:
        shared = " (or HINDSIGHT_API_LLM_VERTEXAI_PROJECT_ID)" if member.index == 0 else ""
        raise ValueError(
            f"{member.env_name('GOOGLE_PROJECT_ID')}{shared} is required when {member.env_name('PROVIDER')} is 'google'"
        )
    return encoders.GoogleCrossEncoder(
        project_id=project_id,
        model=member.google_model,
        service_account_key=member.google_service_account_key,
        timeout=member.google_timeout,
    )


def _alibaba(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    api_key = _require_api_key(member, member.alibaba_api_key)
    return encoders.AlibabaCloudCrossEncoder(
        api_key=api_key,
        model=member.alibaba_model,
        timeout=member.alibaba_timeout,
        rerank_url=member.alibaba_base_url,
        instruct=member.alibaba_instruct,
    )


def _typesafe(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    encoders.logger.warning(
        "Reranker provider 'typesafe' is deprecated and will be removed in a future release. "
        "Set up the shared decision model instead (HINDSIGHT_API_DECISION_MODEL_PROVIDER=typesafe "
        "and HINDSIGHT_API_DECISION_MODEL_API_KEY): recall then ranks with it in place of the reranker."
    )
    api_key = _require_api_key(member, member.typesafe_api_key)
    # Imported here: the decision rerankers subclass CrossEncoderModel from this module.
    from .search.decision_reranker import ListwiseDecisionReranker

    engine = DecisionModel(
        provider="typesafe",
        api_key=api_key,
        # Tolerate an unset-but-present value ("VAR=" in a compose file) by falling back.
        model=member.typesafe_model or DEFAULT_RERANKER_TYPESAFE_MODEL,
        base_url=member.typesafe_base_url or DEFAULT_RERANKER_TYPESAFE_BASE_URL,
        timeout=member.typesafe_timeout,
        max_concurrent=member.typesafe_max_concurrent or DEFAULT_RERANKER_TYPESAFE_MAX_CONCURRENT,
        # Jev's own window, less a margin (counted with HINDSIGHT_API_TOKENIZER_ENCODING). Named, not
        # None: None means an endpoint that fits requests itself, and then nothing is cut (#6555).
        max_request_tokens=DEFAULT_DECISION_MODEL_MAX_REQUEST_TOKENS,
        tokenizer=None,
        # predict() retries the whole call with the reranker's policy, as for every remote member.
        retry_policy=RetryPolicy(max_retries=0),
    )
    return ListwiseDecisionReranker(engine, prune=member.typesafe_prune_candidates)


def _hindsight(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    # Imported here: cloud_auth pulls in aiohttp's server, which only this provider needs.
    from .providers.cloud_auth import saved_api_key

    api_key = member.hindsight_api_key or saved_api_key()
    if not api_key:
        raise ValueError(
            f"{member.env_name('HINDSIGHT_API_KEY')} is required when {member.env_name('PROVIDER')} is "
            "'hindsight' (or run `hindsight-admin cloud login`)"
        )
    # Hindsight Inference speaks Cohere's /v1/rerank, so the Cohere-compatible client serves it.
    return encoders.CohereCrossEncoder(
        api_key=api_key,
        model=DEFAULT_RERANKER_HINDSIGHT_MODEL,
        base_url=f"{HINDSIGHT_INFERENCE_URL}/v1/rerank",
        timeout=DEFAULT_RERANKER_COHERE_TIMEOUT,
    )


def _rrf(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    return encoders.RRFPassthroughCrossEncoder()


def _jina_mlx(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    return encoders.JinaMLXCrossEncoder()


def _oracle(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    from .oracle_indb import create_oracle_cross_encoder

    return create_oracle_cross_encoder(member)


_FACTORIES: dict[str, Callable[[RerankerMemberConfig], encoders.CrossEncoderModel]] = {
    "tei": _tei,
    "local": _local,
    "cohere": _cohere,
    "openrouter": _openrouter,
    "flashrank": _flashrank,
    "onnx": _onnx,
    "litellm": _litellm,
    "litellm-sdk": _litellm_sdk,
    "zeroentropy": _zeroentropy,
    "siliconflow": _siliconflow,
    "nvidia": _nvidia,
    "google": _google,
    "alibaba": _alibaba,
    "typesafe": _typesafe,
    "hindsight": _hindsight,
    "rrf": _rrf,
    "jina-mlx": _jina_mlx,
    "oracle": _oracle,
}


def create_backend(member: RerankerMemberConfig) -> encoders.CrossEncoderModel:
    provider = member.provider.lower()
    build = _FACTORIES.get(provider)
    if build is None:
        raise ValueError(
            f"Unknown reranker provider: {provider}. Supported: 'local', 'tei', 'cohere', 'zeroentropy', 'siliconflow', 'nvidia', 'typesafe', 'hindsight', 'alibaba', 'google', 'flashrank', 'onnx', 'oracle', 'litellm', 'litellm-sdk', 'rrf', 'jina-mlx'"
        )
    return build(member)
