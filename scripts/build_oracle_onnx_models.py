#!/usr/bin/env python3
"""Build optimized self-contained ONNX models for Oracle AI Database 26ai.

Produces single-BLOB ONNX graphs accepted directly by
``DBMS_VECTOR.LOAD_ONNX_MODEL`` (without OML4Py or Object Storage) for:

- ``hindsight-ai/hs-embed-1`` (``MiningFunction = EMBEDDING``, 384d ``FLOAT32``)
- ``hindsight-ai/hs-rerank-1`` (``MiningFunction = REGRESSION``, cross-encoder)

Key Wave-3 optimizations proven live on Oracle AI Database 26ai (``23.26.4.1.0``):

1. **Per-channel dynamic ``QInt8`` quantization** of transformer ``MatMul``
   weights (``DynamicQuantizeLinear`` + ``MatMulInteger``, opset 17, IR v8) for
   AVX-512 VNNI acceleration (``-55.6%`` single-session rerank latency,
   ``-47.4%`` warm embedding latency, ``-58%`` to ``-88%`` session PGA).
2. **Single shared ``SpmTokenizer`` node** for ``hs-rerank-1`` via
   ``Concat(input_a, input_b) -> SpmTokenizer -> Slice``, cutting cold session
   load latency and eliminating duplicate 256k-token BPE vocabularies in PGA.
3. **Basic ORT constant folding** (``ORT_ENABLE_BASIC``) before quantization.
4. **Optional parity verification** against the unquantized FP32 graph and
   optional BLOB upload via ``DBMS_VECTOR.LOAD_ONNX_MODEL``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import secrets
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_EMBED_REPO = "hindsight-ai/hs-embed-1"
DEFAULT_RERANK_REPO = "hindsight-ai/hs-rerank-1"
DEFAULT_MAX_SEQ_LEN = 512
DEFAULT_EMBED_DIM = 384
DEFAULT_MIN_COSINE = 0.98
_ORACLE_IDENT_MAX_LEN = 128
_SPECIAL_TOKENS_PER_PAIR = 3  # <bos> + <sep> + <eos>


@dataclass(frozen=True)
class BuildSpec:
    """Parameters governing one Oracle 26ai ONNX artifact build."""

    kind: str  # "embed" or "rerank"
    source_dir: Path
    output_path: Path
    precision: str = "qint8"  # "qint8" or "fp32"
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    shared_tokenizer: bool = True


def load_spm_tokenizer_attrs(tokenizer_json_path: Path) -> dict[str, str]:
    """Extract ``com.microsoft.extensions.SpmTokenizer`` attributes from ``tokenizer.json``."""
    payload = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    vocab = payload["model"]["vocab"]
    raw_merges = payload["model"]["merges"]
    merges = [
        m.replace("\n", "<0x0A>") if isinstance(m, str) else " ".join(m).replace("\n", "<0x0A>") for m in raw_merges
    ]
    added = {entry["content"]: entry["id"] for entry in payload.get("added_tokens", [])}
    return {
        "vocab": json.dumps(vocab, separators=(",", ":")),
        "merges": "\n".join(merges),
        "model_name": "Llama",
        "added_token": "\n".join(f"{token}={token_id}" for token, token_id in added.items()),
    }


def _optimize_core_graph(core_path: Path, opt_path: Path) -> Path:
    import onnx
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = str(opt_path)
    ort.InferenceSession(str(core_path), opts, providers=["CPUExecutionProvider"])
    model = onnx.load(str(opt_path))
    model.ir_version = 8
    onnx.save(model, str(opt_path))
    return opt_path


def _quantize_core_qint8(core_path: Path, quant_path: Path) -> Path:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(core_path),
        model_output=str(quant_path),
        op_types_to_quantize=["MatMul"],
        per_channel=True,
        weight_type=QuantType.QInt8,
        extra_options={"MatMulConstBOnly": True},
    )
    model = onnx.load(str(quant_path))
    model.ir_version = 8
    onnx.save(model, str(quant_path))
    return quant_path


def _prepare_core(core_path: Path, work_dir: Path, precision: str) -> Path:
    opt_path = _optimize_core_graph(core_path, work_dir / "core_opt.onnx")
    if precision == "fp32":
        return opt_path
    if precision == "qint8":
        return _quantize_core_qint8(opt_path, work_dir / "core_qint8.onnx")
    raise ValueError(f"Unsupported precision {precision!r}: expected 'qint8' or 'fp32'")


def _make_spm_node(attrs: dict[str, str], name: str, inp: str, outputs: list[str]) -> Any:
    from onnxruntime_extensions._cuops import SingleOpGraph

    graph = SingleOpGraph.build_graph("SpmTokenizer", **attrs)
    node = graph.node[0]
    node.name = name
    node.domain = "com.microsoft.extensions"
    node.input[0] = inp
    del node.output[:]
    node.output.extend(outputs)
    return node


def _build_embed_pre_model(attrs: dict[str, str], max_seq_len: int) -> Any:
    import onnx
    from onnx import TensorProto, helper

    spm_node = _make_spm_node(attrs, "spm_embed", "input", ["spm_ids", "spm_mask", "spm_offsets"])
    g_wrap = onnx.parser.parse_graph(
        f"""
pre_wrap (int64[batch, seq] spm_ids, int64[batch, seq] spm_mask)
    => (int64[batch, seq_out] input_ids, int64[batch, seq_out] attention_mask, int64[batch, seq_out] pool_mask)
{{
    c0 = Constant <value = int64[1] {{0}}> ()
    c1 = Constant <value = int64[1] {{1}}> ()
    c2 = Constant <value = int64[1] {{2}}> ()
    cmax = Constant <value = int64[1] {{{max_seq_len}}}> ()
    c_inf = Constant <value = int64[1] {{9223372036854775807}}> ()
    c0_scalar = Constant <value = int64 {{0}}> ()
    c1_scalar = Constant <value = int64 {{1}}> ()

    col0 = Slice (spm_ids, c0, c1, c1)
    col0_zeros = Mul (col0, c0)
    one_col = Add (col0_zeros, c1)
    two_col = Add (col0_zeros, c2)

    body_ids = Slice (spm_ids, c1, c_inf, c1)
    body_mask = Slice (spm_mask, c1, c_inf, c1)

    raw_ids = Concat <axis = 1> (two_col, body_ids, col0_zeros)
    pre_mask = Concat <axis = 1> (one_col, body_mask, col0_zeros)

    row_end = ReduceSum <keepdims = 1> (pre_mask, c1)
    sh = Shape (pre_mask)
    seq_len = Gather <axis = 0> (sh, c1_scalar)
    pos = Range (c0_scalar, seq_len, c1_scalar)
    pos_2d = Unsqueeze (pos, c0)

    is_eos = Equal (pos_2d, row_end)
    ids_eos = Where (is_eos, c1, raw_ids)
    pre_mask_b = Cast <to = 9> (pre_mask)
    final_mask_b = Or (pre_mask_b, is_eos)
    final_mask_full = Cast <to = 7> (final_mask_b)
    final_ids_full = Where (final_mask_b, ids_eos, c0)

    input_ids = Slice (final_ids_full, c0, cmax, c1)
    attention_mask = Slice (final_mask_full, c0, cmax, c1)
    pool_mask = Identity (attention_mask)
}}
"""
    )
    g_pre = helper.make_graph(
        [spm_node, *g_wrap.node],
        "hs_embed_1_pre",
        inputs=[helper.make_tensor_value_info("input", TensorProto.STRING, ["batch_size"])],
        outputs=list(g_wrap.output),
    )
    model = helper.make_model(
        g_pre,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft.extensions", 1)],
    )
    model.ir_version = 8
    return model


def _build_embed_post_model() -> Any:
    import onnx
    from onnx import helper

    g_post = onnx.parser.parse_graph(
        """
post_pool (float[batch, sequence, 384] last_hidden_state, int64[batch, sequence] attention_mask)
    => (float[batch, 384] embedding)
{
    c_axis1 = Constant <value = int64[1] {1}> ()
    c_axis2 = Constant <value = int64[1] {2}> ()
    c_eps = Constant <value = float[1] {1e-9}> ()
    c_max = Constant <value = float[1] {1e30}> ()
    mask_f = Cast <to = 1> (attention_mask)
    mask_3d = Unsqueeze (mask_f, c_axis2)
    masked = Mul (last_hidden_state, mask_3d)
    summed = ReduceSum <keepdims = 0> (masked, c_axis1)
    counts = ReduceSum <keepdims = 0> (mask_3d, c_axis1)
    counts_safe = Clip (counts, c_eps, c_max)
    pooled = Div (summed, counts_safe)
    norm = ReduceL2 <axes = [1], keepdims = 1> (pooled)
    norm_safe = Clip (norm, c_eps, c_max)
    embedding = Div (pooled, norm_safe)
}
"""
    )
    model = helper.make_model(g_post, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _build_rerank_tokenizer_nodes(attrs: dict[str, str], shared_tokenizer: bool) -> list[Any]:
    import onnx

    if not shared_tokenizer:
        return [
            _make_spm_node(attrs, "spm_a", "input_a", ["ids_a", "mask_a", "off_a"]),
            _make_spm_node(attrs, "spm_b", "input_b", ["ids_b", "mask_b", "off_b"]),
        ]

    g_concat = onnx.parser.parse_graph(
        """
concat_ab (string[batch_size] input_a, string[batch_size] input_b)
    => (string[both_n] both_inputs, int64[1] split_idx)
{
    both_inputs = Concat <axis = 0> (input_a, input_b)
    split_idx = Shape (input_a)
}
"""
    )
    spm_shared = _make_spm_node(attrs, "spm_shared", "both_inputs", ["ids_both", "mask_both", "off_both"])
    g_slice = onnx.parser.parse_graph(
        """
slice_ab (int64[both_n, seq] ids_both, int64[both_n, seq] mask_both, int64[1] split_idx)
    => (int64[batch_size, seq] ids_a, int64[batch_size, seq] mask_a,
        int64[batch_size, seq] ids_b, int64[batch_size, seq] mask_b)
{
    slice_c0 = Constant <value = int64[1] {0}> ()
    slice_c_inf = Constant <value = int64[1] {9223372036854775807}> ()
    ids_a = Slice (ids_both, slice_c0, split_idx, slice_c0)
    mask_a = Slice (mask_both, slice_c0, split_idx, slice_c0)
    ids_b = Slice (ids_both, split_idx, slice_c_inf, slice_c0)
    mask_b = Slice (mask_both, split_idx, slice_c_inf, slice_c0)
}
"""
    )
    return [*g_concat.node, spm_shared, *g_slice.node]


def _rerank_pair_subgraphs(max_seq_len: int) -> tuple[Any, Any]:
    import onnx

    content_budget = max(2, max_seq_len - _SPECIAL_TOKENS_PER_PAIR)
    # Guarantee each side at least half of the content budget when both overflow,
    # while letting a long query use unused document budget when query + doc <= B.
    half_budget = max(1, content_budget // 2)

    sub_pair = onnx.parser.parse_graph(
        f"""
pair_row (int64[La] ra, int64[La] ma, int64[Lb] rb, int64[Lb] mb)
    => (int64[Lp] pair_ids, int64[1] pair_len)
{{
    c0 = Constant <value = int64[1] {{0}}> ()
    c1 = Constant <value = int64[1] {{1}}> ()
    c2 = Constant <value = int64[1] {{2}}> ()
    chalf = Constant <value = int64[1] {{{half_budget}}}> ()
    cbudget = Constant <value = int64[1] {{{content_budget}}}> ()
    len_a_full = ReduceSum <keepdims = 1> (ma, c0)
    len_b_full = ReduceSum <keepdims = 1> (mb, c0)
    va_full = Slice (ra, c1, len_a_full, c0)
    vb_full = Slice (rb, c1, len_b_full, c0)
    len_d = Shape (vb_full)
    rem_for_q = Sub (cbudget, len_d)
    q_budget = Max (chalf, rem_for_q)
    va = Slice (va_full, c0, q_budget, c0)
    len_a_kept = Shape (va)
    doc_budget = Sub (cbudget, len_a_kept)
    vb = Slice (vb_full, c0, doc_budget, c0)
    pair_ids = Concat <axis = 0> (c2, va, c1, vb, c1)
    sh = Shape (pair_ids)
    pair_len = Slice (sh, c0, c1, c0)
}}
"""
    )
    sub_pad = onnx.parser.parse_graph(
        """
pad_row (int64[Lp] p, int64[1] max_len)
    => (int64[Lmax] padded_ids, int64[Lmax] padded_mask)
{
    c0 = Constant <value = int64[1] {0}> ()
    c1 = Constant <value = int64[1] {1}> ()
    sh = Shape (p)
    pad_n = Sub (max_len, sh)
    pads = Concat <axis = 0> (c0, pad_n)
    padded_ids = Pad <mode = "constant"> (p, pads, c0)
    ones = ConstantOfShape <value = int64[1] {1}> (sh)
    padded_mask = Pad <mode = "constant"> (ones, pads, c0)
}
"""
    )
    return sub_pair, sub_pad


def _build_rerank_pre_model(attrs: dict[str, str], max_seq_len: int, shared_tokenizer: bool) -> Any:
    from onnx import TensorProto, helper

    tok_nodes = _build_rerank_tokenizer_nodes(attrs, shared_tokenizer=shared_tokenizer)
    sub_pair, sub_pad = _rerank_pair_subgraphs(max_seq_len)
    seq_nodes = [
        helper.make_node("SplitToSequence", ["ids_a"], ["seq_ia"], axis=0, keepdims=0),
        helper.make_node("SplitToSequence", ["mask_a"], ["seq_ma"], axis=0, keepdims=0),
        helper.make_node("SplitToSequence", ["ids_b"], ["seq_ib"], axis=0, keepdims=0),
        helper.make_node("SplitToSequence", ["mask_b"], ["seq_mb"], axis=0, keepdims=0),
        helper.make_node(
            "SequenceMap", ["seq_ia", "seq_ma", "seq_ib", "seq_mb"], ["seq_pairs", "seq_lens"], body=sub_pair
        ),
        helper.make_node("ConcatFromSequence", ["seq_lens"], ["all_lens"], axis=0, new_axis=0),
        helper.make_node("ReduceMax", ["all_lens"], ["max_len"], axes=[0], keepdims=1),
        helper.make_node("SequenceMap", ["seq_pairs", "max_len"], ["seq_pids", "seq_pmasks"], body=sub_pad),
        helper.make_node("ConcatFromSequence", ["seq_pids"], ["input_ids"], axis=0, new_axis=1),
        helper.make_node("ConcatFromSequence", ["seq_pmasks"], ["attention_mask"], axis=0, new_axis=1),
    ]
    g_pre = helper.make_graph(
        [*tok_nodes, *seq_nodes],
        "hs_rerank_1_pre",
        inputs=[
            helper.make_tensor_value_info("input_a", TensorProto.STRING, ["batch_size"]),
            helper.make_tensor_value_info("input_b", TensorProto.STRING, ["batch_size"]),
        ],
        outputs=[
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "sequence"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "sequence"]),
        ],
    )
    model = helper.make_model(
        g_pre,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft.extensions", 1)],
    )
    model.ir_version = 8
    return model


def _build_rerank_post_model() -> Any:
    import onnx
    from onnx import helper

    g_post = onnx.parser.parse_graph(
        """
rerank_out (float[batch, 1] logits) => (float[batch] output)
{
    c1 = Constant <value = int64[1] {1}> ()
    output = Squeeze (logits, c1)
}
"""
    )
    model = helper.make_model(g_post, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _rename_node_inputs(node: Any, prefixed: dict[str, str]) -> None:
    for idx, item in enumerate(node.input):
        renamed = prefixed.get(item)
        if renamed is not None:
            node.input[idx] = renamed


def _strip_pre_input_prefix(model: Any, names: tuple[str, ...]) -> None:
    prefixed = {f"pre_{name}": name for name in names}
    for inp in model.graph.input:
        inp.name = prefixed.get(inp.name, inp.name)
    for node in model.graph.node:
        _rename_node_inputs(node, prefixed)


def build_oracle_onnx(spec: BuildSpec) -> Path:
    """Build a self-contained Oracle AI Database 26ai ONNX model according to *spec*."""
    import onnx
    from onnx import compose

    core_path = spec.source_dir / "onnx" / "model.onnx"
    tok_path = spec.source_dir / "tokenizer.json"
    if not core_path.exists() or not tok_path.exists():
        raise FileNotFoundError(f"Expected {core_path} and {tok_path} inside {spec.source_dir}")

    attrs = load_spm_tokenizer_attrs(tok_path)
    spec.output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="oracle_onnx_build_") as tmp:
        prepared_core = _prepare_core(core_path, Path(tmp), spec.precision)
        core_model = onnx.load(str(prepared_core))

        if spec.kind == "embed":
            m_pre = _build_embed_pre_model(attrs, spec.max_seq_len)
            m_post = _build_embed_post_model()
            m_pre_core = compose.merge_models(
                m_pre,
                core_model,
                io_map=[("input_ids", "input_ids"), ("attention_mask", "attention_mask")],
                prefix1="pre_",
                prefix2="",
            )
            m_full = compose.merge_models(
                m_pre_core,
                m_post,
                io_map=[("last_hidden_state", "last_hidden_state"), ("pre_pool_mask", "attention_mask")],
            )
            _strip_pre_input_prefix(m_full, ("input",))
        elif spec.kind == "rerank":
            m_pre = _build_rerank_pre_model(attrs, spec.max_seq_len, shared_tokenizer=spec.shared_tokenizer)
            m_post = _build_rerank_post_model()
            m_pre_core = compose.merge_models(
                m_pre,
                core_model,
                io_map=[("input_ids", "input_ids"), ("attention_mask", "attention_mask")],
                prefix1="pre_",
                prefix2="",
            )
            m_full = compose.merge_models(m_pre_core, m_post, io_map=[("logits", "logits")])
            _strip_pre_input_prefix(m_full, ("input_a", "input_b"))
        else:
            raise ValueError(f"Unsupported model kind {spec.kind!r}: expected 'embed' or 'rerank'")

    m_full.ir_version = 8
    onnx.save(m_full, str(spec.output_path))
    return spec.output_path


def download_hf_source(repo_id: str, target_dir: Path) -> Path:
    """Download ``tokenizer.json`` and ``onnx/model.onnx`` from HuggingFace Hub into *target_dir*."""
    from huggingface_hub import hf_hub_download

    target_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("config.json", "tokenizer.json", "onnx/model.onnx"):
        hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(target_dir))
    return target_dir


def oracle_load_metadata(kind: str) -> str:
    """Return the ``DBMS_VECTOR.LOAD_ONNX_MODEL`` JSON metadata string for *kind*."""
    if kind == "embed":
        return '{"function":"embedding","embeddingOutput":"embedding","input":{"input":["DATA"]}}'
    if kind == "rerank":
        return '{"function":"regression","regressionOutput":"output","input":{"input_a":["DATA1"],"input_b":["DATA2"]}}'
    raise ValueError(f"Unsupported model kind {kind!r}")


def _open_ort_session(onnx_path: Path) -> Any:
    import onnxruntime as ort
    import onnxruntime_extensions as ortx

    opts = ort.SessionOptions()
    opts.register_custom_ops_library(ortx.get_library_path())
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def _assert_finite_array(values: Any, label: str) -> Any:
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise RuntimeError(f"{label} produced non-finite or empty output")
    return arr


@dataclass(frozen=True)
class VerifySpec:
    """Verification thresholds and optional FP32 reference for ``verify_onnx_locally``."""

    expected_dim: int = DEFAULT_EMBED_DIM
    reference_onnx_path: Path | None = None
    min_cosine: float = DEFAULT_MIN_COSINE


@dataclass(frozen=True)
class OracleUploadSpec:
    """Target parameters for staged Oracle 26ai ONNX BLOB upload."""

    kind: str
    model_name: str
    database_url: str
    expected_dim: int = DEFAULT_EMBED_DIM


def _check_embed_reference(vecs: Any, probes: list[str], spec: VerifySpec) -> float | None:
    import numpy as np

    if spec.reference_onnx_path is None:
        return None
    ref_vecs = _assert_finite_array(
        _open_ort_session(spec.reference_onnx_path).run(["embedding"], {"input": probes})[0],
        "Reference embedding",
    )
    worst = min(float(np.dot(ref_vecs[i], vecs[i])) for i in range(len(probes)))
    if worst < spec.min_cosine:
        raise RuntimeError(f"Embedding cosine parity {worst:.5f} below threshold {spec.min_cosine:.5f}")
    return round(worst, 6)


def _assert_unit_norms(vecs: Any) -> float:
    import numpy as np

    norms = np.linalg.norm(vecs, axis=1)
    if not np.all(np.isfinite(norms)) or float(np.max(np.abs(norms - 1.0))) > 1e-2:
        raise RuntimeError(f"Embedding L2 norm out of bounds: {norms.tolist()}")
    return round(float(norms[0]), 6)


def _verify_embed_outputs(sess: Any, spec: VerifySpec) -> dict[str, Any]:
    probes = [
        "Oracle 26ai ONNX embedding smoke probe",
        "responsabilidade civil STJ dano moral pericia",
    ]
    vecs = _assert_finite_array(sess.run(["embedding"], {"input": probes})[0], "Embedding verification")
    if vecs.ndim != 2 or vecs.shape[1] != spec.expected_dim:
        raise RuntimeError(f"Embedding dimension mismatch: expected (*, {spec.expected_dim}), got {tuple(vecs.shape)}")
    summary: dict[str, Any] = {"dim": int(vecs.shape[1]), "l2_norm": _assert_unit_norms(vecs)}
    min_cos = _check_embed_reference(vecs, probes, spec)
    if min_cos is not None:
        summary["min_cosine_vs_ref"] = min_cos
    return summary


def _check_rerank_reference(
    scores: Any,
    queries: list[str],
    docs: list[str],
    reference_path: Path | None,
) -> float | None:
    if reference_path is None:
        return None
    ref_scores = _assert_finite_array(
        _open_ort_session(reference_path).run(["output"], {"input_a": queries, "input_b": docs})[0],
        "Reference reranker",
    ).reshape(-1)
    if (float(ref_scores[0]) - float(ref_scores[1])) * (float(scores[0]) - float(scores[1])) <= 0:
        raise RuntimeError("Reranker pairwise ordering disagrees with reference model")
    if (float(ref_scores[2]) - float(ref_scores[3])) * (float(scores[2]) - float(scores[3])) <= 0:
        raise RuntimeError("Reranker long-query pairwise ordering disagrees with reference model")
    return round(float(max(abs(ref_scores - scores))), 4)


def _assert_rerank_separation(scores: Any) -> tuple[float, float, float]:
    relevant, irrelevant, long_rel, long_irrel = (float(s) for s in scores)
    if relevant <= irrelevant:
        raise RuntimeError(f"Reranker sanity check failed: relevant={relevant:.4f} <= irrelevant={irrelevant:.4f}")
    if abs(long_rel - long_irrel) <= 1e-4:
        raise RuntimeError(
            f"Long-query reranker probe collapsed document scores ({long_rel:.5f} vs {long_irrel:.5f}); "
            "query tokens likely starved document tokens."
        )
    return round(relevant, 4), round(irrelevant, 4), round(long_rel - long_irrel, 4)


def _verify_rerank_outputs(sess: Any, reference_path: Path | None) -> dict[str, Any]:
    long_query = " ".join(["oracle", "hindsight", "reranker", "benchmark"] * 105)
    queries = ["Oracle 26ai ONNX reranker", "Oracle 26ai ONNX reranker", long_query, long_query]
    docs = [
        "Oracle AI Database 26ai executes ONNX rerankers in-database via PREDICTION().",
        "Chocolate cake recipe with butter and sugar.",
        "Oracle AI Database 26ai executes ONNX rerankers natively with QInt8 quantization.",
        "Traditional banana bread recipe with cinnamon and walnuts.",
    ]
    scores = _assert_finite_array(
        sess.run(["output"], {"input_a": queries, "input_b": docs})[0],
        "Reranker verification",
    ).reshape(-1)
    if scores.shape[0] != 4:
        raise RuntimeError(f"Reranker output length mismatch: expected 4, got {scores.shape[0]}")

    relevant, irrelevant, long_delta = _assert_rerank_separation(scores)
    summary: dict[str, Any] = {
        "relevant_logit": relevant,
        "irrelevant_logit": irrelevant,
        "long_query_delta": long_delta,
    }
    max_diff = _check_rerank_reference(scores, queries, docs, reference_path)
    if max_diff is not None:
        summary["max_abs_diff_vs_ref"] = max_diff
    return summary


def verify_onnx_locally(
    onnx_path: Path,
    kind: str,
    *,
    spec: VerifySpec | None = None,
) -> dict[str, Any]:
    """Run strict local ``onnxruntime`` verification (finite outputs, dim, long-query, optional FP32 parity)."""
    resolved = spec or VerifySpec()
    sess = _open_ort_session(onnx_path)
    if kind == "embed":
        return _verify_embed_outputs(sess, resolved)
    if kind == "rerank":
        return _verify_rerank_outputs(sess, resolved.reference_onnx_path)
    raise ValueError(f"Unsupported model kind {kind!r}")


def _staging_model_name(target_name: str) -> str:
    suffix = f"_STG_{secrets.token_hex(4).upper()}"
    prefix = target_name[: _ORACLE_IDENT_MAX_LEN - len(suffix)]
    return f"{prefix}{suffix}"


def _drop_oracle_model_quietly(
    cur: Any, model_name: str, db_error_cls: type[BaseException], *, warn_on_error: bool = False
) -> None:
    try:
        cur.execute("BEGIN DBMS_VECTOR.DROP_ONNX_MODEL(model_name => :m, force => TRUE); END;", {"m": model_name})
    except db_error_cls as exc:
        if warn_on_error:
            logger.warning("Failed to drop Oracle ONNX model %s: %s", model_name, exc)


def _load_oracle_model_blob(cur: Any, model_name: str, blob_bytes: bytes, kind: str) -> None:
    import oracledb

    meta = oracle_load_metadata(kind)
    cur.setinputsizes(b=oracledb.DB_TYPE_BLOB)
    cur.execute(
        f"BEGIN DBMS_VECTOR.LOAD_ONNX_MODEL(model_name => :m, model_data => :b, metadata => JSON('{meta}')); END;",
        {"m": model_name, "b": blob_bytes},
    )


def _smoke_probe_embed(cur: Any, model_name: str, expected_dim: int) -> None:
    cur.execute(f"SELECT VECTOR_EMBEDDING({model_name} USING :txt AS DATA) FROM DUAL", {"txt": "oracle smoke"})
    row = cur.fetchone()
    vec = list(row[0]) if row and row[0] is not None else []
    if len(vec) != expected_dim or not all(math.isfinite(float(x)) for x in vec):
        raise RuntimeError(
            f"Oracle in-DB probe failed for {model_name}: expected {expected_dim} finite floats, got len={len(vec)}"
        )


def _smoke_probe_rerank(cur: Any, model_name: str) -> None:
    cur.execute(
        f"SELECT PREDICTION({model_name} USING :q AS DATA1, :d AS DATA2) FROM DUAL",
        {"q": "oracle onnx reranker", "d": "Oracle 26ai executes ONNX rerankers in-database."},
    )
    row = cur.fetchone()
    value = row[0] if row else None
    if value is None or not math.isfinite(float(value)):
        raise RuntimeError(f"Oracle in-DB reranker probe returned non-finite/NULL for {model_name}")


def _smoke_probe_oracle_model(cur: Any, model_name: str, kind: str, expected_dim: int) -> None:
    if kind == "embed":
        _smoke_probe_embed(cur, model_name, expected_dim)
        return
    _smoke_probe_rerank(cur, model_name)


def load_into_oracle(onnx_path: Path, upload: OracleUploadSpec) -> None:
    """Validate *onnx_path* under a temporary staging model before replacing *upload.model_name*."""
    import oracledb
    from hindsight_api.engine.db.oracle import _oracle_connect_params
    from hindsight_api.engine.oracle_indb import validate_oracle_model_name

    validated = validate_oracle_model_name(upload.model_name)
    staging = validate_oracle_model_name(_staging_model_name(validated))
    blob_bytes = onnx_path.read_bytes()

    conn = oracledb.connect(**_oracle_connect_params(upload.database_url))
    try:
        cur = conn.cursor()
        try:
            staging_loaded, failed = False, False
            try:
                _load_oracle_model_blob(cur, staging, blob_bytes, upload.kind)
                staging_loaded = True
                _smoke_probe_oracle_model(cur, staging, upload.kind, upload.expected_dim)
                _drop_oracle_model_quietly(cur, validated, oracledb.DatabaseError)
                _load_oracle_model_blob(cur, validated, blob_bytes, upload.kind)
                _smoke_probe_oracle_model(cur, validated, upload.kind, upload.expected_dim)
            except BaseException as exc:
                failed = True
                if staging_loaded:
                    logger.warning("Oracle upload failed for %s; dropping staging %s: %s", validated, staging, exc)
                raise
            finally:
                if staging_loaded or failed:
                    _drop_oracle_model_quietly(cur, staging, oracledb.DatabaseError, warn_on_error=staging_loaded)
        finally:
            cur.close()
    finally:
        conn.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build optimized ONNX models for Oracle AI Database 26ai.")
    parser.add_argument("--kind", choices=("embed", "rerank"), required=True, help="Model role to build.")
    parser.add_argument("--repo-id", default=None, help="HuggingFace repo ID (defaults to hs-embed-1 / hs-rerank-1).")
    parser.add_argument(
        "--source-dir", type=Path, default=None, help="Existing local directory with tokenizer.json + onnx/model.onnx."
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination .onnx file path.")
    parser.add_argument("--precision", choices=("qint8", "fp32"), default="qint8", help="MatMul weight precision.")
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN, help="Max token sequence length.")
    parser.add_argument(
        "--expected-dim", type=int, default=DEFAULT_EMBED_DIM, help="Expected embedding dimension for verification."
    )
    parser.add_argument(
        "--reference-onnx", type=Path, default=None, help="Optional FP32 Oracle ONNX reference for parity checks."
    )
    parser.add_argument(
        "--no-shared-tokenizer", action="store_true", help="Disable shared SpmTokenizer deduplication (rerank)."
    )
    parser.add_argument("--verify", action="store_true", help="Run local onnxruntime smoke verification after build.")
    parser.add_argument(
        "--load-database-url", default=None, help="Optional Oracle URL to upload via DBMS_VECTOR.LOAD_ONNX_MODEL."
    )
    parser.add_argument(
        "--model-name", default=None, help="Target Oracle mining model name when --load-database-url is set."
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if not (16 <= args.max_seq_len <= 8192):
        raise ValueError(f"--max-seq-len must be in [16, 8192], got {args.max_seq_len}")
    if args.expected_dim <= 0:
        raise ValueError(f"--expected-dim must be positive, got {args.expected_dim}")
    if args.load_database_url and not args.model_name:
        raise ValueError("--model-name is required when --load-database-url is provided")


def _build_from_args(args: argparse.Namespace) -> Path:
    def _spec_for(source_dir: Path) -> BuildSpec:
        return BuildSpec(
            kind=args.kind,
            source_dir=source_dir,
            output_path=args.output,
            precision=args.precision,
            max_seq_len=args.max_seq_len,
            shared_tokenizer=not args.no_shared_tokenizer,
        )

    if args.source_dir is not None:
        return build_oracle_onnx(_spec_for(args.source_dir))
    repo_id = args.repo_id or (DEFAULT_EMBED_REPO if args.kind == "embed" else DEFAULT_RERANK_REPO)
    with tempfile.TemporaryDirectory(prefix="oracle_onnx_hf_") as tmp:
        return build_oracle_onnx(_spec_for(download_hf_source(repo_id, Path(tmp))))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    out_path = _build_from_args(args)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Built {out_path} ({size_mb:.2f} MB, kind={args.kind}, precision={args.precision}, max_seq={args.max_seq_len})"
    )
    if args.verify:
        verify_spec = VerifySpec(expected_dim=args.expected_dim, reference_onnx_path=args.reference_onnx)
        summary = verify_onnx_locally(out_path, args.kind, spec=verify_spec)
        print(f"Local ORT verification passed: {summary}")
    if args.load_database_url:
        upload = OracleUploadSpec(
            kind=args.kind,
            model_name=args.model_name,
            database_url=args.load_database_url,
            expected_dim=args.expected_dim,
        )
        load_into_oracle(out_path, upload)
        print(f"Loaded Oracle mining model {args.model_name.upper()} via staged DBMS_VECTOR.LOAD_ONNX_MODEL.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
