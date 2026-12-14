"""Unit tests for ``scripts/build_oracle_onnx_models.py`` (Wave-3 ONNX builder hardening)."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest


def _load_builder_module() -> Any:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "build_oracle_onnx_models.py"
    spec = importlib.util.spec_from_file_location("build_oracle_onnx_models", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


class _FakeUploadDbError(Exception):
    pass


class _FakeStagedCursor:
    def __init__(
        self,
        *,
        fail_staging_probe: bool,
        fail_target_load: bool = False,
        fail_target_probe: bool = False,
        fail_staging_drop: bool = False,
    ) -> None:
        self.fail_staging_probe = fail_staging_probe
        self.fail_target_load = fail_target_load
        self.fail_target_probe = fail_target_probe
        self.fail_staging_drop = fail_staging_drop
        self.ops: list[tuple[str, str]] = []
        self._last_op = ""
        self._last_model = ""

    def setinputsizes(self, **_kwargs: object) -> None:
        pass

    def execute(self, sql: str, params: dict[str, Any]) -> None:
        if "LOAD_ONNX_MODEL" in sql:
            model = str(params["m"])
            self.ops.append(("LOAD", model))
            self._last_op = "LOAD"
            self._last_model = model
            if self.fail_target_load and not model.startswith("HS_RERANK_1_STG_"):
                raise _FakeUploadDbError("ORA-40222 target load failure")
        elif "DROP_ONNX_MODEL" in sql:
            model = str(params["m"])
            self.ops.append(("DROP", model))
            self._last_op = "DROP"
            self._last_model = model
            if self.fail_staging_drop and "_STG_" in model:
                raise _FakeUploadDbError("ORA-40299 staging drop failure")
        elif "PREDICTION(" in sql:
            model = sql.split("PREDICTION(", 1)[1].split(" ", 1)[0]
            self.ops.append(("PROBE", model))
            self._last_op = "PROBE"
            self._last_model = model

    def fetchone(self) -> tuple[float]:
        if self.fail_staging_probe and self._last_op == "PROBE" and "_STG_" in self._last_model:
            return (float("nan"),)
        if self.fail_target_probe and self._last_op == "PROBE" and "_STG_" not in self._last_model:
            return (float("nan"),)
        return (1.25,)

    def close(self) -> None:
        pass


def _run_staged_upload(
    mod: Any,
    onnx_file: Path,
    *,
    fail_staging_probe: bool,
    fail_target_load: bool = False,
    fail_target_probe: bool = False,
    fail_staging_drop: bool = False,
) -> list[tuple[str, str]]:
    cur = _FakeStagedCursor(
        fail_staging_probe=fail_staging_probe,
        fail_target_load=fail_target_load,
        fail_target_probe=fail_target_probe,
        fail_staging_drop=fail_staging_drop,
    )
    conn = Mock(cursor=Mock(return_value=cur), close=Mock())
    fake_oracledb = types.SimpleNamespace(
        DB_TYPE_BLOB="BLOB",
        DatabaseError=_FakeUploadDbError,
        connect=Mock(return_value=conn),
    )
    upload = mod.OracleUploadSpec(
        kind="rerank",
        model_name="HS_RERANK_1",
        database_url="oracle://u:p@localhost:1521/FREEPDB1",
    )
    with patch.dict(sys.modules, {"oracledb": fake_oracledb}):
        if fail_staging_probe or fail_target_probe:
            with pytest.raises(RuntimeError, match="non-finite"):
                mod.load_into_oracle(onnx_file, upload)
        elif fail_target_load:
            with pytest.raises(_FakeUploadDbError, match="ORA-40222"):
                mod.load_into_oracle(onnx_file, upload)
        else:
            mod.load_into_oracle(onnx_file, upload)
    return cur.ops


def test_verify_rejects_nan_bad_dim_bad_parity_and_collapsed_long_query(tmp_path: Path) -> None:
    """Finding #5 & #6: --verify rejects NaN, wrong dim, bad parity, and collapsed long-query scores."""
    mod = _load_builder_module()
    dummy_model = tmp_path / "m.onnx"
    dummy_model.write_bytes(b"onnx")

    nan_emb_sess = Mock(run=Mock(return_value=[np.full((2, 384), np.nan, dtype=np.float32)]))
    with patch.object(mod, "_open_ort_session", return_value=nan_emb_sess):
        with pytest.raises(RuntimeError, match="non-finite"):
            mod.verify_onnx_locally(dummy_model, "embed", spec=mod.VerifySpec(expected_dim=384))

    wrong_dim = np.zeros((2, 128), dtype=np.float32)
    wrong_dim[:, 0] = 1.0
    with patch.object(mod, "_open_ort_session", return_value=Mock(run=Mock(return_value=[wrong_dim]))):
        with pytest.raises(RuntimeError, match="dimension mismatch"):
            mod.verify_onnx_locally(dummy_model, "embed", spec=mod.VerifySpec(expected_dim=384))

    vec_a = np.zeros((2, 384), dtype=np.float32)
    vec_a[:, 0] = 1.0
    vec_b = np.zeros((2, 384), dtype=np.float32)
    vec_b[:, 1] = 1.0
    ref_path = tmp_path / "ref.onnx"
    ref_path.write_bytes(b"ref")
    with patch.object(
        mod,
        "_open_ort_session",
        side_effect=[Mock(run=Mock(return_value=[vec_a])), Mock(run=Mock(return_value=[vec_b]))],
    ):
        with pytest.raises(RuntimeError, match="cosine parity"):
            mod.verify_onnx_locally(
                dummy_model, "embed", spec=mod.VerifySpec(expected_dim=384, reference_onnx_path=ref_path)
            )

    nan_rerank = Mock(run=Mock(return_value=[np.array([1.0, np.nan, 2.0, -1.0], dtype=np.float32)]))
    with patch.object(mod, "_open_ort_session", return_value=nan_rerank):
        with pytest.raises(RuntimeError, match="non-finite"):
            mod.verify_onnx_locally(dummy_model, "rerank")

    collapsed = Mock(run=Mock(return_value=[np.array([4.0, -2.0, -1.97145, -1.97145], dtype=np.float32)]))
    with patch.object(mod, "_open_ort_session", return_value=collapsed):
        with pytest.raises(RuntimeError, match="collapsed document scores"):
            mod.verify_onnx_locally(dummy_model, "rerank")

    good_rerank = Mock(run=Mock(return_value=[np.array([4.5, -3.2, 3.8, -4.1], dtype=np.float32)]))
    with patch.object(mod, "_open_ort_session", return_value=good_rerank):
        res = mod.verify_onnx_locally(dummy_model, "rerank")
    assert res["long_query_delta"] > 0

    inverted_long = Mock(run=Mock(return_value=[np.array([4.5, -3.2, -4.1, 3.8], dtype=np.float32)]))
    ref_rerank = Mock(run=Mock(return_value=[np.array([4.5, -3.2, 3.8, -4.1], dtype=np.float32)]))
    with patch.object(mod, "_open_ort_session", side_effect=[inverted_long, ref_rerank]):
        with pytest.raises(RuntimeError, match="long-query pairwise ordering disagrees"):
            mod.verify_onnx_locally(dummy_model, "rerank", spec=mod.VerifySpec(reference_onnx_path=ref_path))


def test_staged_upload_preserves_target_on_failure_and_promotes_on_success(tmp_path: Path) -> None:
    """Finding #6: load_into_oracle validates a staging model first and never drops target on failure."""
    mod = _load_builder_module()
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"fake-onnx-blob")

    failed_ops = _run_staged_upload(mod, onnx_file, fail_staging_probe=True)
    assert failed_ops[0][0] == "LOAD" and failed_ops[0][1].startswith("HS_RERANK_1_STG_")
    assert failed_ops[1] == ("PROBE", failed_ops[0][1])
    assert failed_ops[2] == ("DROP", failed_ops[0][1])
    assert all(name != "HS_RERANK_1" for _, name in failed_ops)

    target_load_failed_ops = _run_staged_upload(mod, onnx_file, fail_staging_probe=False, fail_target_load=True)
    stg_rollback = target_load_failed_ops[0][1]
    assert target_load_failed_ops == [
        ("LOAD", stg_rollback),
        ("PROBE", stg_rollback),
        ("DROP", "HS_RERANK_1"),
        ("LOAD", "HS_RERANK_1"),
        ("DROP", stg_rollback),
    ]

    ok_ops = _run_staged_upload(mod, onnx_file, fail_staging_probe=False)
    stg = ok_ops[0][1]
    assert stg.startswith("HS_RERANK_1_STG_")
    assert ok_ops == [
        ("LOAD", stg),
        ("PROBE", stg),
        ("DROP", "HS_RERANK_1"),
        ("LOAD", "HS_RERANK_1"),
        ("PROBE", "HS_RERANK_1"),
        ("DROP", stg),
    ]


def test_promotion_failure_drops_and_logs_staging_model(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """LIN-513 #3: promotion failure (load or probe) drops staging and logs staging name on error."""
    import logging

    mod = _load_builder_module()
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"fake-onnx-blob")

    with caplog.at_level(logging.WARNING):
        probe_fail_ops = _run_staged_upload(mod, onnx_file, fail_staging_probe=False, fail_target_probe=True)
    stg = probe_fail_ops[0][1]
    assert probe_fail_ops == [
        ("LOAD", stg),
        ("PROBE", stg),
        ("DROP", "HS_RERANK_1"),
        ("LOAD", "HS_RERANK_1"),
        ("PROBE", "HS_RERANK_1"),
        ("DROP", stg),
    ]
    assert stg in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        drop_fail_ops = _run_staged_upload(
            mod,
            onnx_file,
            fail_staging_probe=False,
            fail_target_load=True,
            fail_staging_drop=True,
        )
    stg_drop_fail = drop_fail_ops[0][1]
    assert ("DROP", stg_drop_fail) in drop_fail_ops
    assert stg_drop_fail in caplog.text


def test_builder_script_helpers_and_cli_defaults(tmp_path: Path) -> None:
    mod = _load_builder_module()

    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text(
        '{"model":{"vocab":{"a":0,"b":1},"merges":["a b","a\\nb"]},"added_tokens":[{"content":"<bos>","id":2}]}',
        encoding="utf-8",
    )
    attrs = mod.load_spm_tokenizer_attrs(tok_file)
    assert attrs["model_name"] == "Llama"
    assert "<0x0A>" in attrs["merges"]
    assert attrs["added_token"] == "<bos>=2"
    assert '"embedding"' in mod.oracle_load_metadata("embed")
    assert '"regression"' in mod.oracle_load_metadata("rerank")
    parsed = mod.parse_args(["--kind", "rerank", "--output", str(tmp_path / "out.onnx")])
    assert parsed.precision == "qint8"
    assert parsed.max_seq_len == 512
    assert parsed.expected_dim == 384
    assert parsed.no_shared_tokenizer is False


def test_rerank_pair_subgraph_preserves_document_tokens_for_long_query() -> None:
    """Finding #5: a 400-token query caps query tokens and keeps distinct document tokens + EOS."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    mod = _load_builder_module()

    sub_pair, _ = mod._rerank_pair_subgraphs(max_seq_len=512)
    model = onnx.helper.make_model(sub_pair, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    ra = np.array([204, *range(1000, 1400)], dtype=np.int64)
    ma = np.ones_like(ra, dtype=np.int64)
    rb_doc1 = np.array([204, 5001, 5002, 5003, 5004], dtype=np.int64)
    rb_doc2 = np.array([204, 9001, 9002, 9003, 9004], dtype=np.int64)
    mb = np.ones_like(rb_doc1, dtype=np.int64)

    ids1, len1 = sess.run(None, {"ra": ra, "ma": ma, "rb": rb_doc1, "mb": mb})
    ids2, len2 = sess.run(None, {"ra": ra, "ma": ma, "rb": rb_doc2, "mb": mb})

    assert int(len1[0]) == len(ids1) <= 512
    assert int(len2[0]) == len(ids2) <= 512
    assert int(ids1[0]) == 2 and int(ids1[-1]) == 1
    assert int(ids2[0]) == 2 and int(ids2[-1]) == 1
    assert not np.array_equal(ids1, ids2)
    assert [5001, 5002, 5003, 5004] == ids1[-5:-1].tolist()
    assert [9001, 9002, 9003, 9004] == ids2[-5:-1].tolist()


def test_rerank_pair_subgraph_dynamic_budget_distinguishes_260_token_query_tails() -> None:
    """Dynamic budget keeps full ~260-token queries (civil vs penal) when query + doc <= 509."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    mod = _load_builder_module()

    sub_pair, _ = mod._rerank_pair_subgraphs(max_seq_len=512)
    model = onnx.helper.make_model(sub_pair, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    shared_prefix = list(range(1000, 1259))  # 259 shared tokens
    ra_civil = np.array([204, *shared_prefix, 7777], dtype=np.int64)  # 260 query tokens
    ra_penal = np.array([204, *shared_prefix, 8888], dtype=np.int64)  # 260 query tokens
    ma = np.ones_like(ra_civil, dtype=np.int64)
    rb_short_doc = np.array([204, 5001, 5002], dtype=np.int64)  # 2 doc tokens -> 260 + 2 + 3 = 265/512
    mb_short_doc = np.ones_like(rb_short_doc, dtype=np.int64)

    ids_civil, len_civil = sess.run(None, {"ra": ra_civil, "ma": ma, "rb": rb_short_doc, "mb": mb_short_doc})
    ids_penal, len_penal = sess.run(None, {"ra": ra_penal, "ma": ma, "rb": rb_short_doc, "mb": mb_short_doc})

    assert int(len_civil[0]) == len(ids_civil) == 265
    assert int(len_penal[0]) == len(ids_penal) == 265
    assert not np.array_equal(ids_civil, ids_penal)
    assert int(ids_civil[260]) == 7777
    assert int(ids_penal[260]) == 8888
    assert ids_civil[-4:].tolist() == [1, 5001, 5002, 1]

    # When both exceed B=509, query gets half (254) and document gets remaining (255) + 3 special = 512.
    ra_overflow = np.array([204, *range(2000, 2400)], dtype=np.int64)
    rb_overflow = np.array([204, *range(3000, 3400)], dtype=np.int64)
    ma_over = np.ones_like(ra_overflow, dtype=np.int64)
    mb_over = np.ones_like(rb_overflow, dtype=np.int64)
    ids_over, len_over = sess.run(None, {"ra": ra_overflow, "ma": ma_over, "rb": rb_overflow, "mb": mb_over})
    assert int(len_over[0]) == len(ids_over) == 512
    assert ids_over[0] == 2 and ids_over[255] == 1 and ids_over[-1] == 1
