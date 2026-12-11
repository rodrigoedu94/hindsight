"""Unit tests for isolated Oracle semantic ANN link search (engine/memories/ora/links.py)."""

from __future__ import annotations

import array
from unittest.mock import AsyncMock, MagicMock

import pytest

from hindsight_api.engine.db.oracle import OracleConnection, OracleLiteralStr, _convert_arg, _rewrite_pg_to_oracle
from hindsight_api.engine.memories.ora.links import _ORACLE_ANN_BATCH_SIZE, ann_rows_ora
from hindsight_api.engine.memories.pg.links import compute_semantic_links_ann


def _oracle_mock_conn() -> MagicMock:
    conn = MagicMock()
    conn.backend_type = "oracle"
    conn.fetch = AsyncMock(return_value=[])
    return conn


@pytest.mark.asyncio
async def test_ann_rows_ora_wraps_uuid_bank_id_and_batches_into_single_union_all() -> None:
    uuid_bank = "11111111-2222-3333-4444-555555555555"
    conn = _oracle_mock_conn()
    conn.fetch = AsyncMock(
        return_value=[
            {"seed_idx": 0, "id": "nbr-a", "similarity": 0.92},
            {"seed_idx": 1, "id": "nbr-b", "similarity": 0.88},
        ]
    )

    links = await compute_semantic_links_ann(
        conn,
        uuid_bank,
        ["u1", "u2"],
        [[0.1, 0.2], [0.3, 0.4]],
        fact_types=["world", "experience"],
        top_k=10,
        threshold=0.8,
    )

    assert conn.fetch.await_count == 1
    sql, *params = conn.fetch.await_args.args
    assert isinstance(params[0], OracleLiteralStr)
    assert isinstance(_convert_arg(params[0]), str)
    assert "UNION ALL" in sql
    assert sql.count("FETCH APPROX FIRST 10 ROWS ONLY") == 2
    assert links == [
        ("u1", "nbr-a", "semantic", 0.92, None),
        ("u2", "nbr-b", "semantic", 0.88, None),
    ]

    # Verify rewritten SQL preserves FETCH APPROX and detects all vector binds.
    rewritten, ignore_dup, ret_cols = _rewrite_pg_to_oracle(sql)
    assert not ignore_dup
    assert ret_cols is None
    assert rewritten.count("FETCH APPROX FIRST 10 ROWS ONLY") == 2
    param_map = {str(i + 1): _convert_arg(v) for i, v in enumerate(params)}
    OracleConnection._bind_vectors_natively(rewritten, param_map)
    assert isinstance(param_map["3"], array.array)
    assert isinstance(param_map["5"], array.array)
    assert param_map["2"] == "world"
    assert param_map["4"] == "experience"


@pytest.mark.asyncio
async def test_ann_rows_ora_chunks_large_batches_above_batch_size() -> None:
    conn = _oracle_mock_conn()
    n_seeds = _ORACLE_ANN_BATCH_SIZE + 3
    unit_ids = [f"u-{i}" for i in range(n_seeds)]
    embeddings = [[float(i), 0.5] for i in range(n_seeds)]
    fact_types = ["world"] * n_seeds

    await ann_rows_ora(conn, "bank-1", unit_ids, embeddings, fact_types, top_k=5)

    assert conn.fetch.await_count == 2
    first_sql, *first_params = conn.fetch.await_args_list[0].args
    second_sql, *second_params = conn.fetch.await_args_list[1].args
    assert first_sql.count("FETCH APPROX FIRST 5 ROWS ONLY") == _ORACLE_ANN_BATCH_SIZE
    assert second_sql.count("FETCH APPROX FIRST 5 ROWS ONLY") == 3
    # Distinct fact_types are deduplicated per chunk: 1 bank_id + 1 fact_type + N embeddings.
    assert len(first_params) == 2 + _ORACLE_ANN_BATCH_SIZE
    assert len(second_params) == 2 + 3
