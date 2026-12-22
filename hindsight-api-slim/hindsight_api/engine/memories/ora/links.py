"""Oracle-specific semantic ANN link search over ``memory_units``."""

from __future__ import annotations

from collections.abc import Sequence

from ...db.oracle import OracleLiteralStr
from ...retain.types import EmbeddingLike, embedding_to_pgvector
from ...schema import fq_store_table as fq_table

# Bound the number of UNION ALL arms per round trip so normal retain batches run in
# one query (O(1)) while very large batches stay within Oracle SQL parse/bind limits.
_ORACLE_ANN_BATCH_SIZE = 32


async def ann_rows_ora(
    conn,
    bank_id: str,
    unit_ids: list[str],
    embeddings: Sequence[EmbeddingLike],
    fact_types: list[str],
    top_k: int,
) -> list[tuple[str, str, float]]:
    """Probe the Oracle vector index in bounded ``UNION ALL`` batches."""
    if top_k <= 0:
        return []
    if not unit_ids or not embeddings:
        return []

    table = fq_table("memory_units")
    lit_bank_id = OracleLiteralStr(bank_id)
    limit_k = int(top_k)
    candidates: list[tuple[str, str, float]] = []

    seeds = list(zip(unit_ids, embeddings, fact_types))
    for start in range(0, len(seeds), _ORACLE_ANN_BATCH_SIZE):
        chunk = seeds[start : start + _ORACLE_ANN_BATCH_SIZE]
        params: list[object] = [lit_bank_id]
        ft_params: dict[str, int] = {}
        arms: list[str] = []

        for idx, (_uid, emb, ft) in enumerate(chunk):
            ft_idx = ft_params.get(ft)
            if ft_idx is None:
                params.append(ft)
                ft_idx = len(params)
                ft_params[ft] = ft_idx
            params.append(embedding_to_pgvector(emb))
            emb_idx = len(params)

            core = (
                f"SELECT {idx} AS seed_idx, id, "
                f"1 - VECTOR_DISTANCE(embedding, TO_VECTOR(${emb_idx}), COSINE) AS similarity "
                f"FROM {table} "
                f"WHERE bank_id = $1 AND fact_type = ${ft_idx} AND embedding IS NOT NULL "
                f"ORDER BY VECTOR_DISTANCE(embedding, TO_VECTOR(${emb_idx}), COSINE) "
                f"FETCH APPROX FIRST {limit_k} ROWS ONLY"
            )
            arms.append(core if len(chunk) == 1 else f"SELECT * FROM ({core}) t{idx}")

        sql = "\nUNION ALL\n".join(arms)
        rows = await conn.fetch(sql, *params)
        for row in rows:
            seed_uid = chunk[int(row["seed_idx"])][0]
            candidates.append((seed_uid, str(row["id"]), row["similarity"]))

    return candidates


def archived_causal_links_sql() -> str:
    """Project archived JSON descriptors as RAW endpoints, matching the live half of the UNION."""
    return f"""
        SELECT d.from_unit_id, d.to_unit_id, d.link_type, d.weight
        FROM (
            SELECT a.bank_id,
                   CASE WHEN REGEXP_LIKE(REPLACE(j.src, '-', ''), '^[0-9A-Fa-f]{{32}}$')
                        THEN HEXTORAW(REPLACE(j.src, '-', '')) END AS from_unit_id,
                   CASE WHEN REGEXP_LIKE(REPLACE(j.dst, '-', ''), '^[0-9A-Fa-f]{{32}}$')
                        THEN HEXTORAW(REPLACE(j.dst, '-', '')) END AS to_unit_id,
                   j.link_type, j.weight
            FROM {fq_table("invalidated_memory_units")} a,
                 JSON_TABLE(a.causal_links, '$[*]' COLUMNS (
                     src VARCHAR2(36) PATH '$.from_unit_id',
                     dst VARCHAR2(36) PATH '$.to_unit_id',
                     link_type VARCHAR2(64) PATH '$.link_type',
                     weight NUMBER PATH '$.weight'
                 )) j
        ) d
        WHERE d.bank_id = $2
    """
