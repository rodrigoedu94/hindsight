"""Oracle AI Database 26ai SQL/PGQ (GRAPH_TABLE) query builders (LIN-273).

Isolated under ``engine/memories/ora/`` so Oracle SQL/PGQ logic stays decoupled
from PostgreSQL SQL and avoids bloating ``ops_oracle.py``. All queries use
explicit 1-hop / 2-hop patterns (never referencing properties on quantified
variable-length edges) to avoid ``ORA-40998``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from ...db.ops import LinkExpansionRows, UpdatedWindow, memory_unit_columns
from ...db.oracle import OracleLiteralStr
from .slim_recall import PgqExpandedCteSpec, active_pgq_projection, build_pgq_expanded_cte

# GRAPH_TABLE rejects the driver's inferred DATE bind in timestamp predicates.
_PGQ_TIMESTAMP_BIND = "CAST({} AS TIMESTAMP WITH TIME ZONE)"


def _mu_index_only_view(mu_table: str, fact_type_sql: str, window: UpdatedWindow) -> str:
    """Isolate ``memory_units`` candidate filtering to covering index ``IDX_MU_ID_FT_UPD``.

    Without ``NO_MERGE`` + ``INDEX_FFS(mu IDX_MU_ID_FT_UPD)``, the Oracle CBO merges
    ``obs_top`` / ``sem_scores`` / ``causal_scores`` and chooses ``PARTITION LIST ALL ->
    TABLE ACCESS FULL MEMORY_UNITS`` (~942.9 ms, 22,717 disk reads vs ~38.7 ms, 0 disk
    reads index-only). ``bank_id`` is deliberately omitted from this view because
    ``IDX_MU_ID_FT_UPD`` covers ``(id, fact_type, updated_at)`` only; explicit ``bank_id``
    isolation runs post-Top-K on the ``<= budget`` hydration join (or in
    ``hydrate_results_ora`` under slim id-only projection).
    """
    return f"""(
                    SELECT /*+ NO_MERGE INDEX_FFS(mu IDX_MU_ID_FT_UPD) */ mu.id
                    FROM {mu_table} mu
                    WHERE mu.fact_type = {fact_type_sql}
                      {window.clause("mu", bind_template=_PGQ_TIMESTAMP_BIND)}
                )"""


def build_pgq_entity_expansion_cte(
    graph_name: str,
    mu_table: str,
    per_entity_limit: int,
    window: UpdatedWindow,
    *,
    bank_id_bind: str | None = None,
) -> str:
    """Build entity expansion CTE using Oracle 26ai SQL/PGQ GRAPH_TABLE over mentions edges."""
    # As the relational CTEs: a cap of 0 (or less) keeps no entity-linked units.
    safe_limit = int(per_entity_limit)
    projection = active_pgq_projection()
    mu_idx = _mu_index_only_view(mu_table, "$2", window)
    return f"""
            entity_units_raw AS (
                SELECT DISTINCT g.entity_id, g.unit_id
                FROM GRAPH_TABLE (
                    {graph_name}
                    MATCH (src IS memory_unit) -[m1 IS mentions]-> (e IS entity)
                          <-[m2 IS mentions]- (dst IS memory_unit)
                    WHERE src.id = ANY($1::uuid[])
                      AND dst.id != ALL($1::uuid[])
                    COLUMNS (
                        e.id AS entity_id,
                        dst.id AS unit_id
                    )
                ) g
                JOIN {mu_idx} mu_idx ON mu_idx.id = g.unit_id
            ),
            entity_units_ranked AS (
                SELECT entity_id,
                       unit_id,
                       ROW_NUMBER() OVER (
                           PARTITION BY entity_id
                           ORDER BY unit_id DESC
                       ) AS rn
                FROM entity_units_raw
            ),
            entity_scores AS (
                SELECT eur.unit_id, COUNT(DISTINCT eur.entity_id) AS score
                FROM entity_units_ranked eur
                WHERE eur.rn <= {safe_limit}
                GROUP BY eur.unit_id
            ),
            entity_top AS (
                SELECT es.unit_id, es.score
                FROM entity_scores es
                ORDER BY es.score DESC
                FETCH FIRST $3 ROWS ONLY
            ),
            {build_pgq_expanded_cte(PgqExpandedCteSpec("entity_expanded", "entity_top", "et", "unit_id", mu_table, "$2", "entity", projection, bank_id_bind=bank_id_bind))}"""


def _pgq_semantic_scores_cte(
    graph_name: str,
    mu_table: str,
    fact_type_sql: str,
    window: UpdatedWindow,
) -> str:
    """``sem_scores``: best semantic-link weight per non-seed neighbour, both link directions.

    One directed GRAPH_TABLE per direction, like the relational CTE's two arms, so each
    seeks its own ``memory_links`` index (from_unit_id / to_unit_id, link_type, weight).
    An undirected ``-[l]-`` match returns the same rows, but in a statement that also holds
    the SQL/PGQ entity arm the optimizer OR-expands it and full-scans ``memory_links`` for
    the incoming side: ~8.5x the logical reads of the relational CTE on a 36k-link bank.
    """
    arms = []
    for pattern in (
        "(src IS memory_unit) -[l IS memory_link]-> (dst IS memory_unit)",
        "(dst IS memory_unit) -[l IS memory_link]-> (src IS memory_unit)",
    ):
        arms.append(f"""
                    SELECT id, weight
                    FROM GRAPH_TABLE (
                        {graph_name}
                        MATCH {pattern}
                        WHERE src.id = ANY($1::uuid[])
                          AND l.link_type = 'semantic'
                          AND dst.id != ALL($1::uuid[])
                        COLUMNS (
                            dst.id AS id,
                            l.weight AS weight
                        )
                    )""")
    union = "\n                    UNION ALL".join(arms)
    mu_idx = _mu_index_only_view(mu_table, fact_type_sql, window)
    return f"""sem_scores AS (
                SELECT sem_raw.id, MAX(sem_raw.weight) AS score
                FROM ({union}
                ) sem_raw
                JOIN {mu_idx} mu_idx ON mu_idx.id = sem_raw.id
                GROUP BY sem_raw.id
            )"""


def build_pgq_semantic_causal_cte(
    graph_name: str,
    mu_table: str,
    window: UpdatedWindow,
    *,
    max_causal_hops: int = 2,
    observation: bool = False,
    bank_id_bind: str | None = None,
) -> str:
    """Build semantic and multi-hop causal CTEs using Oracle 26ai SQL/PGQ GRAPH_TABLE."""
    projection = active_pgq_projection()
    fact_type_sql, budget_bind = ("'observation'", "$2") if observation else ("$2", "$3")
    mu_idx = _mu_index_only_view(mu_table, fact_type_sql, window)
    causal_two_hop = ""
    if max_causal_hops >= 2:
        causal_two_hop = f"""
                    UNION ALL
                    SELECT id, weight
                    FROM GRAPH_TABLE (
                        {graph_name}
                        MATCH (src IS memory_unit) -[l1 IS memory_link]-> (mid IS memory_unit)
                              -[l2 IS memory_link]-> (dst IS memory_unit)
                        WHERE src.id = ANY($1::uuid[])
                          AND l1.link_type IN ('causes', 'caused_by', 'enables', 'prevents')
                          AND l2.link_type IN ('causes', 'caused_by', 'enables', 'prevents')
                          AND dst.id != ALL($1::uuid[])
                        COLUMNS (
                            dst.id AS id,
                            (l1.weight * l2.weight * 0.7) AS weight
                        )
                    )"""

    return f"""
            {_pgq_semantic_scores_cte(graph_name, mu_table, fact_type_sql, window)},
            sem_top AS (
                SELECT ss.id, ss.score
                FROM sem_scores ss
                ORDER BY ss.score DESC
                FETCH FIRST {budget_bind} ROWS ONLY
            ),
            {build_pgq_expanded_cte(PgqExpandedCteSpec("semantic_expanded", "sem_top", "st", "id", mu_table, fact_type_sql, "semantic", projection, bank_id_bind=bank_id_bind))},
            causal_scores AS (
                SELECT causal_raw.id, MAX(causal_raw.weight) AS score
                FROM (
                    SELECT id, weight
                    FROM GRAPH_TABLE (
                        {graph_name}
                        MATCH (src IS memory_unit) -[l1 IS memory_link]-> (dst IS memory_unit)
                        WHERE src.id = ANY($1::uuid[])
                          AND l1.link_type IN ('causes', 'caused_by', 'enables', 'prevents')
                          AND dst.id != ALL($1::uuid[])
                        COLUMNS (
                            dst.id AS id,
                            l1.weight AS weight
                        )
                    ){causal_two_hop}
                ) causal_raw
                JOIN {mu_idx} mu_idx ON mu_idx.id = causal_raw.id
                GROUP BY causal_raw.id
            ),
            causal_top AS (
                SELECT cs.id, cs.score
                FROM causal_scores cs
                ORDER BY cs.score DESC
                FETCH FIRST {budget_bind} ROWS ONLY
            ),
            {build_pgq_expanded_cte(PgqExpandedCteSpec("causal_expanded", "causal_top", "ct", "id", mu_table, fact_type_sql, "causal", projection, bank_id_bind=bank_id_bind))}"""


@dataclass(frozen=True, slots=True)
class _ObsExpansionSpec:
    graph_name: str
    mu_table: str
    os_table: str
    ue_table: str
    safe_limit: int
    window: UpdatedWindow
    max_causal_hops: int
    bank_id_bind: str | None = None


def _build_observation_expansion_sql(spec: _ObsExpansionSpec) -> str:
    """Build the SQL/PGQ query string for observation entity, semantic, and causal expansion."""
    projection = active_pgq_projection()
    mu_idx = _mu_index_only_view(spec.mu_table, "'observation'", spec.window)
    return f"""
            WITH seed_sources AS (
                SELECT DISTINCT source_id
                FROM GRAPH_TABLE (
                    {spec.graph_name}
                    MATCH (obs IS memory_unit) -[d IS derived_from]-> (src IS memory_unit)
                    WHERE obs.id = ANY($1::uuid[])
                    COLUMNS (
                        src.id AS source_id
                    )
                )
            ),
            source_entities AS (
                SELECT DISTINCT entity_id
                FROM GRAPH_TABLE (
                    {spec.graph_name}
                    MATCH (obs IS memory_unit) -[d IS derived_from]-> (src IS memory_unit)
                          -[m1 IS mentions]-> (e IS entity)
                    WHERE obs.id = ANY($1::uuid[])
                    COLUMNS (
                        e.id AS entity_id
                    )
                )
            ),
            entity_units_ranked AS (
                SELECT ue.unit_id,
                       ROW_NUMBER() OVER (
                           PARTITION BY ue.entity_id
                           ORDER BY ue.unit_id DESC
                       ) AS rn
                FROM source_entities se
                JOIN {spec.ue_table} ue ON ue.entity_id = se.entity_id
            ),
            connected_sources AS (
                SELECT DISTINCT eur.unit_id AS source_id
                FROM entity_units_ranked eur
                WHERE eur.rn <= {spec.safe_limit}
                  AND NOT EXISTS (
                      SELECT 1 FROM seed_sources ss WHERE ss.source_id = eur.unit_id
                  )
            ),
            obs_scores AS (
                SELECT os.observation_id, COUNT(DISTINCT cs.source_id) AS score
                FROM connected_sources cs
                JOIN {spec.os_table} os ON os.source_id = cs.source_id
                WHERE os.observation_id != ALL($1::uuid[])
                GROUP BY os.observation_id
            ),
            obs_top AS (
                SELECT s.observation_id, s.score
                FROM obs_scores s
                JOIN {mu_idx} mu_idx ON mu_idx.id = s.observation_id
                ORDER BY s.score DESC
                FETCH FIRST $2 ROWS ONLY
            ),
            {build_pgq_expanded_cte(PgqExpandedCteSpec("observation_entity_expanded", "obs_top", "ot", "observation_id", spec.mu_table, "'observation'", "entity", projection, bank_id_bind=spec.bank_id_bind))},
            {build_pgq_semantic_causal_cte(spec.graph_name, spec.mu_table, spec.window, max_causal_hops=spec.max_causal_hops, observation=True, bank_id_bind=spec.bank_id_bind)}
            SELECT * FROM observation_entity_expanded
            UNION ALL
            SELECT * FROM semantic_expanded
            UNION ALL
            SELECT * FROM causal_expanded
            """


async def expand_observations_pgq(
    conn: Any,
    graph_name: str,
    mu_table: str,
    seed_ids: list,
    budget: int,
    per_entity_limit: int,
    window: UpdatedWindow,
    *,
    max_causal_hops: int = 2,
    os_table: str = "observation_sources",
    ue_table: str = "unit_entities",
    timeout: float | None = None,
    bank_id: str | None = None,
) -> LinkExpansionRows:
    """Expand observation memories via Oracle 26ai SQL/PGQ (derived_from, mentions, memory_link).

    The entity arm uses PGQ to resolve seed sources and their entities, then expands
    ``unit_entities`` directly via ``idx_ue_entity_unit`` rather than matching a second
    ``(tgt IS memory_unit)`` vertex in ``GRAPH_TABLE`` (which probed ``PK_MEMORY_UNITS``
    once per entity posting only to read ``tgt.id``). Top-K selection filters candidates
    through ``IDX_MU_ID_FT_UPD`` (index-only, 0 table reads) before full ``memory_units``
    CLOB hydration so only ``<= budget`` rows touch table blocks.
    """
    if not seed_ids or budget <= 0:
        return LinkExpansionRows(entity=[], semantic=[], causal=[])
    projection = active_pgq_projection()
    extra_params: list[Any] = []
    bank_id_bind: str | None = None
    if bank_id is not None and not projection.is_id_only:
        bank_id_bind = f"${3 + len(window.params)}"
        extra_params.append(OracleLiteralStr(bank_id))
    sql = _build_observation_expansion_sql(
        _ObsExpansionSpec(
            graph_name=graph_name,
            mu_table=mu_table,
            os_table=os_table,
            ue_table=ue_table,
            safe_limit=int(per_entity_limit),
            window=window,
            max_causal_hops=max_causal_hops,
            bank_id_bind=bank_id_bind,
        )
    )
    fetch_kwargs: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
    all_rows = await conn.fetch(sql, seed_ids, budget, *window.params, *extra_params, **fetch_kwargs)
    return LinkExpansionRows(
        entity=[r for r in all_rows if r["source"] == "entity"],
        semantic=[r for r in all_rows if r["source"] == "semantic"],
        causal=[r for r in all_rows if r["source"] == "causal"],
    )


@dataclass(frozen=True, slots=True)
class _NeighborhoodSqlSpec:
    mu_table: str
    graph_name: str
    hops: int
    has_temporal: bool
    temporal_where: str
    limit_param: str


def _build_entity_neighborhood_sql(spec: _NeighborhoodSqlSpec) -> str:
    """Build the explicit 0/1/2-hop SQL/PGQ entity neighborhood query string."""
    extra_select = ", occurred_start, occurred_end, mentioned_at" if spec.has_temporal else ""
    extra_cols = (
        ", u.occurred_start AS occurred_start, u.occurred_end AS occurred_end, u.mentioned_at AS mentioned_at"
        if spec.has_temporal
        else ""
    )
    extra_agg = (
        ", MAX(occurred_start) AS occurred_start, MAX(occurred_end) AS occurred_end, MAX(mentioned_at) AS mentioned_at"
        if spec.has_temporal
        else ""
    )
    hop_defs = [
        (0, "MATCH (e1 IS entity) <-[m IS mentions]- (u IS memory_unit)", "e1", ""),
        (
            1,
            "MATCH (e1 IS entity) -[co1 IS cooccurs_with]- (e2 IS entity) <-[m IS mentions]- (u IS memory_unit)",
            "e2",
            " AND e2.id != e1.id",
        ),
        (
            2,
            "MATCH (e1 IS entity) -[co1 IS cooccurs_with]- (e_mid IS entity) -[co2 IS cooccurs_with]- (e2 IS entity) <-[m IS mentions]- (u IS memory_unit)",
            "e2",
            " AND e_mid.id != e1.id AND e2.id != e1.id AND e2.id != e_mid.id",
        ),
    ]
    hop_arms = "\n                        UNION ALL\n".join(
        f"""SELECT unit_id, neighbor_entity_id, neighbor_entity_name, event_date{extra_select}, {dist} AS hop_distance
            FROM GRAPH_TABLE ({spec.graph_name} {match}
                WHERE e1.id = ANY($1::uuid[]){extra_pred} AND u.bank_id = $2
                COLUMNS (u.id AS unit_id, {alias}.id AS neighbor_entity_id, {alias}.canonical_name AS neighbor_entity_name, u.event_date AS event_date{extra_cols}))"""
        for dist, match, alias, extra_pred in hop_defs[: spec.hops + 1]
    )
    return f"""
                SELECT /*+ LEADING(n) USE_NL(mu) */ {memory_unit_columns("mu", indent=23)},
                       n.neighbor_entity_id, n.neighbor_entity_name, n.hop_distance
                FROM (
                    SELECT g.unit_id, g.neighbor_entity_id, g.neighbor_entity_name, g.hop_distance
                    FROM (
                        SELECT unit_id, neighbor_entity_id,
                               MAX(neighbor_entity_name) AS neighbor_entity_name,
                               MIN(hop_distance) AS hop_distance, MAX(event_date) AS event_date{extra_agg}
                        FROM ({hop_arms})
                        GROUP BY unit_id, neighbor_entity_id
                    ) g
                    {spec.temporal_where}
                    ORDER BY g.hop_distance ASC, g.event_date DESC
                    LIMIT {spec.limit_param}
                ) n
                JOIN {spec.mu_table} mu ON mu.id = n.unit_id
                WHERE mu.bank_id = $2
                ORDER BY n.hop_distance ASC, mu.event_date DESC
                """


async def query_entity_neighborhood_pgq(
    conn: Any,
    *,
    mu_table: str,
    graph_name: str,
    bank_id: str,
    entity_ids: list,
    max_hops: int = 2,
    occurred_after: datetime | None = None,
    occurred_before: datetime | None = None,
    limit: int = 50,
) -> list[Any]:
    """Traverse entity co-occurrences and linked bi-temporal facts with explicit 0/1/2 hop distances.

    ``max_hops`` is clamped to [0, 2]: 0 returns only the units mentioning ``entity_ids``,
    1 adds their co-occurring entities' units, 2 the entities one co-occurrence further.
    """
    if not entity_ids or limit <= 0:
        return []
    hops = max(0, min(int(max_hops), 2))
    params: list[object] = [entity_ids, OracleLiteralStr(bank_id)]
    has_temporal = occurred_after is not None or occurred_before is not None
    temporal_clauses: list[str] = []
    if occurred_after is not None:
        params.append(occurred_after)
        temporal_clauses.append(
            f"AND COALESCE(g.occurred_end, g.occurred_start, g.mentioned_at, g.event_date) >= ${len(params)}"
        )
    if occurred_before is not None:
        params.append(occurred_before)
        temporal_clauses.append(f"AND COALESCE(g.occurred_start, g.mentioned_at, g.event_date) <= ${len(params)}")
    params.append(limit)
    temporal_where = f"WHERE 1 = 1 {' '.join(temporal_clauses)}" if temporal_clauses else ""
    sql = _build_entity_neighborhood_sql(
        _NeighborhoodSqlSpec(
            mu_table=mu_table,
            graph_name=graph_name,
            hops=hops,
            has_temporal=has_temporal,
            temporal_where=temporal_where,
            limit_param=f"${len(params)}",
        )
    )
    return cast("list[Any]", await conn.fetch(sql, *params))
