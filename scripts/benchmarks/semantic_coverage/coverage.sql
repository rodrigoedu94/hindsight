WITH unit_index AS (
    SELECT /*+ NO_PARALLEL MATERIALIZE */ id, bank_id,
           CASE WHEN fact_type IN ('world','experience','observation') THEN fact_type ELSE 'other' END AS unit_type,
           CASE WHEN embedding IS NULL THEN 0 ELSE 1 END AS has_vector
    FROM memory_units
), valid_edges AS (
    SELECT /*+ NO_PARALLEL */ l.from_unit_id AS src, l.to_unit_id AS dst,
           CASE WHEN l.bank_id IS NULL THEN 0 ELSE 1 END AS tagged
    FROM memory_links l
    JOIN unit_index a ON a.id = l.from_unit_id
    JOIN unit_index b ON b.id = l.to_unit_id AND b.bank_id = a.bank_id
    WHERE l.link_type = 'semantic' AND l.from_unit_id <> l.to_unit_id
      AND (l.bank_id = a.bank_id OR l.bank_id IS NULL)
), endpoints AS (
    SELECT id AS endpoint_id, 0 AS n_out, 0 AS n_in, NULL AS tagged, unit_type, has_vector FROM unit_index
    UNION ALL
    SELECT src, 1, 0, tagged, NULL, NULL FROM valid_edges
    UNION ALL
    SELECT dst, 0, 1, tagged, NULL, NULL FROM valid_edges
), degree_counts AS (
    SELECT MAX(unit_type) AS unit_type, MAX(has_vector) AS has_vector,
           SUM(n_out) AS outgoing, SUM(n_in) AS incoming, MAX(tagged) AS has_tagged
    FROM endpoints GROUP BY endpoint_id
)
SELECT /*+ NO_PARALLEL */ d.unit_type, d.has_vector, COUNT(*) AS total_units,
       SUM(CASE WHEN d.has_tagged IS NULL THEN 1 ELSE 0 END) AS isolated_units,
       SUM(CASE WHEN d.incoming > 0 AND d.outgoing = 0 THEN 1 ELSE 0 END) AS only_in,
       SUM(CASE WHEN d.incoming = 0 AND d.outgoing > 0 THEN 1 ELSE 0 END) AS only_out,
       SUM(CASE WHEN d.incoming > 0 AND d.outgoing > 0 THEN 1 ELSE 0 END) AS both_ways,
       SUM(CASE WHEN d.has_tagged = 0 THEN 1 ELSE 0 END) AS legacy_only,
       COALESCE(SUM(d.incoming), 0) AS all_in, COALESCE(SUM(d.outgoing), 0) AS all_out
FROM degree_counts d
GROUP BY d.unit_type, d.has_vector ORDER BY d.unit_type, d.has_vector
