WITH unit_index AS (
    SELECT /*+ NO_PARALLEL */ id, bank_id,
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
    SELECT CASE WHEN side.n_out = 1 THEN e.src ELSE e.dst END AS endpoint_id,
           side.n_out, 1 - side.n_out AS n_in, e.tagged
    FROM valid_edges e
    CROSS JOIN (SELECT 1 AS n_out FROM dual UNION ALL SELECT 0 FROM dual) side
), degree_counts AS (
    SELECT endpoint_id, SUM(n_out) AS outgoing, SUM(n_in) AS incoming, MAX(tagged) AS has_tagged
    FROM endpoints GROUP BY endpoint_id
)
SELECT /*+ NO_PARALLEL */ u.unit_type, u.has_vector, COUNT(*) AS total_units,
       SUM(CASE WHEN d.endpoint_id IS NULL THEN 1 ELSE 0 END) AS isolated_units,
       SUM(CASE WHEN d.incoming > 0 AND d.outgoing = 0 THEN 1 ELSE 0 END) AS only_in,
       SUM(CASE WHEN d.incoming = 0 AND d.outgoing > 0 THEN 1 ELSE 0 END) AS only_out,
       SUM(CASE WHEN d.incoming > 0 AND d.outgoing > 0 THEN 1 ELSE 0 END) AS both_ways,
       SUM(CASE WHEN d.has_tagged = 0 THEN 1 ELSE 0 END) AS legacy_only,
       COALESCE(SUM(d.incoming), 0) AS all_in, COALESCE(SUM(d.outgoing), 0) AS all_out
FROM unit_index u LEFT JOIN degree_counts d ON d.endpoint_id = u.id
GROUP BY u.unit_type, u.has_vector ORDER BY u.unit_type, u.has_vector
