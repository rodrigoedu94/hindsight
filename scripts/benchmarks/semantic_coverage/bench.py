"""Synthetic Oracle Free benchmark. Only the disposable Actions service on loopback."""

import os
import statistics
from pathlib import Path
from time import perf_counter

import oracledb
from semantic_count import SQL, measure

REFERENCE = Path(__file__).with_name("reference.sql").read_text()
DDL = (
    """CREATE TABLE memory_units (
        id RAW(16) PRIMARY KEY, bank_id VARCHAR2(256) NOT NULL,
        fact_type VARCHAR2(64) NOT NULL, embedding VECTOR(384, FLOAT32)) TABLESPACE users""",
    """CREATE TABLE memory_links (
        from_unit_id RAW(16) NOT NULL, to_unit_id RAW(16) NOT NULL,
        link_type VARCHAR2(64) NOT NULL, bank_id VARCHAR2(256), weight BINARY_DOUBLE DEFAULT 1) TABLESPACE users""",
    "CREATE INDEX idx_ml_link_type ON memory_links(link_type)",
    "CREATE INDEX idx_ml_bank_id ON memory_links(bank_id)",
    "CREATE INDEX idx_ml_from_type_weight ON memory_links(from_unit_id, link_type, weight DESC, to_unit_id)",
    "CREATE INDEX idx_ml_to_type_weight ON memory_links(to_unit_id, link_type, weight DESC, from_unit_id)",
)


def populate(cur):
    cur.execute("SELECT banner FROM v$version WHERE banner LIKE '%Free%'")
    if not cur.fetchone():
        raise RuntimeError("Oracle Free required")
    for statement in DDL:
        cur.execute(statement)
    cur.execute(
        """INSERT INTO memory_units
           SELECT HEXTORAW(LPAD(TO_CHAR(LEVEL),32,'0')),
                  CASE WHEN LEVEL <= 80000 THEN 'a' ELSE 'b' END,
                  CASE MOD(LEVEL,4) WHEN 0 THEN 'experience' WHEN 1 THEN 'observation' ELSE 'world' END,
                  CASE WHEN MOD(LEVEL,17) <> 0 THEN TO_VECTOR(:v,384,FLOAT32) END
           FROM dual CONNECT BY LEVEL <= 90000""",
        v=str([1] * 384),
    )
    cur.execute(
        """INSERT INTO memory_links(from_unit_id,to_unit_id,link_type,bank_id)
           SELECT HEXTORAW(LPAD(TO_CHAR(src),32,'0')),
                  HEXTORAW(LPAD(TO_CHAR(MOD(src - 1 + 4 * hop,60000) + 1),32,'0')),
                  CASE WHEN hop = 5 THEN 'temporal' ELSE 'semantic' END,
                  CASE WHEN MOD(src,11) <> 0 THEN 'a' END
           FROM (SELECT MOD(LEVEL-1,60000)+1 src, CEIL(LEVEL/60000) hop
                 FROM dual CONNECT BY LEVEL <= 300000)"""
    )
    for table in ("MEMORY_UNITS", "MEMORY_LINKS"):
        cur.callproc("dbms_stats.gather_table_stats", ["SYSTEM", table])


def reference(conn):
    with conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute(REFERENCE)
        return cur.fetchall()


def show_plan(conn, sql):
    with conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute(sql.replace("/*+ NO_PARALLEL */", "/*+ GATHER_PLAN_STATISTICS NO_PARALLEL */"))
        verify_fixture(cur.fetchall())
        cur.execute("""SELECT plan_table_output FROM TABLE(
            dbms_xplan.display_cursor(NULL,NULL,'ALLSTATS LAST -PREDICATE -PROJECTION'))""")
        plan = "\n".join(line or "" for (line,) in cur)
        print(plan)
        if "A-Rows" not in plan or "MEMORY_LINKS" not in plan:
            raise RuntimeError("Missing executed plan")
    conn.rollback()


def timed(conn, query, samples):
    start = perf_counter()
    rows = query(conn)
    samples.append(round((perf_counter() - start) * 1000, 2))
    conn.rollback()
    conn.call_timeout = 0
    return rows


def verify_fixture(rows):
    totals = [sum(row[i] for row in rows) for i in (2, 3, 8, 9)]
    if totals != [90000, 30000, 240000, 240000]:
        raise ValueError(totals)


def compare(conn):
    times = {reference: [], measure: []}
    for _ in range(5):
        expected = timed(conn, reference, times[reference])
        rows = timed(conn, measure, times[measure])
        if rows != expected:
            raise ValueError("Aggregate mismatch")
        verify_fixture(rows)
    print("totals", rows)
    for query, values in times.items():
        print(query.__name__, "ms", values, "median", statistics.median(values))
    show_plan(conn, SQL)
    show_plan(conn, REFERENCE)


if __name__ == "__main__":
    with oracledb.connect(user="system", password=os.environ["ORACLE_PASSWORD"], dsn="127.0.0.1:1521/FREEPDB1") as db:
        print("Oracle Free", db.version)
        with db.cursor() as cursor:
            populate(cursor)
        db.commit()
        compare(db)
