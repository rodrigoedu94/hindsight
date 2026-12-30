"""Check that a disposable Autonomous container runs the SQL and the schema Hindsight needs."""

import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import quote, urlencode

import oracledb

STATE = Path(os.environ["STATE"])
WALLET = STATE / "tls_wallet"
ALIAS = "myatp_tp"
READY_SECONDS = 900
OWNER = "HS_CI"
GRANTS = (
    "CREATE SESSION, CREATE TABLE, CREATE SEQUENCE, CREATE VIEW, CREATE PROCEDURE, "
    "CREATE TRIGGER, CREATE TYPE, CREATE PROPERTY GRAPH, CTXAPP"
)
NEAREST = (
    "SELECT id FROM probe ORDER BY VECTOR_DISTANCE(v, TO_VECTOR('[1,2,3]'), COSINE) FETCH APPROX FIRST 1 ROWS ONLY"
)
FEATURES = {
    "ivf": (
        "CREATE VECTOR INDEX probe_v ON probe(v) ORGANIZATION NEIGHBOR PARTITIONS DISTANCE COSINE",
        NEAREST,
        "DROP INDEX probe_v",
    ),
    "hnsw": (
        "CREATE VECTOR INDEX probe_v ON probe(v) ORGANIZATION INMEMORY NEIGHBOR GRAPH DISTANCE COSINE",
        NEAREST,
        "DROP INDEX probe_v",
    ),
    "text": (
        "CREATE INDEX probe_t ON probe(body) INDEXTYPE IS CTXSYS.CONTEXT PARAMETERS ('SYNC (ON COMMIT)')",
        "SELECT id FROM probe WHERE CONTAINS(body, 'synthetic') > 0",
    ),
    "graph": (
        "CREATE PROPERTY GRAPH probe_g VERTEX TABLES (probe KEY (id) PROPERTIES (id)) "
        "EDGE TABLES (probe_l KEY (src, dst) SOURCE KEY (src) REFERENCES probe (id) "
        "DESTINATION KEY (dst) REFERENCES probe (id) NO PROPERTIES)",
        "SELECT id FROM GRAPH_TABLE (probe_g MATCH (a) -[e]-> (b) COLUMNS (b.id AS id))",
    ),
}


def secret(name):
    return (STATE / name).read_text().strip()


def connect(user, password):
    return oracledb.connect(
        user=user,
        password=password,
        dsn=ALIAS,
        config_dir=str(WALLET),
        wallet_location=str(WALLET),
        wallet_password=secret("WALLET"),
    )


def wait_ready():
    start = time.monotonic()
    while True:
        try:
            shutil.rmtree(WALLET, ignore_errors=True)
            subprocess.run(
                ["docker", "cp", "adb-free:/u01/app/oracle/wallets/tls_wallet", str(WALLET)],
                check=True,
                capture_output=True,
            )
            connect("ADMIN", secret("ADMIN")).close()
            print(f"ready after {time.monotonic() - start:.0f}s", flush=True)
            return
        except (subprocess.CalledProcessError, oracledb.Error, OSError):
            if time.monotonic() - start > READY_SECONDS:
                raise
            time.sleep(5)


def report_capacity() -> None:
    wait_ready()
    with connect("ADMIN", secret("ADMIN")) as conn:
        print("version:", conn.version)
        rows = conn.cursor().execute(
            "SELECT name, value FROM v$parameter WHERE name IN ('sessions', 'cpu_count', 'vector_memory_size')"
        )
        for name, value in rows:
            print(name, int(value))


def check_features(cur):
    # The database's own background tasks can hold a table for a moment (ORA-00054).
    cur.execute("ALTER SESSION SET DDL_LOCK_TIMEOUT = 30")
    cur.execute("CREATE TABLE probe (id NUMBER PRIMARY KEY, body CLOB, v VECTOR(3, FLOAT32))")
    cur.execute(
        "CREATE TABLE probe_l (src NUMBER REFERENCES probe(id), dst NUMBER REFERENCES probe(id), PRIMARY KEY (src, dst))"
    )
    cur.execute("INSERT INTO probe VALUES (1, 'synthetic probe', TO_VECTOR('[1,2,3]'))")
    cur.execute("INSERT INTO probe_l VALUES (1, 1)")
    cur.connection.commit()
    for name, statements in FEATURES.items():
        for sql in statements:
            cur.execute(sql)
            if sql.startswith("SELECT") and cur.fetchone() is None:
                raise SystemExit(f"{name}: no rows")
        print(f"{name}: ok", flush=True)
    cur.execute("DROP PROPERTY GRAPH probe_g")
    cur.execute("DROP TABLE probe_l PURGE")
    cur.execute("DROP TABLE probe PURGE")


def migrate():
    from hindsight_api.migrations import run_migrations

    query = urlencode(
        {
            "dsn": ALIAS,
            "config_dir": WALLET,
            "wallet_location": WALLET,
            "wallet_password": secret("WALLET"),
        }
    )
    url = f"oracle+oracledb://{OWNER}:{quote(secret('OWNER'))}@/?{query}"
    os.environ["HINDSIGHT_API_DATABASE_BACKEND"] = "oracle"
    os.environ["HINDSIGHT_API_DATABASE_URL"] = url
    start = time.monotonic()
    run_migrations(url)
    print(f"migrations: ok in {time.monotonic() - start:.0f}s", flush=True)


def main():
    wait_ready()
    with connect("ADMIN", secret("ADMIN")) as admin:
        cur = admin.cursor()
        cur.execute(f'CREATE USER {OWNER} IDENTIFIED BY "{secret("OWNER")}" DEFAULT TABLESPACE DATA QUOTA 2G ON DATA')
        cur.execute(f"GRANT {GRANTS} TO {OWNER}")
    with connect(OWNER, secret("OWNER")) as conn:
        cur = conn.cursor()
        print("version:", conn.version, flush=True)
        check_features(cur)
        migrate()
        cur.execute("SELECT version_num FROM alembic_version")
        print("revision:", cur.fetchall())
        cur.execute("SELECT object_type, status, COUNT(*) FROM user_objects GROUP BY object_type, status ORDER BY 1, 2")
        rows = cur.fetchall()
        for row in rows:
            print(*row)
        # Oracle revalidates a property graph on first use, after its tables were altered.
        if any(status != "VALID" for kind, status, _ in rows if kind != "PROPERTY GRAPH"):
            raise SystemExit("invalid objects after migration")


if __name__ == "__main__":
    main()
