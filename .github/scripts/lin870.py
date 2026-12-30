"""LIN-870. Disposable ADB Free only. Codex, 2026-12-30 05:43 UTC."""

import asyncio
import os
import subprocess
import sys
from array import array
from urllib.parse import urlsplit
from uuid import UUID

import oracledb
from adb_suite import _disposable_name, _prepare_owner, _verify_removed

BANK = "synthetic870"
KEYS = [UUID(int=i + 1) for i in range(36)]
EXPECTED = {(i, i ^ 1, "semantic", 1.0, BANK) for i in range(32)}
BASE = {(32, 33, "semantic", 0.5, BANK), (0, 1, "temporal", 0.5, BANK)}
INSERT = """INSERT INTO memory_links(from_unit_id,to_unit_id,link_type,weight,bank_id)
            VALUES (:1,:2,:3,:4,:5)"""


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def seed(cur):
    cur.execute("INSERT INTO banks(bank_id) VALUES (:1)", [BANK])
    cur.execute("INSERT INTO banks(bank_id) VALUES ('other870')")
    for i, key in enumerate(KEYS):
        vector = array("f", [0] * 384)
        vector[i // 2 if i < 34 else 0] = 1
        bank = "other870" if i == 34 else BANK
        kind = "world" if i < 16 or 32 <= i <= 34 else "experience"
        cur.execute(
            """INSERT INTO memory_units(id,bank_id,text,event_date,embedding,fact_type)
               VALUES (:1,:2,'synthetic',SYSTIMESTAMP,:3,:4)""",
            [key.bytes, bank, vector, kind],
        )
    for a, b, kind, weight, bank in BASE:
        cur.execute(INSERT, [KEYS[a].bytes, KEYS[b].bytes, kind, weight, bank])
    cur.execute("""CREATE TABLE pilot870 (
        pos NUMBER PRIMARY KEY, src RAW(16) UNIQUE NOT NULL, dst RAW(16) NOT NULL,
        score BINARY_DOUBLE NOT NULL, phase VARCHAR2(12) DEFAULT 'ready' NOT NULL)""")
    cur.execute("""CREATE TRIGGER guard870 BEFORE DELETE OR UPDATE ON memory_links
        FOR EACH ROW
        BEGIN
            IF :old.link_type='semantic' AND :old.entity_id IS NULL THEN
                UPDATE pilot870 SET phase='changed'
                WHERE src=:old.from_unit_id AND dst=:old.to_unit_id AND phase='ours';
            END IF;
        END;""")
    cur.execute("SELECT status FROM user_objects WHERE object_name='GUARD870'")
    check(cur.fetchone() == ("VALID",), "Invalid change guard")


def graph(cur):
    cur.execute("SELECT from_unit_id,to_unit_id,link_type,weight,bank_id FROM memory_links")
    rows = [(UUID(bytes=a).int - 1, UUID(bytes=b).int - 1, t, w, bank) for a, b, t, w, bank in cur]
    check(len(rows) == len(set(rows)), "Duplicate edges")
    return set(rows)


async def dry_run(url):
    from hindsight_api.engine.db.oracle import OracleBackend
    from hindsight_api.engine.memories import get_memories
    from hindsight_api.engine.retain.orchestrator import _final_semantic_neighbors

    backend = OracleBackend()
    await backend.initialize(url, min_size=1, max_size=2)
    try:
        ids = list(map(str, KEYS[:32]))
        store = get_memories()
        async with backend.acquire() as conn:
            units = await store.unit_embeddings(conn=conn, fq_table=str, bank_id=BANK, unit_ids=ids)
            check([u.unit_id for u in units] == ids, "Unexpected seed set")
            candidates = await store.compute_semantic_links_ann(
                conn=conn,
                bank_id=BANK,
                unit_ids=ids,
                embeddings=[u.embedding for u in units],
                fact_types=[u.fact_type for u in units],
                top_k=21,
                threshold=0.9,
                log_buffer=[],
            )
        pairs = _final_semantic_neighbors(candidates)
        rows = sorted((UUID(a).int - 1, UUID(b).int - 1, t, w, BANK) for a, b, t, w, _ in pairs)
        check(rows == sorted(EXPECTED), "Missing or unexpected ANN neighbors")
        return rows
    finally:
        await backend.shutdown()


def phases(cur):
    return dict(cur.execute("SELECT phase, COUNT(*) FROM pilot870 GROUP BY phase"))


def batch(cur, start, crash):
    cur.execute(
        """SELECT pos,src,dst,score FROM pilot870 WHERE phase='ready'
                   AND pos BETWEEN :1 AND :2 ORDER BY pos FOR UPDATE NOWAIT""",
        [start, start + 7],
    )
    rows = cur.fetchall()
    check(len(rows) in (0, 8), "Partial checkpoint")
    for pos, src, dst, score in rows:
        cur.execute(INSERT, [src, dst, "semantic", score, BANK])
        cur.execute("UPDATE pilot870 SET phase='ours' WHERE pos=:1", [pos])
        if crash and pos == 20:
            os._exit(75)
    cur.connection.commit()
    return len(rows)


def undo(cur):
    cur.execute("LOCK TABLE memory_links IN EXCLUSIVE MODE NOWAIT")
    cur.execute("SELECT pos,src,dst FROM pilot870 WHERE phase='ours' ORDER BY pos DESC FOR UPDATE NOWAIT")
    rows = cur.fetchall()
    for pos, src, dst in rows:
        cur.execute("UPDATE pilot870 SET phase='undone' WHERE pos=:1", [pos])
        cur.execute(
            """DELETE FROM memory_links WHERE from_unit_id=:1 AND to_unit_id=:2
                       AND link_type='semantic' AND entity_id IS NULL AND bank_id=:3
                       AND weight=1 AND source_memory_ids IS NULL""",
            [src, dst, BANK],
        )
        check(cur.rowcount == 1, "Rollback ownership mismatch")
    cur.connection.commit()
    return len(rows)


def command(cur, mode):
    cur.execute("SELECT COUNT(*) FROM pilot870")
    check(cur.fetchone() == (32,), "Not a 32-seed pilot")
    cur.execute("SELECT status FROM user_triggers WHERE trigger_name='GUARD870'")
    check(cur.fetchone() == ("ENABLED",), "Missing change guard")
    if mode == "undo":
        return undo(cur)
    check(mode in ("apply", "interrupt"), "Unknown mode")
    check(set(phases(cur)) <= {"ready", "ours"}, "Plan no longer active")
    return sum(batch(cur, start, mode == "interrupt") for start in range(1, 33, 8))


def run_command(url, mode, count=None):
    env = os.environ.copy()
    del env["HINDSIGHT_API_DATABASE_BACKEND"], env["HINDSIGHT_API_DATABASE_URL"]
    child = subprocess.run(
        [sys.executable, __file__, mode],
        stdout=subprocess.PIPE,
        text=True,
        env={**env, "PILOT870_USER": urlsplit(url).username, "PILOT870_PASS": urlsplit(url).password},
    )
    check(child.returncode == (75 if mode == "interrupt" else 0), "Unexpected child status")
    if mode != "interrupt":
        check(child.stdout.strip().endswith(f"{mode} affected {count}"), "Unexpected change count")
        print(mode, "affected", count, flush=True)
    else:
        print("interrupt exit=75 after 20 writes", flush=True)


def change_controls(cur):
    cur.execute("UPDATE memory_links SET weight=0.25 WHERE from_unit_id=:1 AND link_type='semantic'", [KEYS[0].bytes])
    cur.execute("DELETE FROM memory_links WHERE from_unit_id=:1 AND link_type='semantic'", [KEYS[1].bytes])
    cur.execute(INSERT, [KEYS[1].bytes, KEYS[0].bytes, "semantic", 1, BANK])
    cur.execute(INSERT, [KEYS[33].bytes, KEYS[32].bytes, "semantic", 0.5, BANK])
    cur.connection.commit()
    return BASE | {(0, 1, "semantic", 0.25, BANK), (1, 0, "semantic", 1.0, BANK), (33, 32, "semantic", 0.5, BANK)}


def exercise(url, cur):
    seed(cur)
    plan = asyncio.run(dry_run(url))
    check(graph(cur) == BASE and not phases(cur), "Simulation wrote data")
    print("dry run: 32 seeds, 32 directed neighbors, 0 changes", flush=True)
    cur.executemany(
        "INSERT INTO pilot870(pos,src,dst,score) VALUES (:1,:2,:3,:4)",
        [(a + 1, KEYS[a].bytes, KEYS[b].bytes, w) for a, b, _, w, _ in plan],
    )
    cur.connection.commit()
    run_command(url, "interrupt")
    cur.execute("SELECT pos FROM pilot870 FOR UPDATE WAIT 15").fetchall()
    check(phases(cur) == {"ready": 16, "ours": 16}, "Checkpoint survived partially")
    check(graph(cur) == BASE | {e for e in EXPECTED if e[0] < 16}, "Partial writes")
    cur.connection.commit()
    print("confirmed 16 durable, 4 rolled back, 16 pending", flush=True)
    for count in (16, 0):
        run_command(url, "apply", count)
        check(graph(cur) == BASE | EXPECTED and phases(cur) == {"ours": 32}, "Pilot mismatch")
    print("confirmed 32/32, both fact types, replay identical", flush=True)
    keep = change_controls(cur)
    check(phases(cur) == {"ours": 30, "changed": 2}, "Change not recorded")
    for count in (30, 0):
        run_command(url, "undo", count)
        check(graph(cur) == keep and phases(cur) == {"undone": 30, "changed": 2}, "Unexpected deletion")
    print("confirmed 30 removed, 2 baseline + edited + replaced + later insert retained", flush=True)


def main():
    from tests.oracle_container import Container, disposable_owner

    container = Container.from_env()
    if len(sys.argv) > 1:
        user, password = os.environ["PILOT870_USER"], os.environ["PILOT870_PASS"]
        _disposable_name(container.url(user, password))
        with container.connect(user, password) as db:
            db.call_timeout = 20000
            print(sys.argv[1], "affected", command(db.cursor(), sys.argv[1]), flush=True)
        return
    from hindsight_api.config import clear_config_cache
    from hindsight_api.migrations import run_migrations

    with disposable_owner(container) as url:
        name = _disposable_name(url)
        uid = _prepare_owner(container, name, "backend")
        os.environ.update(HINDSIGHT_API_DATABASE_BACKEND="oracle", HINDSIGHT_API_DATABASE_URL=url)
        clear_config_cache()
        run_migrations(url)
        with container.connect(name, urlsplit(url).password) as db:
            exercise(url, db.cursor())
    _verify_removed(container, name, uid)
    print("PASS owner removed by name and ID", flush=True)


if __name__ == "__main__":
    main()
