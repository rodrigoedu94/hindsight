"""Measurements behind the design of the #5412 fix. Prints facts, asserts nothing."""

import array
import asyncio
import importlib
import os
import random
import re
import statistics
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import test_oracle_vector_5412_repro as repro

from hindsight_api.engine.db.ops_oracle import OracleOps
from hindsight_api.engine.db.oracle import _rewrite_pg_to_oracle
from hindsight_api.engine.retain.types import embedding_to_pgvector, pack_embedding

BASELINE = "hindsight_api.alembic.versions.o1a2b3c4d5e6_oracle_baseline"


def attempt(label, action):
    try:
        print(f"PROBE {label}: ok {action() or ''}", flush=True)
        return True
    except Exception as exc:
        print(f"PROBE {label}: {type(exc).__name__} {str(exc).splitlines()[0][:220]}", flush=True)
        return False


def ddl():
    with repro._disposable_schema() as url, repro._connect(url) as db:
        cur = db.cursor()
        cur.execute("ALTER SESSION SET DDL_LOCK_TIMEOUT = 30")

        def indexes():
            cur.execute("SELECT index_name, status FROM user_indexes WHERE index_type = 'VECTOR'")
            return cur.fetchall()

        for dimension in (768, "*"):
            attempt(
                f"ddl modify to {dimension} with index",
                lambda: (
                    cur.execute(f"ALTER TABLE memory_units MODIFY (embedding VECTOR({dimension}, FLOAT32))") and None
                ),
            )
        attempt(
            "ddl modify mental_models (never indexed)",
            lambda: cur.execute("ALTER TABLE mental_models MODIFY (embedding VECTOR(768, FLOAT32))") and None,
        )
        attempt(
            "ddl check constraint on empty table",
            lambda: cur.execute("ALTER TABLE memory_units ADD CONSTRAINT mu_resize CHECK (embedding IS NULL)") and None,
        )
        insert = (
            "INSERT INTO memory_units (id, bank_id, text, embedding, event_date, fact_type) "
            "VALUES (SYS_GUID(), 'b', 't', :1, SYSTIMESTAMP, 'world')"
        )
        attempt("ddl insert while constrained", lambda: cur.execute(insert, [array.array("f", [0.1] * 384)]) and None)
        db.rollback()
        attempt(
            "ddl drop column with index and constraint",
            lambda: cur.execute("ALTER TABLE memory_units DROP COLUMN embedding") and None,
        )
        print("PROBE indexes left:", indexes())
        attempt(
            "ddl add column",
            lambda: cur.execute("ALTER TABLE memory_units ADD (embedding VECTOR(768, FLOAT32))") and None,
        )
        attempt("ddl index", lambda: cur.execute(importlib.import_module(BASELINE)._VECTOR_INDEX) and None)
        attempt("ddl insert after resize", lambda: cur.execute(insert, [array.array("f", [0.1] * 768)]) and None)
        db.commit()
        attempt(
            "ddl check constraint with a row",
            lambda: cur.execute("ALTER TABLE memory_units ADD CONSTRAINT mu_resize CHECK (embedding IS NULL)") and None,
        )


async def retain():
    """The literal retain really sends: embedding_to_pgvector of the packed vector, not str(list)."""
    for dimension in (1024, 1536, 2048, 2560, 3072):
        vector = pack_embedding(repro._vector(random.Random(5), dimension))
        for form, value in (("literal", embedding_to_pgvector(vector)), ("array", vector)):
            with repro._disposable_schema() as url:
                with repro._connect(url) as db:
                    cur = db.cursor()
                    cur.execute("DROP INDEX idx_mu_embedding_hnsw")
                    cur.execute("ALTER TABLE memory_units DROP COLUMN embedding")
                    cur.execute(f"ALTER TABLE memory_units ADD (embedding VECTOR({dimension}, FLOAT32))")
                now = datetime.now(timezone.utc)
                size = len(value) if form == "literal" else "-"
                try:
                    async with repro._backend(url) as backend, backend.acquire() as conn:
                        await OracleOps().insert_facts_batch(
                            conn,
                            bank_id="b",
                            fact_texts=["t"] * 2,
                            embeddings=[value] * 2,
                            event_dates=[now] * 2,
                            occurred_starts=[None] * 2,
                            occurred_ends=[None] * 2,
                            mentioned_ats=[now] * 2,
                            contexts=["c"] * 2,
                            fact_types=["world"] * 2,
                            metadata_jsons=["{}"] * 2,
                            chunk_ids=[None] * 2,
                            document_ids=[None] * 2,
                            tags_list=["[]"] * 2,
                            observation_scopes_list=[None] * 2,
                            text_signals_list=[None] * 2,
                            attachment_ids_list=[None] * 2,
                        )
                    same = all((v == np.array(vector)).all() for v in repro._stored(url, "memory_units").values())
                    print(f"PROBE retain dim={dimension} {form} bytes={size}: ok identical={same}", flush=True)
                except Exception as exc:
                    print(
                        f"PROBE retain dim={dimension} {form} bytes={size}: {str(exc).splitlines()[0][:120]}",
                        flush=True,
                    )


async def dedup():
    with repro._disposable_schema() as url:
        repro._seed(url)
        with repro._connect(url) as db:
            cur = db.cursor()
            cur.execute("SELECT RAWTOHEX(id) FROM memory_units")
            unit = str(uuid.UUID(cur.fetchone()[0]))
        engine = await repro._boot(url, 384, run_migrations=False)
        try:
            vectors = await engine._candidate_embeddings("bank-0", [unit])
            print("PROBE dedup embeddings:", None if vectors is None else {k: v.shape for k, v in vectors.items()})
            print("PROBE dedup finds the pair by its text id:", unit in (vectors or {}))
        finally:
            await engine.close()


async def links():
    """Retain's last step: two identical facts must end up linked."""
    from hindsight_api.engine.retain.orchestrator import _run_final_semantic_ann

    with repro._disposable_schema() as url:
        ids = [uuid.uuid4() for _ in range(2)]
        with repro._connect(url) as db:
            db.cursor().executemany(
                "INSERT INTO memory_units (id, bank_id, text, embedding, event_date, fact_type) "
                "VALUES (:1, 'b', 't', :2, SYSTIMESTAMP, 'world')",
                [(i.bytes, array.array("f", [0.5] * 384)) for i in ids],
            )
            db.commit()
            log = []
            async with repro._backend(url) as backend:
                await _run_final_semantic_ann(backend, "b", [str(i) for i in ids], threshold=0.9, log_buffer=log)
            cur = db.cursor()
            cur.execute("SELECT COUNT(*) FROM memory_links WHERE link_type = 'semantic'")
            print("PROBE links:", cur.fetchone()[0], log, flush=True)


def passages():
    found = []
    for path in sorted(Path("../hindsight-docs").rglob("*.md*")):
        if "node_modules" in path.parts or "versioned" in str(path):
            continue
        for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8", errors="ignore")):
            text = " ".join(block.split())
            if 60 < len(text) < 600 and not text.startswith(("```", "import ", "|", "<")):
                found.append(text)
    found = list(dict.fromkeys(found))
    random.Random(1).shuffle(found)
    return found[:8030]


def exactness():
    from sentence_transformers import SentenceTransformer

    texts = passages()
    vectors = SentenceTransformer("BAAI/bge-small-en-v1.5").encode(texts, batch_size=64, normalize_embeddings=True)
    queries, stored, texts = vectors[:30], vectors[30:], texts[30:]
    print(f"PROBE corpus: {len(stored)} real passages, 8 banks", flush=True)
    grant = repro.ADMIN_DSN
    with repro._disposable_schema() as url, repro._connect(url) as db:
        owner = repro.urlparse(url).username
        with repro._connect(grant) as admin:
            attempt("grant catalog", lambda: admin.cursor().execute(f"GRANT SELECT_CATALOG_ROLE TO {owner}") and None)
        ids = [uuid.uuid4() for _ in texts]
        cur = db.cursor()
        cur.executemany(
            "INSERT INTO memory_units (id, bank_id, text, embedding, event_date, fact_type) "
            "VALUES (:1, :2, :3, :4, SYSTIMESTAMP, 'world')",
            [(i.bytes, f"bank-{n % 8}", t, array.array("f", v)) for n, (i, t, v) in enumerate(zip(ids, texts, stored))],
        )
        db.commit()
        own = [n for n in range(len(ids)) if n % 8 == 0]
        similarity = queries @ stored[own].T
        truth = [{ids[own[k]].bytes for k in np.argsort(-row)[: repro.TOP_K]} for row in similarity]
        for state in ("migration", "rebuilt", "none"):
            if state != "migration":
                cur.execute("DROP INDEX idx_mu_embedding_hnsw")
            if state == "rebuilt":
                cur.execute(importlib.import_module(BASELINE)._VECTOR_INDEX)
            cur.callproc("DBMS_STATS.GATHER_TABLE_STATS", [None, "MEMORY_UNITS"])
            with repro._connect(url) as fresh:
                session = fresh.cursor()
                for shape in ("one-fact-type", "rewritten-limit"):
                    sql = _rewrite_pg_to_oracle(repro._semantic_sql(shape))[0]
                    for mode in ("FETCH FIRST", "FETCH EXACT FIRST"):
                        text = sql.replace("FETCH FIRST", mode)
                        recalls, times, plans = [], [], set()
                        for _ in range(4):
                            for query, expected in zip(queries, truth):
                                binds = {"1": array.array("f", query), "2": "bank-0"}
                                start = time.perf_counter()
                                session.execute(text, binds)
                                rows = session.fetchall()
                                times.append((time.perf_counter() - start) * 1000)
                                recalls.append(len({r[0] for r in rows} & expected) / repro.TOP_K)
                        try:
                            session.execute(text, binds)
                            session.fetchall()
                            session.execute(
                                "SELECT plan_table_output FROM TABLE(DBMS_XPLAN.DISPLAY_CURSOR(NULL, NULL, 'BASIC'))"
                            )
                            plan = "\n".join(r[0] for r in session)
                            plans.add("index" if "VECTOR$" in plan or "VECTOR INDEX" in plan else "scan")
                        except Exception as exc:
                            plans.add(str(exc)[:60])
                        print(
                            f"PROBE exact index={state} {shape} {mode}: recall mean={statistics.mean(recalls):.3f} "
                            f"min={min(recalls):.2f} p50={statistics.median(times[30:]):.1f}ms "
                            f"p95={sorted(times[30:])[85]:.1f}ms executed={plans}",
                            flush=True,
                        )


def cli():
    """The command the documentation gives for changing the dimension."""
    for flags in ([], ["--skip-extension-reconcile"], ["--embedding-dimension", "768"]):
        for schema in ([], ["--schema"]):
            with repro._disposable_schema() as url:
                extra = [*flags, *([*schema, repro.urlparse(url).username] if schema else [])]
                done = subprocess.run(
                    [sys.executable, "-m", "hindsight_api.admin.cli", "run-db-migration", *extra],
                    env={**os.environ, "HINDSIGHT_API_DATABASE_URL": url},
                    capture_output=True,
                    text=True,
                )
                errors = re.findall(r"^.*(?:Error|ORA-\d+).*$", done.stdout + done.stderr, re.M)
                print(
                    f"PROBE cli {flags} {schema}: exit={done.returncode} column={repro._column(url)} "
                    f"{errors[-1].strip()[:160] if errors and done.returncode else ''}",
                    flush=True,
                )


if __name__ == "__main__":
    # The configuration is cached on import: set after it, the ORA-00903 of the first run.
    assert os.environ["HINDSIGHT_API_DATABASE_BACKEND"] == "oracle"
    for step in (retain, dedup, links, cli) if "quick" in sys.argv else (ddl, retain, dedup, links, cli, exactness):
        try:
            result = step()
            if asyncio.iscoroutine(result):
                asyncio.run(result)
        except Exception:
            print(f"PROBE step {step.__name__} failed")
            traceback.print_exc()
