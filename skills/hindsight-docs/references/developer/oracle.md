# Oracle Database

Hindsight uses PostgreSQL as its default storage backend, but it also runs on
**Oracle Database 23ai** and **Oracle AI Database 26ai** — including Oracle
Autonomous AI Database — for organizations that standardize on Oracle
infrastructure. All memory operations — retain, recall, and reflect — work the
same way on Oracle; the backend is selected with a single environment variable.

This guide covers everything needed to run Hindsight against Oracle: the
prerequisites, the driver, a local quick start, provisioning a production
database, running migrations, and the handful of behavioural differences from
PostgreSQL.

:::info When to use Oracle
Oracle is the right choice when your organization already runs Oracle and needs
Hindsight to live inside that footprint. For everything else, the default
PostgreSQL backend is simpler to operate — see [Storage](./storage.md) for the
rationale. Oracle and PostgreSQL are configured independently; you pick one per
deployment.
:::

## Requirements

| Requirement | Details |
|-------------|---------|
| Oracle Database | **23ai** (23.4+) or **Oracle AI Database 26ai** (23.26). [Oracle Database Free](https://www.oracle.com/database/free/) is the local development and CI regression target. For Autonomous deployments, use a separate instance for [backend acceptance](#oracle-validation-policy). |
| `VECTOR` type | Used for embeddings. Requires the schema to live in an **ASSM tablespace** (see below). |
| Oracle Text | Full-text search uses Oracle Text indexes. The schema user needs the `CTXAPP` role. |
| Driver | [`python-oracledb`](https://python-oracledb.readthedocs.io/) ≥ 2.5.0, running in **thin mode** — pure Python, no Oracle Instant Client required. |

:::warning The schema must use an ASSM tablespace
Oracle's `SYSTEM` tablespace uses *manual* segment space management (MSSM),
which **does not support `VECTOR` columns**. Create the Hindsight user in a
tablespace with **Automatic Segment Space Management (ASSM)** — otherwise
migrations fail when they create embedding columns. The provisioning SQL below
does this for you.
:::

## Install the driver

The Oracle driver is an optional extra — it is not bundled with the default
packages. Install it alongside Hindsight:

```bash
# With the packaged extra
pip install "hindsight-api-slim[oracle]"

# Or add the driver to an existing install (e.g. the full hindsight-api package)
pip install hindsight-api oracledb
```

If the driver is missing at startup, Hindsight fails with:
`python-oracledb is required for Oracle backend. Install it with: pip install oracledb`.

## Quick start (local Oracle)

The fastest way to try Hindsight on Oracle is the bundled helper script, which
starts a local **Oracle Database Free** container, provisions the test
user with the correct tablespace and grants, and prints a ready-to-use
connection URL:

```bash
# Start Oracle Free in Docker and bootstrap the hindsight_test user
./scripts/dev/start-oracle.sh

# ...prints:
#   export HINDSIGHT_API_DATABASE_BACKEND=oracle
#   export HINDSIGHT_API_DATABASE_URL='oracle+oracledb://hindsight_test:hindsight_test@localhost:1521/FREEPDB1'

# Stop and remove the container when done
./scripts/dev/stop-oracle.sh
```

A cold start takes 60–120s while the database initializes. If the first run
reports a provisioning error, the database was still starting up — just re-run
`./scripts/dev/start-oracle.sh` once the container is healthy (it is idempotent).

Once the script prints the connection URL, export the variables it shows, and
**also set the schema** to the Oracle user it created:

```bash
export HINDSIGHT_API_DATABASE_SCHEMA=HINDSIGHT_TEST
```

Then run migrations and start the API (see the steps below). Setting the schema
is required on Oracle — see [step 3](#3-configure-hindsight). The local helper is
a quick start, not a substitute for the CI workflow or Autonomous acceptance.

## Oracle validation policy

| Stage | Target | What a pass establishes |
|-------|--------|-------------------------|
| CI regression | Disposable Oracle Free container with synthetic data. The fork's `oracle-integration-fork` workflow currently runs with `oracle-tests` on the PR or by manual dispatch. | The selected Oracle regression tests passed on that commit. Unit tests, skips and cancelled checks do not count as live results. |
| Backend acceptance | Dedicated non-production Oracle Autonomous AI Database, separate from production and other workloads. | The candidate API image works with the Autonomous profile expected at rollout. Oracle Free results do not transfer to this stage. |

For Oracle-relevant changes, require the Free regression result and record the
container image digest and database version as well as the commit. Qualify a
versioned image on the architectures in use before pinning it in both CI and
the local helper. Do not apply Free-specific bootstrap settings to Autonomous.

For Autonomous acceptance:

1. Verify the target's identity against the approved staging instance before
   migrations or writes. A temporary schema in production, a shared instance
   or a copy containing production data is not an acceptance target. If a
   dedicated instance cannot be verified, record **Autonomous acceptance: not
   run**; it blocks rollout. Do not connect to production as a fallback.
2. Test the API image identified by digest, with the same Oracle release,
   `python-oracledb` version and Thin mode, TCPS or mTLS profile, service class,
   and relevant pool and runtime grants planned for rollout. Run migrations
   separately with the staging schema owner; use a [runtime user without DDL
   privileges](#runtime-user-without-ddl-privileges) for the application.
3. Execute the applicable regression scenarios through the API, worker and
   database using synthetic data only. Check stored results and replay after a
   retry. If migrations or restoration are affected, exercise upgrade and
   restore against synthetic data as well; booting on an empty schema does not
   prove upgrade safety.
4. Remove only the test-owned data and objects and verify cleanup. Record the
   Git SHA, API image digest, staging target label, database and driver versions,
   cases executed and results, evidence links, and cleanup outcome. Never
   publish DSNs, passwords, wallets or other credentials. A missing, skipped or
   failed acceptance result is not approval to deploy.

## Production setup

### 1. Provision the schema user

Connect to your pluggable database as a privileged user (for example `SYSTEM`)
and create a dedicated tablespace and user for Hindsight. The tablespace **must**
use ASSM so `VECTOR` columns are supported:

```sql
-- ASSM tablespace (required for VECTOR columns). Size to your data volume.
CREATE BIGFILE TABLESPACE hindsight_ts
    DATAFILE 'hindsight_ts.dbf' SIZE 2G AUTOEXTEND ON NEXT 500M MAXSIZE UNLIMITED
    EXTENT MANAGEMENT LOCAL
    SEGMENT SPACE MANAGEMENT AUTO;

-- Dedicated schema user
CREATE USER hindsight IDENTIFIED BY "<strong-password>"
    DEFAULT TABLESPACE hindsight_ts
    TEMPORARY TABLESPACE temp
    QUOTA UNLIMITED ON hindsight_ts;

-- Object privileges Hindsight's migrations need
GRANT CONNECT, RESOURCE, CREATE TABLE, CREATE SEQUENCE, CREATE VIEW, CREATE PROCEDURE TO hindsight;

-- Oracle Text (full-text search indexes)
GRANT CTXAPP TO hindsight;
```

:::note Least privilege
`CONNECT` and `RESOURCE` cover the basics; the explicit `CREATE TABLE / SEQUENCE
/ VIEW / PROCEDURE` grants and `CTXAPP` are what the schema migrations require.
No `DBA` role is needed. On a managed service where `CREATE TABLESPACE` is not
available directly, provision the schema through the platform's admin tooling —
the requirements are unchanged: an **ASSM** default tablespace (needed for
`VECTOR` columns) plus the `CTXAPP` role.
:::

#### Runtime user without DDL privileges

The schema user above owns the tables and runs the migrations. The API itself
does not need DDL: on Oracle Database 23ai or 26ai, give it a separate user with
**schema privileges**, which cover the owner's current *and future* tables, so a
later migration does not need new grants:

```sql
CREATE USER hindsight_app IDENTIFIED BY "<strong-password>";
GRANT CREATE SESSION TO hindsight_app;
GRANT SELECT ANY TABLE, INSERT ANY TABLE, UPDATE ANY TABLE, DELETE ANY TABLE
    ON SCHEMA hindsight TO hindsight_app;
```

The runtime user needs no quota: rows are stored in the owner's schema. Point the
API at the runtime user and let migrations run as the owner:

```bash
export HINDSIGHT_API_DATABASE_URL='oracle+oracledb://hindsight_app:<password>@db.internal:1521/ORCLPDB1'
export HINDSIGHT_API_MIGRATION_DATABASE_URL='oracle+oracledb://hindsight:<password>@db.internal:1521/ORCLPDB1'
export HINDSIGHT_API_DATABASE_SCHEMA=HINDSIGHT   # the owner, not the runtime user
```

With `HINDSIGHT_API_MIGRATION_DATABASE_URL` set, the startup migrations and the
embedding-dimension check run as the owner; everything else runs as the runtime
user.

### 2. Build the connection URL

Hindsight uses SQLAlchemy-style URLs. The Oracle form is:

```
oracle+oracledb://USER:PASSWORD@HOST:PORT/SERVICE_NAME
```

| Part | Example | Notes |
|------|---------|-------|
| `USER` / `PASSWORD` | `hindsight` / `s3cret` | The schema user from step 1. URL-encode reserved characters (`@`, `/`, `:`) in the password. |
| `HOST:PORT` | `db.internal:1521` | The listener host and port (Oracle default is `1521`). |
| `SERVICE_NAME` | `FREEPDB1` | The **service name** of your pluggable database (not the SID). `FREEPDB1` for Oracle Free. |

Example:

```
oracle+oracledb://hindsight:s3cret@db.internal:1521/ORCLPDB1
```

#### Full connect descriptors and TNS aliases

The form above is Easy Connect, which can only express `host:port/service`. When you
need more — Autonomous Database over TCPS, `retry_count`, `ssl_server_dn_match`, or a
TNS alias from a `tnsnames.ora` — leave the host empty and pass the descriptor as a
`dsn` query parameter:

```
oracle+oracledb://USER:PASSWORD@/?dsn=DESCRIPTOR_OR_TNS_ALIAS
```

The descriptor has to be percent-encoded, like the password. For example, the
Autonomous Database descriptor

```
(description=(retry_count=20)(address=(protocol=tcps)(port=1522)(host=adb.example.com))(connect_data=(service_name=abc_low))(security=(ssl_server_dn_match=yes)))
```

becomes

```bash
export HINDSIGHT_API_DATABASE_URL="oracle+oracledb://hindsight:s3cret@/?dsn=$(python3 -c 'import urllib.parse,sys;print(urllib.parse.quote(sys.stdin.read().strip()))' <<< '(description=(retry_count=20)(address=(protocol=tcps)(port=1522)(host=adb.example.com))(connect_data=(service_name=abc_low))(security=(ssl_server_dn_match=yes)))')"
```

For wallet-based mTLS in Thin mode, use the approved TCPS descriptor or TNS
alias. Set `HINDSIGHT_API_ORACLE_CONFIG_DIR` to the directory containing
`tnsnames.ora` when using an alias,
`HINDSIGHT_API_ORACLE_WALLET_LOCATION` to the directory containing
`ewallet.pem`, and `HINDSIGHT_API_ORACLE_WALLET_PASSWORD` through your secret
store. The wallet password is separate from the database user's password.
See [python-oracledb connection handling](https://python-oracledb.readthedocs.io/en/latest/user_guide/connection_handling.html)
for the Thin mTLS file format. Do not put wallet material or connection
credentials in Git or logs. Keep server certificate verification enabled; do
not disable mTLS to work around a connection failure.

### 3. Configure Hindsight

Point Hindsight at Oracle with two environment variables:

```bash
export HINDSIGHT_API_DATABASE_BACKEND=oracle
export HINDSIGHT_API_DATABASE_URL='oracle+oracledb://hindsight:s3cret@db.internal:1521/ORCLPDB1'
export HINDSIGHT_API_DATABASE_SCHEMA=HINDSIGHT   # the Oracle user from step 1
```

`HINDSIGHT_API_DATABASE_BACKEND` defaults to `postgresql`; set it to `oracle` to
select the Oracle backend.

:::warning Set `DATABASE_SCHEMA` to your Oracle user
`HINDSIGHT_API_DATABASE_SCHEMA` defaults to `public` — a PostgreSQL concept. On
Oracle a schema **is a user**, there is no `public` schema, and leaving the
default makes migrations fail with `ORA-01435: user does not exist`. Set it to
the schema user you created in step 1, spelled exactly as Oracle stores it —
**uppercase** (e.g. `HINDSIGHT`) unless you created the user with a quoted
lower-case name.
:::

See [Configuration → Database](./configuration.md#database) for the full list of
database variables.

### 4. Run migrations

Hindsight runs the same schema migrations on Oracle as on PostgreSQL. By default
the API applies them automatically on startup
(`HINDSIGHT_API_RUN_MIGRATIONS_ON_STARTUP=true`). To run them explicitly — for
example in a controlled deploy step — use:

```bash
hindsight-admin run-db-migration
```

This routes through the dialect-aware migration runner and creates the Oracle
schema. (Unlike the admin CLI's data-movement commands, `run-db-migration`
is fully supported on Oracle — see [Limitations](#limitations-vs-postgresql).)

#### Embedding dimension

The baseline creates the embedding columns as `VECTOR(384, FLOAT32)`. On every
startup that runs migrations (`HINDSIGHT_API_RUN_MIGRATIONS_ON_STARTUP=true`, the default) — and with
`hindsight-admin run-db-migration --embedding-dimension <N>` —
with the built-in SQL memory store, Hindsight reconciles `memory_units.embedding` and `mental_models.embedding` with
the configured embeddings model, as it does on PostgreSQL:

| Column state | What happens |
|--------------|--------------|
| Same dimension as the model | Nothing. |
| Other dimension, table empty (a fresh install) | The column is replaced with `VECTOR(<N>, FLOAT32)` and its vector indexes are rebuilt with the same organization. Oracle cannot change a `VECTOR` dimension in place (`ALTER TABLE … MODIFY` fails with `ORA-51859` even on an empty table), so the column is renamed, re-added and the old one dropped; an interrupted run is finished by the next one, including the index rebuild (the dropped indexes' DDL is kept in a comment on the `embedding` column until they exist again). Workers booting together converge: one that loses a DDL race re-reads the catalog and carries on. |
| Other dimension, embeddings stored | Startup fails with an explicit error. Re-embed the data or configure a model with the stored dimension. |
| Flexible `VECTOR(*, *)` column (created by hand) | Accepted as long as every stored embedding has the model's dimension; never altered. |

So a deployment with a 1536-dimension model (OpenAI `text-embedding-3-small`,
Gemini `gemini-embedding-001` with 1536 output dimensions, …) needs no manual
DDL: the first startup sizes the empty tables.

### 5. Start the API

```bash
hindsight-api
```

On startup Hindsight logs the resolved database (with credentials masked); it
should show your Oracle host and confirm the Oracle backend is active.

## Configuration reference

Oracle-relevant settings, all documented in full on the
[Configuration](./configuration.md) page:

| Variable | Purpose |
|----------|---------|
| `HINDSIGHT_API_DATABASE_BACKEND` | `postgresql` (default) or `oracle`. |
| `HINDSIGHT_API_DATABASE_URL` | `oracle+oracledb://…` connection URL. |
| `HINDSIGHT_API_DATABASE_SCHEMA` | Schema/user for the tables. On Oracle set this to your schema user (uppercase); the `public` default fails. |
| `HINDSIGHT_API_MIGRATION_DATABASE_URL` | URL of the schema owner, used for migrations and the embedding-dimension check when the API connects as a [runtime user](#runtime-user-without-ddl-privileges). |
| `HINDSIGHT_API_RUN_MIGRATIONS_ON_STARTUP` | Auto-apply migrations when the API boots (default `true`). |
| `HINDSIGHT_API_ORACLE_VECTOR_SEARCH` | `exact` (default) or `approx` — see [Vector search](#vector-search). |
| `HINDSIGHT_API_ORACLE_VECTOR_TARGET_ACCURACY` | Target accuracy (1–100) of `approx` semantic recall (default `95`). |
| `HINDSIGHT_API_ORACLE_STATEMENT_CACHE_SIZE` | Per-session cursor/statement cache size for `python-oracledb` (default `0`, disabled; set e.g. `50` on single-schema deployments). |
| `HINDSIGHT_API_DB_POOL_MAX_SIZE` | Upper bound of the connection pool (default `100`); lower it to fit the service's session limit — see [Autonomous AI Database](#autonomous-ai-database). |

## Autonomous AI Database

Hindsight runs on Oracle Autonomous AI Database, including the Always Free tier
(verified on Oracle AI Database 26ai 23.26.3). Oracle manages the instance; you
manage the schema, users, grants and the connection.

- **Connection.** Use the approved TCPS profile, with mTLS when required (see
  [Full connect descriptors and TNS aliases](#full-connect-descriptors-and-tns-aliases)).
  Restrict access with an access control list or a private endpoint. The
  `_low` or `_tp` service suits the API; test the service class planned for rollout.
- **Sessions.** Always Free instances accept 30 concurrent sessions, shared with
  every other client of the database. `HINDSIGHT_API_DB_POOL_MAX_SIZE`
  (default `100`) is a per-process limit; budget all API/worker replicas and any separate
  read pool (controlled by `HINDSIGHT_API_READ_DB_POOL_MAX_SIZE`, default `100`) below 30,
  leaving capacity for other clients.
- **Storage.** Always Free instances have 20 GB. `memory_units` uses
  `LIST (bank_id) AUTOMATIC` partitioning. On Oracle AI Database 26ai
  `23.26.4.1.0` Always Free (ATP), Autonomous Database locks
  `_partition_large_extents=TRUE` (`ORA-01031` on `ALTER SESSION`), enforcing
  an `8 MB` initial extent floor on every materialized table partition and
  every LOB/VECTOR/JSON partition — `STORAGE (INITIAL 64K NEXT 64K)`,
  `MODIFY DEFAULT ATTRIBUTES`, `MOVE PARTITION`, `DEALLOCATE UNUSED`, and
  `SHRINK SPACE` do not lower that floor once a partition receives its first
  row. Dropping the unused `search_vector` CLOB column (migration
  `c4d5e6f7a8b9`) reduces materialized empty-bank overhead from `88.6 MB`
  (10 LOBs) to `80.6 MB` (9 LOBs) per bank; see
  [Always Free (20 GB) storage & capacity matrix](#always-free-20-gb-storage--capacity-matrix).
  Avoid unnecessary vector indexes on Always Free because the 20 GB quota
  fills fast. A global IVF index adds `298.1 MB` at 15,500 rows, a bounded
  `IVF LOCAL` (`NEIGHBOR PARTITIONS 4`) adds `265.1 MB`, and a default
  `IVF LOCAL` index expands past `2 GB` even at 1,550 rows and exceeds
  `6 GB` (`ORA-51908`/`ORA-01536`) at 15,500 rows. The audit log
  (`HINDSIGHT_API_AUDIT_LOG_ENABLED`) stores full request bodies and grows
  fastest, so enable it only while you need it.
- **Vector memory.** The vector pool is managed by the service: `vector_memory_size`
  reads `0` and cannot be set, and the pool grows when an HNSW index is created.
- **DDL latency.** Index creation and drops take seconds to minutes on a 1-ECPU
  instance (they wait for checkpoints); plan index changes outside peak hours.

### Always Free (20 GB) storage & capacity matrix

Measured live on Oracle AI Database 26ai `23.26.4.1.0` Always Free (ATP,
`USER_SEGMENTS` + `USER_LOBS`, 8 materialized `LIST (bank_id) AUTOMATIC` bank
partitions after inserting and deleting 1 row per bank; usable budget assumes
`18,432 MB` out of `20,480 MB`, reserving `2 GB` for system overhead, other
Hindsight tables, and audit/temp headroom):

| Configuration (`memory_units`, 8 banks) | LOB cols | 8-bank total | MB / materialized bank | Est. empty banks in 20 GB (`18 GB` usable) | Notes |
|---|---:|---:|---:|---:|---|
| Baseline (`o1a2b3c4d5e6` + `e2f4a6c8b0d1`) | 10 | `709.0 MB` | `88.625 MB` | `~207` | 8 MB table + 10 × 8.0625 MB LOB/LOB-index per bank (`~77.6 MB` avg across 8 partitions when `p_default` is deferred). |
| Baseline + `STORAGE (INITIAL 64K NEXT 64K)` + `SECUREFILE (ENABLE STORAGE IN ROW)` | 10 | `709.0 MB` | `88.625 MB` | `~207` | No reduction on materialized ATP partitions: service locks `_partition_large_extents=TRUE`, overriding `INITIAL 64K` to `8,192 KB` even for `NULL` or inline values. |
| `SEGMENT CREATION DEFERRED` (0 rows ever inserted) | 10 | `0.0 MB` | `0.0 MB` | — | Uninserted partitions occupy `0 MB`; first `INSERT` materializes all partition segments at `8 MB` each. |
| **After `c4d5e6f7a8b9` (drop unused `search_vector`)** | **9** | **`644.5 MB`** | **`80.5625 MB`** | **`~228`** | **Shipped default.** Metadata-only drop; saves `8.0625 MB`/bank (`-9.1%`) with zero semantic change or length cap. |
| Optional future: also convert `observation_scopes`, `attachment_ids`, `tags`, `text_signals` to `VARCHAR2(4000)` | 5 | `386.5 MB` | `48.3125 MB` | `~381` | Saves `40.3125 MB`/bank (`-45.5%`), but imposes a hard `4,000`-byte cap (`VARCHAR2(32767)` allocates an internal `8 MB` LOB on ATP) and requires table rewrite on existing data. |
| Reference: non-partitioned table (no bank pruning) | 10 | `3.25 MB` | `0.0 MB` incremental | Bounded by data only | Loses `LIST (bank_id)` partition pruning for `FETCH EXACT` scans. |

#### Audit of the 10 LOB columns on `memory_units`

| Column | Type | Needed as LOB? | Rationale |
|---|---|---|---|
| `text` | `CLOB` | **Yes** | Unbounded memory body; indexed by Oracle Text `CTXSYS.CONTEXT`. |
| `embedding` | `VECTOR(N, FLOAT32)` | **Yes** | Native vector column (stored internally as a SecureFile LOB; 1536d `FLOAT32` = `6,144 B` > inline threshold). |
| `context` | `CLOB` | **Yes** | Arbitrary contextual text; can exceed `4,000` bytes. |
| `metadata` | `CLOB` (JSON) | **Yes** | Arbitrary caller metadata JSON; can exceed `4,000` bytes. |
| `source_memory_ids` | `CLOB` (JSON) | **Yes** | Consolidated observations with >100 source UUIDs exceed `4,000` bytes. |
| `search_vector` | `CLOB` | **No (dropped)** | PostgreSQL-only full-text column; never read or written on Oracle. Dropped in `c4d5e6f7a8b9`. |
| `observation_scopes` | `CLOB` (JSON) | Bounded (`VARCHAR2(4000)` candidate) | Scope mode string or nested tag list; usually `< 200 B`, kept `CLOB` to avoid existing-table rewrite. |
| `attachment_ids` | `CLOB` (JSON) | Bounded (`VARCHAR2(4000)` candidate) | JSON array of attachment hashes; usually tiny, kept `CLOB` to avoid existing-table rewrite. |
| `tags` | `CLOB` (JSON) | Unbounded in API | Usually `< 500 B`, but callers can pass large tag lists; kept `CLOB` to avoid `ORA-12899`. |
| `text_signals` | `CLOB` | Unbounded in API | Space-separated entity names written at retain time (not indexed by Oracle Text); kept `CLOB` to avoid `ORA-12899`. |

Note that each bank's preallocated `8 MB` `embedding` LOB extent already holds
roughly `1,300` × `1536d` `FLOAT32` vectors (`6 KB` each) before allocating a
second extent. When adding an optional `IVF LOCAL (NEIGHBOR PARTITIONS 4)`
index on Always Free, budget an extra `~88–112 MB` per populated bank partition
(reducing the 20 GB ceiling from `~228` banks to `~90–100` banks).

## Vector search

Semantic recall ranks the bank's memories by `VECTOR_DISTANCE(…, COSINE)` against
the query embedding. The row-limiting clause decides whether that search is
exact or approximate:

- **`exact` (default)** — `FETCH EXACT FIRST n ROWS ONLY`. Every candidate row of
  the bank's partition is compared, so results are the true nearest neighbours.
  The `EXACT` keyword matters on Autonomous Database: there a bare `FETCH FIRST`
  is answered from a vector index whenever one exists, which with the baseline's
  global IVF index and the per-bank filter returned less than half of the true
  top-20 in our tests. Vector-ordered queries built elsewhere (temporal recall,
  link expansion) always use `EXACT`.
- **`approx`** — `HINDSIGHT_API_ORACLE_VECTOR_SEARCH=approx` switches semantic
  recall to `FETCH APPROX FIRST n ROWS ONLY WITH TARGET ACCURACY <n>` so Oracle
  may answer from the `memory_units.embedding` vector index. It only pays off for
  large banks: with the partition pruning on `bank_id`, exact search over a few
  thousand memories takes tens of milliseconds.

The baseline migration creates a global IVF index (`idx_mu_embedding_hnsw`,
organization `NEIGHBOR PARTITIONS`, despite its name). Drop it on Always Free
instances and keep `memory_units.embedding` unindexed up to tens of thousands of
rows per bank. Automatic `LIST (bank_id) AUTOMATIC` partitioning prunes queries
to the target bank's partition, so `FETCH EXACT` delivers `100%` recall in under
`10 ms` at p50 with `0 MB` of index overhead.

Only add a `LOCAL` IVF index tuned to `NEIGHBOR PARTITIONS 4` if a single bank
grows large enough that exact partition scans exceed your latency budget. Do
not create `IVF LOCAL` with default parameters on Always Free because its
default subpartition layout consumes over `2 GB` at 1,550 rows and over `6 GB`
at 15,500 rows.

Whether the optimizer uses a vector index when `approx` is enabled is
cost-based. Check with `EXPLAIN PLAN` (an HNSW scan appears as
`VECTOR INDEX HNSW SCAN`, and an IVF scan reads its
`VECTOR$…IVF_FLAT_CENTROIDS` tables) and measure recall against `exact` before
turning on `approx`.

### Vector index benchmarks

Measured live on Oracle AI Database 26ai `23.26.4.1.0` Always Free (ATP,
isolated schema `HS26_PROTO_LAB`) with `15,500` × `1536d` `FLOAT32` vectors
across three banks (`12,000`, `3,000`, and `500` rows; base table `153.0 MB`)
for top-20 queries (`TARGET ACCURACY 95` where approximate search applies):

| Strategy | Recall@20 (overall / 500-row bank) | Latency p50 / p95 | Per-bank p50 (`12k` / `3k` / `500`) | Index storage | Build time | Verdict |
|---|---|---|---:|---:|---:|---|
| **`EXACT` partitioned (`LIST (bank_id) AUTOMATIC`, no index)** | **`100.0%` / `100.0%`** | **`8.74 ms` / `37.09 ms`** | `33.00 / 8.74 / 2.37 ms` | **`0.0 MB`** | **`0.0 s`** | **Recommended default** up to tens of thousands of rows per bank. |
| `IVF Global` (baseline `o1a2b3c4d5e6`, post-filtered by `bank_id`) | `90.11%` / `70.33%` | `12.70 ms` / `17.88 ms` | `12.59 / 12.66 / 12.88 ms` | `298.06 MB` | `31.50 s` | Avoid on Always Free. Global centroids degrade recall on small banks. |
| `IVF LOCAL` (default parameters) | Not benchmarked at 15.5k | Not benchmarked | — | `> 6 GB` (`ORA-51908`/`ORA-01536`; `2,027.5 MB` at 1,550 rows) | — | **Never use.** Exhausts Always Free 20 GB storage. |
| `IVF LOCAL` (`NEIGHBOR PARTITIONS 4`) | `100.0%` / `100.0%` | `11.65 ms` / `47.41 ms` | `41.18 / 11.65 / 3.56 ms` | `265.06 MB` | `10.21 s` | Optional for very large banks (`< 500 MB` at 15.5k vectors), slower than `EXACT` at <= 12k rows/bank. |
| `IVF LOCAL` (`NEIGHBOR PARTITIONS 8`) | `100.0%` / `100.0%` | `12.97 ms` / `43.00 ms` | `37.71 / 12.97 / 4.79 ms` | `321.25 MB` | `9.93 s` | Optional for very large banks (`< 500 MB` at 15.5k vectors); extra subpartitions increase per-bank storage. |
| `DBMS_VECTOR_DATABASE` (`VecDB`) | `97.1%` / `91.2%` | `33.8 ms` / `39.3 ms` | — | `527.3 MB` duplicated | — | **NO-GO** (see below). |

When embedding-dimension reconciliation rebuilds a `LOCAL` IVF index on an
empty table, Hindsight explicitly binds `PARAMETERS (TYPE IVF, NEIGHBOR PARTITIONS 4) LOCAL`
and never emits an unbounded default `IVF LOCAL` statement.

`DBMS_VECTOR_DATABASE` (`VecDB`) is a **NO-GO** for Hindsight on Oracle 26ai for
four reasons:

- **Latency and recall regression.** At `33.8 ms` p50, it runs 3.6x slower than
  partitioned `EXACT` and drops recall on the small bank to `91.2%`.
- **Duplicated storage.** Storing vectors through `VecDB` duplicates `527.3 MB`
  on the Always Free `20 GB` quota.
- **No `bank_id` partition pruning.** Queries require explicit `partitions`
  arguments to avoid `ORA-51938` rather than pruning automatically by `bank_id`.
- **No native `SQL/PGQ` joins.** Graph traversals over `SQL/PGQ` cannot join
  natively against `DBMS_VECTOR_DATABASE` results.

## Full-text search

The BM25 arm uses an Oracle Text `CTXSYS.CONTEXT` index on `memory_units(text)`
with `SYNC (ON COMMIT)`. Every query term is wrapped in braces, so Oracle Text
reads it literally: reserved words (`NEAR`, `ABOUT`, …), operator characters and
`_` (Oracle Text's one-character wildcard) cannot change the expression, and
`snake_case` identifiers match the words the lexer indexed. Terms are
deduplicated, capped by `HINDSIGHT_API_BM25_MAX_QUERY_TERMS` like on
PostgreSQL, and combined with `ACCUM`, which ranks a memory higher the more query
terms it contains (`OR` scores it by its best single term, so a common word ranks
as high as the rare one the question is about).

## Hybrid search

Semantic, keyword, graph and temporal results are fused by Hindsight itself with
reciprocal rank fusion, then reranked by the configured reranker — the same
pipeline as on PostgreSQL, with every arm's scores in the recall trace. Oracle's
own hybrid search (hybrid vector indexes queried with `DBMS_HYBRID_VECTOR.SEARCH`)
is not used: a hybrid vector index computes its own embeddings with an
in-database ONNX model (or a provider called from the database), and queries it
with a `search_vector` must use that same model — a second vector space alongside
the embeddings Hindsight produces with its configured provider.

## Batch round-trip performance

`ops_oracle.py` batches entity resolution, reassertion, posting cleanup, and
temporal neighbor lookups into a bounded number of SQL round trips per chunk
with `executemany`, `JSON_TABLE`, and `CROSS APPLY` instead of one call per
item (chunk limits: `1,000` IDs per `IN`/`JSON_TABLE` lookup chunk, `5,000` rows
per `executemany` DML/PL/SQL chunk, and `500` temporal seeds per `CROSS APPLY`
chunk).

Measured on Oracle AI Database 26ai `23.26.4.1.0` Always Free (ATP) over TCPS
(`0.79 ms` p50 network RTT, client and database in the same cloud region, median
of 10 runs after 2 warmup runs, identical result sets before and after):

| Operation (`ops_oracle.py`) | Batch size (`N`) | Baseline p50 (round trips) | Batched p50 (round trips) |
|---|---:|---:|---:|
| `bulk_insert_entities` | `50` | `91.6 ms` (`100`) | `8.7 ms` (`3`) |
| `bulk_insert_entities` | `200` | `388.8 ms` (`400`) | `51.6 ms` (`3`) |
| `fetch_missing_entity_ids` | `50` | `47.3 ms` (`50`) | `2.5 ms` (`1`) |
| `fetch_missing_entity_ids` | `200` | `187.1 ms` (`200`) | `17.6 ms` (`1`) |
| `bulk_reassert_entities` | `50` | `131.5 ms` (`50`) | `2.6 ms` (`1`) |
| `bulk_reassert_entities` | `200` | `527.9 ms` (`200`) | `7.3 ms` (`1`) |
| `release_entity_postings` | `50` | `50.4 ms` (`54`) | `11.8 ms` (`5`) |
| `release_entity_postings` | `200` | `223.4 ms` (`204`) | `39.6 ms` (`5`) |
| `fetch_temporal_neighbors` | `50` | `132.1 ms` (`50`) | `46.8 ms` (`3`) |
| `fetch_temporal_neighbors` | `200` | `557.9 ms` (`200`) | `198.5 ms` (`9`) |

Across `N=50` and `N=200`, p50 latency drops by `64.4%` to `98.6%`
(`fetch_temporal_neighbors` drops `64.6%` at `N=50` and `64.4%` at `N=200`, and
`bulk_reassert_entities` drops `98.6%` at `N=200`). Eliminating per-item TCPS
round trips drives most of the speedup. For `fetch_temporal_neighbors`,
server-side `CROSS APPLY` execution dominates once round trips become constant.
The `9` round trips at `N=200` are array fetches that return `4,000` rows, not
per-item queries.

## Tags indexing, LOB fetch, and parallel recall performance

Migration `d8e9f0a1b2c3` adds `idx_documents_tags` (`GIN` on PostgreSQL,
upstream `#7408`) and upgrades Oracle 26ai tag filtering from full-table
`JSON_TABLE` scans over `CLOB` columns to native `JSON` (OSON) columns with
`MULTIVALUE` indexes (`idx_docs_tags_mv` on `documents(tags.string())` and
`LOCAL` `idx_mu_tags_mv` on `memory_units(tags.string())`). At statement
preparation time, `OracleConnection` expands bounded tag array filters (`&&`
and `@>`) into `JSON_EXISTS(..., '$[*]?(@.string() in (...))' PASSING ...)`
and `AND`-joined equality predicates so the optimizer selects `INDEX RANGE SCAN
(MULTI VALUE)` (with `JSON_TABLE` fallback for tag lists exceeding `64` items).

Measured live on Oracle AI Database 26ai `23.26.4.1.0` Always Free (ATP,
isolated schema `HS26_PROTO_LAB`, `15,000` `memory_units` rows / `12,000`-row
target bank, `2,000` `documents` rows, `20–25` timed iterations after `3`
warmup runs, `100%` result parity across all pairs):

| Workload | Baseline p50 / p95 | Optimized p50 / p95 | Improvement (p50) | Index storage | Plan / mechanism |
|---|---:|---:|---:|---:|---|
| LOB fetch (`60` rows × `4` CLOBs) | `166.75 / 237.29 ms` (`fetch_lobs=True`, `242.1` RT) | `1.35 / 1.50 ms` (`fetch_lobs=False`, `arr=500`, `1.1` RT) | `-99.2%` | `0.0 MB` | Inline `fetch_lobs=False` + `arraysize=500` / `prefetchrows=500`. |
| `documents.tags` (`any` overlap, `2k` rows) | `6.69 / 10.08 ms` | `0.94 / 1.02 ms` | `-85.9%` | `0.12 MB` | `INDEX RANGE SCAN (MULTI VALUE)` (`idx_docs_tags_mv`). |
| `documents.tags` (`all` contains, `2k` rows) | `8.05 / 9.73 ms` | `0.94 / 1.80 ms` | `-88.3%` | `0.12 MB` | `INDEX RANGE SCAN (MULTI VALUE)` (`idx_docs_tags_mv`). |
| `memory_units.tags` (`any` overlap, `12k` bank) | `70.60 / 82.95 ms` | `1.53 / 3.25 ms` | `-97.8%` | `0.56 MB` | `LOCAL` `INDEX RANGE SCAN (MULTI VALUE)` (`idx_mu_tags_mv`). |
| `memory_units.tags` (`all` contains, `12k` bank) | `79.41 / 86.35 ms` | `1.13 / 1.56 ms` | `-98.6%` | `0.56 MB` | `LOCAL` `INDEX RANGE SCAN (MULTI VALUE)` (`idx_mu_tags_mv`). |
| Oracle Text BM25 (`3` fact types) | `17.81 / 28.59 ms` (`3` arms) | `12.73 / 17.51 ms` (`1` pass) | `-28.5%` | `0.0 MB` | Single-pass `ROW_NUMBER() OVER (PARTITION BY fact_type ...)`. |
| Temporal entry-point (`3` fact types) | `133.80 / 149.52 ms` (`3` arms) | `54.52 / 62.08 ms` (`1` pass) | `-59.3%` | `0.0 MB` | Single-pass `ROW_NUMBER() OVER (PARTITION BY fact_type ...)`. |
| Full recall (`semantic + BM25 + temporal`, `3` fact types) | `238.61 / 252.27 ms` (serial) | `61.45 / 74.41 ms` (parallel) | `-74.2%` | `0.0 MB` | `asyncio.gather` across pooled Oracle connections + single-pass arms. |

`CREATE SEARCH INDEX ... FOR JSON` on `CLOB` was also benchmarked and rejected:
it consumed `3.75 MB` (`1.31 MB` + `2.44 MB`), was bypassed by `JSON_TABLE`
(`72.10 ms` p50), and ran slower than a full partition scan even when chosen by
`JSON_EXISTS` (`76.53 ms` vs `70.60 ms` p50). Native `JSON` + `MULTIVALUE`
indexes use `0.68 MB` total (`< 1.4%` of a `50 MB` budget) while cutting tag
query latency by `46×–70×` on `memory_units`.

### Wave-2 deep retrieval optimizations (Graph/PGQ, Oracle Text, Knowledge Banks & Hydration)

Migration `e9f0a1b2c3d4` and the Wave-2 retrieval changes target the remaining
query bottlenecks across SQL/PGQ link expansion, Oracle Text BM25,
`OracleKnowledgeStore`, and post-recall enrichment hydration:

- **Top-K pushdown before CLOB hydration (`ora/pgq.py`, `ops_oracle.py`).**
  Every graph expansion arm (`entity`, `semantic`, `causal`, observation
  expansion, and `query_entity_neighborhood_pgq`) ranks and caps candidate IDs
  (`FETCH FIRST ... ROWS ONLY`) *before* joining `memory_units` via
  `/*+ LEADING(...) USE_NL(mu) */` PK lookup, eliminating full-partition hash
  joins over CLOB columns. Observation entity expansion uses PGQ for seed
  sources/entities and joins `unit_entities` directly via `idx_ue_entity_unit`
  instead of probing `PK_MEMORY_UNITS` per posting.
- **Covering composite graph indexes (`e9f0a1b2c3d4`).** Upgrades
  `idx_ml_from_type_weight` and `idx_ml_to_type_weight` to 4-column covering
  indexes and adds `idx_ue_entity_unit`, `idx_ec_entity2_entity1`,
  `idx_mu_id_ft_upd`, and `idx_kb_pvec_bank_role`.
- **Oracle Text `FILTER BY fact_type` + `SDATA(bank_key)` + `DOMAIN_INDEX_SORT`.**
  Rebuilds `idx_mu_content_text` (`FILTER BY fact_type` + `MULTI_COLUMN_DATASTORE`
  `SDATA` over `SUBSTRB(bank_id, 1, 200)`) and `idx_kb_passages_text` (`SDATA`
  over `SUBSTRB(bank_id, 1, 200)`), adds `FIRST_ROWS(N) DOMAIN_INDEX_SORT` hints,
  and applies `SDATA(bank_key = ...)` pushdown when `bank_id` fits within 200
  UTF-8 bytes (preventing `DRG-12258` on 255-byte bank IDs while keeping SQL
  `WHERE bank_id = ...` exact).
- **Semantic late materialization & early graph launch (`sql/oracle.py`, `ora/recall.py`).**
  Single-pass multi-fact-type semantic recall ranks `(id, similarity)` before PK
  CLOB hydration, and Oracle `recall_unified` launches graph expansion as soon as
  semantic seeds land instead of waiting for BM25 and temporal to finish.
- **Parallel `OracleKnowledgeStore.search()` & Stage 3 elimination (`store_oracle.py`).**
  Fuses bank-existence + `SUM(passage_count)`, runs Stage 1 arms in parallel, runs
  Stage 2 candidate hydration + all-role extra vectors (including `sentence`) in
  parallel with `/*+ LEADING(k) USE_NL(...) */`, and applies sentence rescoring
  in memory to the exact top paged candidates (eliminating Stage 3's round-trip).
- **Parallel post-recall hydration (`recall_hydration.py`, `pg/documents.py`).**
  Runs `include_chunks`, `include_source_facts`, and `include_entities` concurrently
  after CPU token filtering, and fuses Oracle observation source-fact lookup into
  one `observation_sources JOIN memory_units` query.

Measured live on Oracle AI Database 26ai `23.26.4.1.0` Always Free (ATP,
isolated schema `HS26_PROTO_LAB`, `12,000` `memory_units` across 5 banks,
`59,975` `memory_links`, `28,800` `unit_entities`, `3,600` `observation_sources`,
`3,000` `kb_passages` + `6,000` `kb_passage_vectors`, `25` timed iterations
after `3` warmup runs, `100%` result parity):

| Workload | Wave-1 p50 / p95 (buffers) | Wave-2 p50 / p95 (buffers) | Improvement (p50) | Notes |
|---|---:|---:|---:|---|
| PGQ LinkExpansion (`world`, combined) | `46.13 / 52.87 ms` (`6,039` bufs) | `21.26 / 23.80 ms` (`1,405` bufs) | **`-53.9%`** (`-76.7%` bufs) | Top-K pushdown + covering edge indexes (`idx_ml_*`, `idx_ue_entity_unit`). |
| PGQ Observation entity arm | `27.35 / 31.11 ms` (`11,364` bufs) | `15.81 / 17.90 ms` (`480` bufs) | **`-42.2%`** (`-95.8%` bufs) | Direct `unit_entities` join + `obs_top` pushdown (`idx_mu_id_ft_upd`). |
| PGQ `query_entity_neighborhood_pgq` (2-hop) | `32.45 / 38.62 ms` (`6,888` bufs) | `21.91 / 25.41 ms` (`4,974` bufs) | **`-32.5%`** (`-27.8%` bufs) | Project `event_date` + push `LIMIT` before CLOB hydration. |
| Oracle Text BM25 (1 fact type, common term) | `17.72 / 21.84 ms` (`12,877` bufs) | `5.97 / 7.51 ms` (`226` bufs) | **`-66.3%`** (`-98.2%` bufs) | `FILTER BY fact_type` + `FIRST_ROWS(50) DOMAIN_INDEX_SORT`. |
| Oracle Text BM25 (3 fact types, small bank) | `12.75 / 14.32 ms` | `9.64 / 11.42 ms` | **`-24.4%`** | `SDATA(bank_key)` prunes cross-bank posting hits (`9,765 -> 398` rows). |
| Semantic single-pass (`3` fact types) | `22.27 / 25.44 ms` | `18.09 / 21.63 ms` | **`-18.8%`** | Late-materialize CLOBs after `ROW_NUMBER()` Top-K. |
| Full 4-arm E2E recall (`sem + BM25 + temp + graph`) | `73.27 / 80.19 ms` | `47.15 / 58.18 ms` | **`-35.6%`** | Combined Wave-2 arms + early graph launch after `sem_task`. |
| `OracleKnowledgeStore.search()` (E2E) | `27.44 / 40.84 ms` | `19.74 / 25.51 ms` | **`-28.1%`** (`-37.5%` p95) | Parallel Stage 1/2 + `SDATA` (`kw` `-68.4%`) + Stage 3 eliminated. |
| Post-recall hydration (`chunks + sources + entities`) | `14.70 / 16.97 ms` | `10.57 / 13.09 ms` | **`-28.1%`** (`-22.9%` p95) | 3 concurrent branches + fused 1-RT Oracle source-fact join. |

**Rejected Wave-2 candidates (tested live and dropped):**
- `FILTER BY bank_id` on `CTXSYS.CONTEXT`: fails with `ORA-29855` / `DRG-11309` (`VARCHAR2(256)` exceeds Oracle Text's 249-byte `FILTER BY` limit).
- `LOCAL` `CTXSYS.CONTEXT` on `memory_units`: fails with `ORA-29845` (unsupported on `LIST`-partitioned tables).
- Virtual column `ORA_HASH(bank_id)` in `FILTER BY`: fails with `ORA-60300`.
- `MDATA(bank_id)` pushdown: brace escaping is literal and parentheses in `bank_id` raise `ORA-30600`.
- Raw `SDATA(bank_id)` without `SUBSTRB(..., 1, 200)`: fails indexing 255-byte `bank_id` with `DRG-12258`.
- Single-query `UNION ALL` of 3 `FIRST_ROWS` BM25 arms: regressed `+13.6%` to `+40.8%` on rare queries / small banks.
- Temporal single-pass late materialization: slight regression (`8.13 ms -> 8.57 ms`, `+5.4%`) on narrow temporal windows.

### Wave-3 in-database ONNX inference optimizations (`HS_EMBED_1` & `HS_RERANK_1`)

Live profiling on Oracle AI Database 26ai (`23.26.4.1.0`, `2` ECPUs, isolated schema `HS26_PROTO_LAB`) uncovered why in-database ONNX inference dominated recall latency (`~6.35–6.97 s` total across `HS_EMBED_1` + `HS_RERANK_1`):

1. **Oracle 26ai caches only one active ONNX model per database session PGA.** Calling `HS_EMBED_1` -> `HS_RERANK_1` -> `HS_EMBED_1` on the same session evicted and cold-reloaded both models on every switch (`embed: 1,523 ms -> 1,939 ms`, `rerank: 2,502 ms -> 2,679 ms`). Sharing a single pool across `OracleInDbEmbeddings` and `OracleInDbCrossEncoder` forced `~4.3 s` of model thrashing on every recall.
2. **Per-model pool isolation + serialized session prewarm + explicit shutdown (`oracle_indb.py`).** `OracleInDbClient` now isolates pools by `(database_url, pool_key)` (`embed:<MODEL>` vs `rerank:<MODEL>`), exposes `aclose()` / `close_pools_for_loop()`, and `OracleInDbCrossEncoder.initialize()` prewarms `min(max_concurrent, 2)` sessions by default (`HINDSIGHT_API_RERANKER_ORACLE_PREWARM_SESSIONS`, serialized per pool and capped to `pool.max` to fit Always Free's 30-session limit), dropping steady-state query embedding from `1,489.3 ms` to `10.8 ms` (`-99.3%`, `138×` faster) even without replacing the ONNX models.
3. **Thread-safe query embedding LRU+TTL cache with async singleflight (`_oracle_indb_perf.py`).** `OracleInDbEmbeddings.encode_query()` caches exact queries keyed by `(model_name, exact_text)` without whitespace stripping (`HINDSIGHT_API_EMBEDDINGS_ORACLE_QUERY_CACHE_SIZE=512`, `HINDSIGHT_API_EMBEDDINGS_ORACLE_QUERY_CACHE_TTL=300`) and coalesces concurrent identical queries into one round trip, while leaving `encode_documents()` uncached.
4. **Balanced sharding, pair deduplication, `VARCHAR2(4000)` `JSON_TABLE`, and UTF-8-aware query-focused windowing (`oracle_indb.py`, `_oracle_indb_perf.py`).** Large rerank pools (`>= max_concurrent * 4`) shard evenly (`20/20/20/20` instead of `32/32/16`), duplicate clipped `(query, doc)` pairs are scored once, `JSON_TABLE` avoids per-row temporary `CLOB` descriptors, and `extract_query_focused_window()` (`HINDSIGHT_API_RERANKER_ORACLE_QUERY_FOCUS_WINDOW=true`) reserves explicit UTF-8 byte budgets for `[Date: ...]` headers while centering bounded snippets around query terms.
5. **Per-channel `QInt8` quantization + single shared `SpmTokenizer` + safe staged upload (`scripts/build_oracle_onnx_models.py`).** Quantizing transformer `MatMul` layers (`DynamicQuantizeLinear` + `MatMulInteger`, opset 17, IR v8), capping query tokens to half of `max_seq_len - 3` so long queries never starve documents, replacing `hs-rerank-1`'s two duplicate 256k-vocab `SpmTokenizer` nodes with one `Concat -> SpmTokenizer -> Slice` node, validating finite/dim/long-query outputs in `--verify`, and staging uploads before promoting target models cuts rerank steady-state PGA by `-88.4%` (`255.0 MB -> 29.5 MB`/session) and rerank compute latency by `-56.6%` at `NDCG@10 = 0.9994`.

Measured live on Oracle AI Database 26ai `23.26.4.1.0` Always Free (`HS26_PROTO_LAB`, `2` ECPUs, `5` realistic PT-BR/EN queries × `80` candidates, `5` consecutive `embed -> rerank` recall cycles):

| Configuration (`embed + rerank`) | Embed p50 | Rerank p50 | Total ONNX p50 | Speedup vs baseline | Top-5 / Top-10 | NDCG@10 | Session PGA (rerank) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: shared pool + FP32 (`N=80`, 3 shards `32/32/16`) | `1,489.3 ms` | `4,861.6 ms` | `6,350.2 ms` | `1.00×` | `1.000 / 1.000` | `1.0000` | `255.0 MB` |
| Isolated pools + FP32 (`N=80` full, 4 shards, no model change) | `10.8 ms` | `3,461.1 ms` | `3,471.9 ms` | **`1.83×` (`-45.3%`)** | `1.000 / 1.000` | `1.0000` | `255.0 MB` |
| Isolated pools + FP32 (`N=80`, `win=1000` qfocus, 4 shards) | `12.4 ms` | `2,996.9 ms` | `3,008.8 ms` | **`2.11×` (`-52.6%`)** | `1.000 / 0.960` | `0.9998` | `255.0 MB` |
| Isolated pools + `QInt8` (`N=80` full, 4 shards) | `6.6 ms` | `1,490.9 ms` | `1,497.5 ms` | **`4.24×` (`-76.4%`)** | `0.960 / 0.960` | `0.9994` | `29.5 MB` (`-88.4%`) |
| Isolated pools + `QInt8` (`N=80`, `win=750` qfocus, 4 shards) | `6.0 ms` | `1,190.1 ms` | `1,196.1 ms` | **`5.31×` (`-81.2%`)** | `1.000 / 0.960` | `0.9992` | `29.5 MB` |
| Isolated pools + `QInt8` (`N=40`, `win=1000` qfocus, 4 shards) | `6.7 ms` | `866.3 ms` | `873.0 ms` | **`7.27×` (`-86.3%`)** | `0.960 / 0.820` | `0.9809` | `29.5 MB` |
| Isolated pools + `QInt8` (`N=32`, `win=1000` qfocus, 4 shards) | `6.6 ms` | `408.0 ms` | `414.7 ms` | **`15.31×` (`-93.5%`)** | `0.840 / 0.700` | `0.9003` | `29.5 MB` |
| Isolated pools + `QInt8` (`N=24`, `win=750` qfocus, 4 shards) | `6.4 ms` | `250.5 ms` | `256.8 ms` | **`24.73×` (`-96.0%`)** | `0.840 / 0.700` | `0.8994` | `29.5 MB` |

To build and verify the `QInt8` Oracle 26ai ONNX artifacts reproducibly:

```bash
python scripts/build_oracle_onnx_models.py --kind embed --output hs_embed_1_qint8.onnx --verify
python scripts/build_oracle_onnx_models.py --kind rerank --output hs_rerank_1_qint8.onnx --verify
```

**Rejected Wave-3 candidates (tested live and dropped):**
- `/*+ PARALLEL(2) */` on single-connection `JSON_TABLE`: no speedup (`6,746 ms` vs `6,805 ms` FP32; `3,080 ms` vs `3,085 ms` `QInt8`) because `JSON_TABLE(:bind)` does not spawn parallel query slaves; explicit multi-connection sharding is `2.25×–2.34×` faster.
- `TABLE(SYS.ODCIVARCHAR2LIST)` bind vs `JSON_TABLE(..., VARCHAR2(4000))`: no improvement (`1,725.8 ms` vs `1,675.9 ms` on 2 shards) while adding Oracle object-type lookup overhead.
- `DBMS_VECTOR.INMEMORY_ONNX_MODEL` on single-BLOB models: still fails with `ORA-54485` (requires external initializers from `DATA_PUMP_DIR`).
- `QUInt8` dynamic quantization vs `QInt8`: `1.66×` slower on Oracle 26ai x86_64 (`5,093.4 ms` vs `3,075.6 ms`) and `5×` higher session PGA (`147.0 MB` vs `29.5 MB`) because `QInt8` maps directly to AVX-512 VNNI `VPDPBUSD`.
- Naive head truncation (`doc[:750]`): degraded `NDCG@10` to `0.8288` (`Top-5 = 0.680`) vs `0.8994` (`Top-5 = 0.840`) with query-focused windowing at identical latency.

## Oracle 26ai advanced feature assessment (ADR — LIN-258)

**Status: NO-GO on adopting Hybrid Vector Index, in-database ONNX embeddings, or JSON Relational Duality Views for the current Oracle 26ai backend.**

Measured on the live OCI Always Free `HINDSIGHT26` instance (Oracle AI Database 26ai EE `23.26.4.1.0`, `20 GB` disk quota, `2 OCPUs`, `sga_target=8000M`, `pga_aggregate_target=3000M`, `24,154` Cohere `embed-v4.0` 1536d `FLOAT32` vectors, baseline `USER_SEGMENTS = 2,310.81 MB`):

### 1. In-database ONNX embeddings (`DBMS_VECTOR.LOAD_ONNX_MODEL` / `VECTOR_EMBEDDING`) — NO-GO

| Official Oracle OML text model | `.onnx` size | Disk (`USER_SEGMENTS`) | Load (`BLOB`) | Cold call | Warm `p50` | Batch throughput (2 OCPUs) | Projected 24,154-row backfill | Peak 1-session PGA | Overlap@10 vs Cohere 1536d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multilingual_e5_small` (384d) | 117.32 MB | +121.88 MB | 3.45 s | 889.89 ms | 5.85 ms | 111.56 ms/row (`8.96/s`) | ~44.9 min | 212.76 MB | 0.46 |
| `all_MiniLM_L12_v2` (384d) | 127.15 MB | +137.87 MB | 3.11 s | 1,582.69 ms | 11.94 ms | 132.28 ms/row (`7.56/s`) | ~53.3 min | 263.53 MB (`955.1 MB` / 4 workers) | 0.29 |
| `multilingual_e5_base` (768d) | 1,063.45 MB | +1,089.87 MB | 19.21 s | 5,265.51 ms | 36.08 ms | 880.40 ms/row (`1.14/s`) | ~5.9 h | 611.28 MB (`1,551.9 MB` sess / `2,074.6 MB` total / 4 workers) | 0.45 |

- **Why NO-GO:** (1) embedding space and dimension mismatch against existing 1536d Cohere vectors (`0.29–0.46` Overlap@10); (2) `DBMS_VECTOR.INMEMORY_ONNX_MODEL` fails with `ORA-54485` on precompiled `BLOB` models (shared memory requires external initializers exported via OML4Py on x86_64 and loaded from `DATA_PUMP_DIR`), causing per-session PGA multiplication under concurrent workers; (3) 2-OCPU batch throughput is orders of magnitude slower than external embedding APIs.
- **Re-evaluation trigger:** only for a greenfield schema/instance provisioned from scratch (not a new `bank_id` in an existing schema, since `HINDSIGHT_API_EMBEDDINGS_*` is instance-wide and Oracle validates embedding dimensions table-wide) for local 384d/768d/1024d embeddings, or a separate future evaluation of ONNX cross-encoder reranking (`MiningFunction.REGRESSION`) restricted to top-K candidates.

### 2. Hybrid Vector Index (`CREATE HYBRID VECTOR INDEX` / `DBMS_HYBRID_VECTOR.SEARCH`) — NO-GO

- **No external vector reuse:** generates its own internal ONNX embeddings (`$VR` + internal IVF index, `0 MB` vector pool) rather than reusing `memory_units.embedding` (1536d).
- **Footprint (500 real rows):** consumes `13.25 MB` (`~640.1 MB` projected for 24,154 rows + `121.88 MB` ONNX ≈ `762 MB`, vs `71.93 MB` for the existing `CTXSYS.CONTEXT` index).
- **Commit vs visibility trade-off:** `MAINTENANCE AUTO` keeps commits fast (`3.86 ms` p50) but returns `0` hits immediately post-`COMMIT` (breaking synchronous retain visibility); `SYNC (ON COMMIT)` restores immediate visibility at ~10× write latency (`38.35 ms` p50 / `97.57 ms` p95; `110.81 ms` for a 10-row batch).
- **Multi-tenant filtering & pipeline fit:** `filter_by` on `bank_id` raises `ORA-20000` without explicit `INCLUDE`/`SDATA` configuration, and `25.41 ms` p50 hybrid search only replaces two arms already fused by Hindsight RRF and reranked.

### 3. JSON Relational Duality Views — NO-GO

- Reading `documents` + `chunks` via a Duality View (`0.99 ms` p50 / `5.63 ms` p95) is only ~1 ms p50 / ~4.5 ms p95 faster than a relational `JOIN` (`1.99 ms` p50 / `10.13 ms` p95) — too small to justify Oracle-specific schema divergence.
- `CLOB` JSON columns (`tags`) double-encode as JSON strings, and Hindsight has no document/REST consumer that justifies Oracle-specific schema divergence.

### References

- [Oracle: Understand Hybrid Vector Indexes](https://docs.oracle.com/en/database/oracle/oracle-database/26/vecse/understand-hybrid-vector-indexes.html)
- [Oracle: `CREATE HYBRID VECTOR INDEX`](https://docs.oracle.com/en/database/oracle/oracle-database/26/vecse/create-hybrid-vector-index.html)
- [Oracle: Import Pretrained Models in ONNX Format](https://docs.oracle.com/en/database/oracle/oracle-database/26/vecse/import-pretrained-models-onnx-format-vector-generation-database.html)
- [Oracle: `DBMS_VECTOR.INMEMORY_ONNX_MODEL`](https://docs.oracle.com/en/database/oracle/oracle-database/26/vecse/inmemory_onnx_model-dbms_vector.html)
- [Oracle: Always Free Autonomous AI Database](https://docs.oracle.com/en-us/iaas/autonomous-database-serverless/doc/autonomous-always-free.html)

## Limitations vs PostgreSQL

Memory operations behave identically on Oracle, but a few operational and
internal details differ:

- **Admin CLI data commands are PostgreSQL-only.** `hindsight-admin` backup,
  restore, bank export/import, and worker-status use asyncpg binary `COPY` and
  `TRUNCATE`, which are PostgreSQL-specific and not available on Oracle.
  Schema migrations (`run-db-migration`) *are* supported on Oracle.
- **No embedded database.** The `pg0` embedded PostgreSQL used for zero-config
  local development has no Oracle equivalent — Oracle always requires a running
  instance (use the [quick-start script](#quick-start-local-oracle) locally).
- **Consolidation reconciliation is skipped.** The similarity-based
  near-duplicate reconciliation pass in consolidation
  (`HINDSIGHT_API_CONSOLIDATION_DEDUP_THRESHOLD`) is a PostgreSQL-only path;
  consolidation still runs on Oracle, without that extra reconciliation step.
- **Entity resolution uses Oracle fuzzy matching.** Fuzzy entity lookup during
  retain uses Oracle's text matching rather than PostgreSQL's `pg_trgm` trigram
  matching. Behaviour is equivalent; the underlying mechanism differs.
- **Approximate search is opt-in for the recall-time lookups.**
  `HINDSIGHT_API_ORACLE_VECTOR_SEARCH=approx` affects the semantic arm of
  recall; the other recall-time vector-ordered lookups (temporal recall, link
  expansion) always search exactly. Separately, semantic link construction
  during retain always searches approx — `HINDSIGHT_API_ORACLE_VECTOR_SEARCH`
  does not change it.

## Troubleshooting

| Symptom | Cause / Fix |
|---------|-------------|
| `python-oracledb is required for Oracle backend` | The driver isn't installed. Run `pip install oracledb` (or install the `[oracle]` extra). |
| `ORA-01435: user does not exist` on migration | `HINDSIGHT_API_DATABASE_SCHEMA` is unset (defaults to `public`) or misspelled. Set it to your Oracle schema user, uppercase (e.g. `HINDSIGHT`). |
| Startup fails with `Cannot change embedding dimension from <X> to <N>` | The tables already hold embeddings of another dimension than the configured model. Re-embed the data (empty the tables and restart) or configure a model with `<X>` dimensions. See [Embedding dimension](#embedding-dimension). |
| `ORA-51803: Vector dimension count must match` on retain or recall | A flexible or hand-altered `VECTOR` column holds embeddings of several dimensions. Re-embed the stored rows with the configured model. |
| `ORA-01031: insufficient privileges` during startup migrations | The API connects as a runtime user without DDL rights. Set `HINDSIGHT_API_MIGRATION_DATABASE_URL` to the schema owner — see [Runtime user without DDL privileges](#runtime-user-without-ddl-privileges). |
| Semantic recall differs between Oracle Free and Autonomous Database | Fixed by `FETCH EXACT`: a bare `FETCH FIRST` is approximate on Autonomous Database when a vector index exists. Upgrade, or see [Vector search](#vector-search). |
| Migration errors when creating embedding/`VECTOR` columns | The schema user's default tablespace is not ASSM (often the `SYSTEM` tablespace). Recreate the user in an ASSM tablespace as shown above. |
| Full-text search errors / missing Oracle Text index | The schema user is missing the `CTXAPP` role. Run `GRANT CTXAPP TO <user>;`. |
| `ORA-12514` / service not found | The URL uses a SID or wrong service name. Use the pluggable database **service name** (e.g. `FREEPDB1`), not the SID. |
| Login works manually but fails from Hindsight | A reserved character in the password isn't URL-encoded. Encode `@ / : ?` in the `DATABASE_URL`. |

## See also

- [Storage](./storage.md) — why PostgreSQL is the default, and how Oracle fits in
- [Configuration](./configuration.md#database) — all database environment variables
- [Installation](./installation.md) — packaging and deployment options
- [Admin CLI](./admin-cli.md) — administrative commands (PostgreSQL-only data operations)
