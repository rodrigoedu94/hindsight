"""Execute one canary stage with the selected checkout's application code."""

import asyncio
import importlib.util
import os
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from adb_canary import StageInput

_BANK = "adb-canary"
_API = f"/v1/default/banks/{_BANK}"
_CONTENT = {
    "baseline": "The baseline observatory catalogs cerulean comets.",
    "candidate": "The candidate found a vermilion telescope.",
    "worker": "The worker mapped a chartreuse nebula.",
    "rollback": "The restored observatory records amber asteroids.",
}


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _package_root():
    expected = Path.cwd() / "hindsight_api" / "__init__.py"
    spec = importlib.util.find_spec("hindsight_api")
    _require(spec is not None and spec.origin and Path(spec.origin).resolve() == expected, "Wrong API origin")
    return expected.parent


def _check_drained(cursor):
    for sql in (
        "SELECT COUNT(*) FROM async_operations WHERE status IS NULL OR status != 'completed'",
        "SELECT COUNT(*) FROM sessions WHERE save_plan IS NOT NULL",
        "SELECT COUNT(*) FROM documents WHERE original_text IS NULL OR LENGTH(original_text) = 0",
    ):
        _require(cursor.execute(sql).fetchone() == (0,), "Unsafe application rollback")


def _check_schema(url, owner, *, empty=False, drained=False):
    import oracledb
    from hindsight_api.engine.db.oracle import _oracle_connect_params

    with oracledb.connect(**_oracle_connect_params(url)) as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT SYS_CONTEXT('USERENV', 'SESSION_USER'), SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') FROM dual"
        )
        _require(cursor.fetchone() == (owner, owner), "Unexpected Oracle schema owner")
        cursor.execute(
            "SELECT JSON_VALUE(cloud_identity, '$.DATABASE_OCID') FROM sys.v_$pdbs "
            "WHERE con_id = TO_NUMBER(SYS_CONTEXT('USERENV','CON_ID'))"
        )
        _require(cursor.fetchall() == [(None,)], "Refusing a database with a cloud identity")
        if empty:
            cursor.execute("SELECT COUNT(*) FROM user_tables")
            _require(cursor.fetchone() == (0,), "Baseline requires an empty Oracle schema")
            return None
        if drained:
            _check_drained(cursor)
        cursor.execute("SELECT version_num FROM alembic_version")
        revisions = cursor.fetchall()
        _require(len(revisions) == 1, "Expected one Oracle Alembic revision")
        return revisions[0][0]


async def _retain(client, document, *, queued=False):
    from hindsight_api.api.http import RetainResponse

    operation_id = str(uuid4()) if queued else None
    response = await client.post(
        f"{_API}/memories",
        json={
            **({"operation_id": operation_id} if queued else {}),
            "async": queued,
            "items": [
                {
                    "document_id": document,
                    "content": _CONTENT[document],
                    "timestamp": "2026-01-15T00:00:00Z",
                }
            ],
        },
    )
    response.raise_for_status()
    body = RetainResponse.model_validate_json(response.content, strict=True, by_name=False)
    _require(
        body.success is True and body.is_async is queued and body.items_count == 1 and body.bank_id == _BANK,
        "Retain did not acknowledge the synthetic item",
    )
    if queued:
        _require(body.operation_id == operation_id, "Worker operation identity changed")
        return body.operation_id
    return None


async def _recall(client, document):
    from hindsight_api.api.http import DocumentResponse, RecallResponse

    stored = await client.get(f"{_API}/documents/{document}")
    stored.raise_for_status()
    content = _CONTENT[document]
    row = DocumentResponse.model_validate_json(stored.content, strict=True)
    _require((row.bank_id, row.id) == (_BANK, document), "Unexpected document")
    _require(row.original_text == content and row.memory_unit_count > 0, "Stored content changed")

    recalled = await client.post(f"{_API}/memories/recall", json={"query": content, "types": ["world", "experience"]})
    recalled.raise_for_status()
    memories = RecallResponse.model_validate_json(recalled.content, strict=True)
    _require(
        any(result.document_id == document and content in result.text for result in memories.results),
        "Recall did not return the synthetic item",
    )


async def _wait_for_worker(client, operation):
    from hindsight_api.api.http import OperationStatusResponse

    async with asyncio.timeout(330):
        while True:
            response = await client.get(f"{_API}/operations/{operation}")
            response.raise_for_status()
            task = OperationStatusResponse.model_validate_json(response.content, strict=True)
            _require(task.operation_id == operation, "Operation acknowledgment did not match")
            if task.status == "completed":
                _require(
                    task.started_at
                    and task.completed_at
                    and "error_message" in task.model_fields_set
                    and not task.error_message,
                    "Worker completion evidence is incomplete",
                )
                return
            _require(task.status in ("pending", "processing"), "Worker failed to complete the operation")
            await asyncio.sleep(1)


def _memory_engine(url):
    from hindsight_api.engine.memory_engine import MemoryEngine
    from hindsight_api.engine.task_backend import BrokerTaskBackend
    from tests.oracle_wave4_support import DateparserQueryAnalyzer, StubCrossEncoder, StubEmbeddings

    memory = MemoryEngine(
        db_url=url,
        memory_llm_provider="mock",
        memory_llm_model="mock",
        embeddings=StubEmbeddings(),
        cross_encoder=StubCrossEncoder("oracle", scores=[1.0] * 500, sigmoid_temperature=3.5),
        query_analyzer=DateparserQueryAnalyzer(),
        pool_min_size=1,
        pool_max_size=5,
        run_migrations=False,
        skip_llm_verification=True,
    )
    _require(isinstance(memory._task_backend, BrokerTaskBackend), "Expected a queued operation")
    return memory


async def _exercise_candidate(client):
    from hindsight_api.api.http import ReflectResponse

    await _recall(client, "baseline")
    await _retain(client, "candidate")
    await _recall(client, "candidate")
    operation = await _retain(client, "worker", queued=True)
    await _wait_for_worker(client, operation)
    await _recall(client, "worker")
    response = await client.post(f"{_API}/reflect", json={"query": _CONTENT["worker"], "budget": "low"})
    response.raise_for_status()
    answer = ReflectResponse.model_validate_json(response.content, strict=True)
    _require(answer.text.strip() and not answer.abstained, "Reflect failed")


async def _exercise_rollback(client):
    existing = ("baseline", "candidate", "worker")
    for document in existing:
        await _recall(client, document)
    await _retain(client, "rollback")
    for document in (*existing, "rollback"):
        await _recall(client, document)


@asynccontextmanager
async def _server(url):
    import uvicorn
    from hindsight_api.api.http import create_app

    app = create_app(_memory_engine(url))
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, lifespan="on"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(120):
                while not server.started:
                    _require(not task.done(), "API exited before readiness")
                    await asyncio.sleep(0.1)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=90)


async def _exercise(stage, url):
    from adb_health import ApiHealth
    from httpx import AsyncClient

    async with _server(url) as endpoint, AsyncClient(base_url=endpoint, timeout=120) as client:
        response = await client.get("/health")
        response.raise_for_status()
        health = ApiHealth.model_validate_json(response.content, strict=True)
        _require(
            health.status == "healthy" and health.database == "connected",
            "Oracle readiness check failed",
        )
        if stage == "candidate":
            from adb_clients import verify

            await _exercise_candidate(client)
            await verify(endpoint, _BANK, "worker", _CONTENT["worker"])
        elif stage == "rollback":
            await _exercise_rollback(client)
        else:
            await _retain(client, "baseline")
            await _recall(client, "baseline")


def _run(stage: str, package: Path, payload: StageInput) -> str:
    url, owner, revision = payload.url, payload.owner, payload.revision
    os.environ.update(
        HINDSIGHT_API_DATABASE_BACKEND="oracle",
        HINDSIGHT_API_DATABASE_SCHEMA=owner,
        HINDSIGHT_API_DATABASE_URL=url,
        HINDSIGHT_API_LLM_PROVIDER="mock",
        HINDSIGHT_API_RETAIN_LLM_PROVIDER="mock",
        HINDSIGHT_API_RUN_MIGRATIONS_ON_STARTUP="false",
        HINDSIGHT_API_WORKER_MAX_SLOTS="1",
        HINDSIGHT_API_WORKER_CONSOLIDATION_RESERVED_SLOTS="0",
        HINDSIGHT_API_QUERY_ANALYZER="dateparser",
        HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION="false",
        HINDSIGHT_API_MIGRATION_ISOLATION="false",
        HINDSIGHT_API_WORKER_ENABLED=str(stage == "candidate").lower(),
        HINDSIGHT_API_WORKER_POLL_INTERVAL_MS="100",
    )
    before = _check_schema(url, owner, empty=stage == "baseline", drained=stage == "rollback")
    _require(before == revision, "Unexpected schema revision before startup")
    if stage != "rollback":
        from hindsight_api.migrations import run_migrations

        run_migrations(url, schema=owner)
    asyncio.run(_exercise(stage, url))
    after = _check_schema(url, owner)
    if stage == "rollback":
        _require(after == revision, "Rollback changed the Oracle Alembic revision")
    else:
        from alembic.script import ScriptDirectory

        head = ScriptDirectory(str(package / "alembic")).get_current_head()
        _require(after == head, "Oracle did not reach the selected checkout's Alembic head")
    return after


if __name__ == "__main__":
    # Keep app stdout (including native writes) off the revision protocol pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="ascii") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        package = _package_root()
        from pydantic import TypeAdapter

        payload = TypeAdapter(StageInput).validate_json(sys.stdin.buffer.read(), strict=True)
        print(_run(sys.argv[1], package, payload), file=protocol)
