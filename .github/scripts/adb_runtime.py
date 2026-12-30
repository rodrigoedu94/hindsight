"""Exercise the candidate's public archive regressions as a separate DML user."""

import asyncio
import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tests.oracle_container import Container

_TABLES = ("banks", "memory_units", "invalidated_memory_units", "memory_links", "unit_entities", "entities")


@dataclass(frozen=True)
class Runtime:
    name: str
    url: str = field(repr=False)


@contextmanager
def _runtime_account(container: "Container") -> Iterator[Runtime]:
    from tests.oracle_container import IDENTITY

    actor = "HS_RUNTIME_" + secrets.token_hex(5).upper()
    password = "Hs9" + secrets.token_hex(11)
    with container.connect("ADMIN", container.secret("ADMIN")) as admin:
        cursor = admin.cursor()
        if cursor.execute(IDENTITY).fetchall() != [(None,)]:
            raise ValueError("Unexpected cloud identity")
        cursor.execute(f'CREATE USER {actor} IDENTIFIED BY "{password}"')
        uid = None
        try:
            cursor.execute(f"GRANT CREATE SESSION TO {actor}")
            (uid,) = cursor.execute("SELECT user_id FROM dba_users WHERE username = :u", u=actor).fetchone()
            yield Runtime(actor, container.url(actor, password))
        finally:
            cursor.execute(f"DROP USER {actor} CASCADE")
            if cursor.execute("SELECT 1 FROM dba_users WHERE username = :u OR user_id = :n", u=actor, n=uid).fetchone():
                raise RuntimeError("Runtime account remains")


def _grant(owner_url: str, actor: str) -> None:
    import oracledb
    from hindsight_api.engine.db.oracle import _oracle_connect_params

    with oracledb.connect(**_oracle_connect_params(owner_url)) as owner:
        cursor = owner.cursor()
        for table in _TABLES:
            cursor.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO {actor}")
        cursor.execute(f"GRANT SELECT, INSERT, UPDATE ON graph_maintenance_queue TO {actor}")


async def _exercise(url: str, actor: str, owner: str) -> None:
    from hindsight_api.engine.db import create_database_backend
    from tests.test_curation_archive_roundtrip import _archive_round_trip, test_oracle_archive_large_causal_snapshot

    backend = create_database_backend("oracle")
    await backend.initialize(url, min_size=1, max_size=2)
    bank = "adb-runtime"
    try:
        async with backend.acquire() as connection:
            session = await connection.fetchval("SELECT SYS_CONTEXT('USERENV','SESSION_USER') FROM dual")
            schema = await connection.fetchval("SELECT SYS_CONTEXT('USERENV','CURRENT_SCHEMA') FROM dual")
            if (session, schema) != (actor, owner) or session == schema:
                raise RuntimeError("Curation requires a distinct user in the migrated schema")
            await _archive_round_trip(connection)
            await connection.execute("INSERT INTO banks (bank_id, name) VALUES ($1,$1)", bank)
        try:
            await test_oracle_archive_large_causal_snapshot((None, backend, bank))
        finally:
            async with backend.acquire() as connection:
                await connection.execute("DELETE FROM banks WHERE bank_id=$1", bank)
    finally:
        await backend.shutdown()


def restore(owner_url: str, owner: str) -> None:
    from hindsight_api.config import clear_config_cache
    from tests.oracle_container import Container

    with _runtime_account(Container.from_env()) as runtime:
        _grant(owner_url, runtime.name)
        os.environ.update(HINDSIGHT_API_DATABASE_SCHEMA=owner, HINDSIGHT_API_DATABASE_URL=runtime.url)
        clear_config_cache()
        try:
            asyncio.run(_exercise(runtime.url, runtime.name, owner))
        finally:
            os.environ.pop("HINDSIGHT_API_DATABASE_SCHEMA")
            os.environ["HINDSIGHT_API_DATABASE_URL"] = owner_url
            clear_config_cache()
