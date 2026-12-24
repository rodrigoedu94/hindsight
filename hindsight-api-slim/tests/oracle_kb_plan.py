"""Check the plans of the actual candidate queries with their original binds."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from hindsight_api.engine.db.base import ResultRow
from hindsight_api.engine.db.oracle import OracleConnection


async def _assert_no_cartesian(conn: OracleConnection, sql: str, *args: Any) -> None:
    statement = f"kb_{uuid4().hex[:16]}"
    await conn.execute(f"EXPLAIN PLAN SET STATEMENT_ID = '{statement}' FOR {sql}", *args)
    try:
        steps = await conn.fetch("SELECT operation, options FROM plan_table WHERE statement_id = $1", statement)
        assert steps, "Oracle returned no plan for the candidate query"
        assert not any(step["operation"] == "MERGE JOIN" and step["options"] == "CARTESIAN" for step in steps), (
            "MERGE JOIN CARTESIAN multiplies the candidate keys by every document in the bank"
        )
    finally:
        await conn.execute("DELETE FROM plan_table WHERE statement_id = $1", statement)


@contextmanager
def check_candidate_plans() -> Iterator[None]:
    """Explain both candidate lookups on the sessions that run them."""
    original = OracleConnection.fetch
    checked: set[str] = set()

    async def fetch(conn: OracleConnection, query: str, *args: Any, timeout: float | None = None) -> list[ResultRow]:
        if "JSON_TABLE($3" in query and "VECTOR_DISTANCE" in query:
            await _assert_no_cartesian(conn, query, *args)
            checked.add(query)
        return await original(conn, query, *args, timeout=timeout)

    with patch.object(OracleConnection, "fetch", fetch):
        yield
    assert len(checked) == 2, "Expected passage and extra-vector candidate queries"
