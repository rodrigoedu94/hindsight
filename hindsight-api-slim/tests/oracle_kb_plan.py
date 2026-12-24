from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from hindsight_api.engine.db.base import ResultRow
from hindsight_api.engine.db.oracle import OracleConnection
from hindsight_api.engine.schema import fq_table


def _previous_join(query: str) -> str:
    """Reconstruct the pre-fix joins for a bounded comparison on the same bank and candidate payload."""
    projection, separator, source = query.partition(" FROM JSON_TABLE(")
    columns = projection.partition("*/ ")[2]
    keys, join, clauses = source.partition(" k JOIN ")
    where = clauses.partition(" WHERE ")[2]
    assert separator and columns and join and where
    if "v.role," in columns:
        sql = f"SELECT /*+ LEADING(k) USE_NL(v) */ {columns} FROM {fq_table('kb_passage_vectors')} v"
        alias = "v"
    else:
        sql = (
            f"SELECT /*+ LEADING(k) USE_NL(p d) */ {columns} FROM {fq_table('kb_passages')} p "
            f"JOIN {fq_table('kb_documents')} d ON d.bank_id = p.bank_id AND d.document_id = p.document_id"
        )
        alias = "p"
    return (
        f"{sql} JOIN JSON_TABLE({keys} k ON k.document_id = {alias}.document_id AND k.idx = {alias}.idx WHERE {where}"
    )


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
def check_candidate_plans(*, previous: bool = False) -> Iterator[None]:
    original = OracleConnection.fetch
    checked: set[str] = set()

    async def fetch(conn: OracleConnection, query: str, *args: Any, timeout: float | None = None) -> list[ResultRow]:
        if "JSON_TABLE($3" in query and "VECTOR_DISTANCE" in query:
            if previous:
                query = _previous_join(query)
            else:
                await _assert_no_cartesian(conn, query, *args)
            checked.add(query)
        return await original(conn, query, *args, timeout=timeout)

    with patch.object(OracleConnection, "fetch", fetch):
        yield
    assert len(checked) == 2, "Expected passage and extra-vector candidate queries"
