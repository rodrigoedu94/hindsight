"""Search query construction and snippet extraction for ``PostgresTurnStore.search``.

Separates Postgres native/BM25 and Oracle Text search adaptations (including
``OracleLiteralStr`` identifier binds and ``DBMS_LOB.SUBSTR`` snippets) from the
upstream ``TurnStore`` contract in ``turns.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..._text_search import session_turns_indexed_text, text_search_index_name
from ...knowledge.store import idf_term_ctes
from ..db.oracle import OracleLiteralStr
from ..schema import fq_table
from ..sql import create_sql_dialect
from ..sql.postgresql import page_bm25_arm
from .models import SessionSearchHit

SNIPPET_WORDS = 32
SNIPPET_CHARS = 240


@dataclass(frozen=True)
class TurnSearchOptions:
    """Resolved search inputs passed from ``PostgresTurnStore.search``."""

    backend_type: str
    config: Any
    tokens: list[str]
    rank_pool: int


@dataclass(frozen=True)
class TurnSearchPlan:
    """Prepared search SQL, bind arguments, and normalized backend name."""

    sql: str
    args: tuple[Any, ...]
    backend_type: str


def _literal_value(backend_type: str, value: str) -> str:
    return OracleLiteralStr(value) if backend_type == "oracle" else value


def _literal_list(backend_type: str, values: list[str]) -> list[str]:
    return [OracleLiteralStr(v) for v in values] if backend_type == "oracle" else values


def _native_ranking(query: str, args: list[Any]) -> tuple[list[str], str, str]:
    # Native ranks by BM25's IDF, as the knowledge passages do (knowledge/store.py,
    # idf_term_ctes): each matching word counts by its rarity in the bank, and a word much
    # commoner than the query's rarest is left out. ts_rank_cd alone has no IDF: on a live
    # bank (312k turns) "sankey labels" ranked turns holding only "labels" first, and the
    # ones about sankey never surfaced. ts_rank_cd only breaks ties. N is the bank's turns
    # by the sessions' last seq: a count of the turns themselves grows with the bank.
    args.append(query)
    ctes = idf_term_ctes(
        table=fq_table("session_turns"),
        bank_param="$1",
        query_param=f"${len(args)}",
        n_sql=f"SELECT coalesce(sum(last_seq), 0)::float8 FROM {fq_table('sessions')} WHERE bank_id = $1",
    )
    order_by = (
        "(SELECT coalesce(sum(w.idf), 0) FROM terms w "
        "WHERE t.search_vector @@ to_tsquery('simple', quote_literal(w.w))) DESC, "
        "ts_rank_cd(t.search_vector, (SELECT q FROM tq)) DESC, t.created_at DESC, t.session_id, t.seq DESC"
    )
    # No word rare enough leaves tq.q NULL, and `@@ NULL` matches nothing.
    return ctes, order_by, "AND t.search_vector @@ (SELECT q FROM tq)"


def _bm25_ranking(dialect: Any, query: str, opts: TurnSearchOptions, args: list[Any]) -> tuple[list[str], str, str]:
    config = opts.config
    args.append(
        dialect.prepare_bm25_text(
            opts.tokens,
            query,
            text_search_extension=config.text_search_extension,
            max_query_terms=config.bm25_max_query_terms,
        )
    )
    bm25 = page_bm25_arm(
        config.text_search_extension,
        table_alias="t",
        text_param=f"${len(args)}",
        pg_search_function_schema=config.text_search_extension_pg_search_function_schema,
        pg_search_tokenizer=config.text_search_extension_pg_search_tokenizer,
        max_query_terms=config.bm25_max_query_terms,
        pgroonga_max_query_matches=config.text_search_extension_pgroonga_max_query_matches,
        backend_type=opts.backend_type,
        table="session_turns",
        index_name=fq_table(text_search_index_name("session_turns")),
    )
    return [], bm25.order_by, bm25.match_filter


def _ranking_parts(dialect: Any, query: str, opts: TurnSearchOptions, args: list[Any]) -> tuple[list[str], str, str]:
    if opts.backend_type != "oracle" and opts.config.text_search_extension == "native":
        return _native_ranking(query, args)
    return _bm25_ranking(dialect, query, opts, args)


def _filter_clauses(backend_type: str, search: Any, args: list[Any]) -> str:
    """Append filter values in placeholder order after the ranking parameters."""
    where = ""
    if search.session_ids is not None:
        args.append(_literal_list(backend_type, search.session_ids))
        where += f" AND t.session_id = ANY(${len(args)}::text[])"
    if search.start is not None:
        args.append(search.start)
        where += f" AND t.created_at >= ${len(args)}"
    if search.end is not None:
        args.append(search.end)
        where += f" AND t.created_at < ${len(args)}"
    if search.role is not None:
        args.append(search.role)
        where += f" AND t.role = ${len(args)}"
    return where


def build_turn_search_plan(bank_id: str, search: Any, opts: TurnSearchOptions) -> TurnSearchPlan:
    """Build the ranked turn-search SQL query and positional bind tuple."""
    backend_type = opts.backend_type
    dialect = create_sql_dialect(backend_type)
    args: list[Any] = [_literal_value(backend_type, bank_id)]
    ctes, order_by, match_filter = _ranking_parts(dialect, search.query, opts, args)
    where = _filter_clauses(backend_type, search, args)
    # Oracle cuts its snippet here (CLOB, by character); Postgres reads the page's text whole and
    # cuts it below, in Python, around the query's words.
    snippet = f"DBMS_LOB.SUBSTR(t.text, {SNIPPET_CHARS}, 1)" if backend_type == "oracle" else "t.text"
    args.append(search.limit + 1)
    # Two steps: the page's keys, best first, then the snippet for those rows only. ts_headline
    # in the ranking query ran on every match before the LIMIT. The score is the rank, not the
    # raw one: each backend's BM25 has its own scale (an IDF sum, a negated distance,
    # paradedb.score), as in the page search.
    source = f"{fq_table('session_turns')} t WHERE t.bank_id = $1{where} {match_filter}"
    if ctes:
        # Native: rank only the newest RANK_POOL matches. Ranking reads each match's stored
        # tsvector from TOAST: a common word matched ~190k of a bank's 850k turns, and ranking
        # them all took 15-19 s; ranking a pool of 2,000 took 29 ms warm, 280 ms cold. The pool
        # reads only heap columns (no search_vector), newest first: GIN hands matches back in
        # storage order, oldest first, and a cut there would miss the recent turns. Filters
        # stay fast as they drop rows before ranking. The other backends rank in their own
        # BM25 index, with the LIMIT, and need no pool.
        ctes.append(
            f"""pool AS (
                        SELECT t.session_id, t.seq FROM {source}
                        ORDER BY t.created_at DESC LIMIT {opts.rank_pool})"""
        )
        source = (
            f"pool p JOIN {fq_table('session_turns')} t "
            "ON t.bank_id = $1 AND t.session_id = p.session_id AND t.seq = p.seq"
        )
    ctes.append(
        f"""page AS (
                    SELECT t.session_id, t.seq, ROW_NUMBER() OVER (ORDER BY {order_by}) AS rnk
                    FROM {source}
                    ORDER BY {order_by}
                    LIMIT ${len(args)})"""
    )
    sql = f"""
                WITH {", ".join(ctes)}
                SELECT t.session_id, t.seq, t.role, t.created_at, {snippet} AS snippet, 1.0 / (60 + p.rnk) AS score
                FROM page p
                JOIN {fq_table("session_turns")} t ON t.bank_id = $1 AND t.session_id = p.session_id AND t.seq = p.seq
                ORDER BY p.rnk
                """
    return TurnSearchPlan(sql=sql, args=tuple(args), backend_type=backend_type)


async def fetch_turn_snippets(conn: Any, rows: list[Any], tokens: list[str], backend_type: str) -> list[str]:
    """Return display snippets for a fetched page (Oracle already sliced in SQL)."""
    snippets = [r["snippet"] or "" for r in rows]
    if backend_type == "oracle" or not snippets:
        return snippets
    # Whatever the backend matched with, the snippet is cut around the query's plain words, from
    # the indexed (capped) text: the words a hit can come from, and cutting from the whole
    # text cost +170 ms p50 on long tool outputs. The text is capped in Python and bound: cut
    # in SQL, a SQL_ASCII database split a multibyte character and failed the search (#5986).
    heads = await conn.fetch(
        "SELECT ts_headline('simple', u.x, to_tsquery('simple', $1), "
        f'\'MaxWords={SNIPPET_WORDS}, MinWords={SNIPPET_WORDS // 2}, StartSel="", StopSel=""\') AS h '
        "FROM unnest($2::text[]) WITH ORDINALITY AS u(x, i) ORDER BY u.i",
        " | ".join(tokens),
        [session_turns_indexed_text(s) for s in snippets],
    )
    return [h["h"] or "" for h in heads]


def map_search_hits(rows: list[Any], snippets: list[str], limit: int) -> tuple[list[SessionSearchHit], bool]:
    """Map fetched rows and snippets into hits and the ``more`` pagination flag."""
    hits = [
        SessionSearchHit(
            session_id=r["session_id"],
            seq=int(r["seq"]),
            role=r["role"],
            at=r["created_at"],
            snippet=snippet.strip(),
            score=round(float(r["score"]), 6),
        )
        for r, snippet in zip(rows, snippets)
    ]
    return hits[:limit], len(hits) > limit
