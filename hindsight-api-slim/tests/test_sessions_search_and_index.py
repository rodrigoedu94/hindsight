"""Sessions: session and turn search, BM25 clauses, native index, and indexing limits."""

import pytest

from hindsight_api.engine.sessions.turns import TurnSearch
from tests.session_test_helpers import (
    _bank,
    _req,
    _turns,
    disable_decision_model,
    pin_sessions_enabled,
)


@pytest.fixture(autouse=True)
def _no_decision_model(request, monkeypatch):
    """No decision model unless a test sets one: a written note then goes out, whatever the env says."""
    disable_decision_model(request, monkeypatch)


@pytest.fixture(autouse=True)
def _fresh_config(monkeypatch):
    """Sessions on (the default, pinned against a developer .env), and a fresh config after each test."""
    yield from pin_sessions_enabled(monkeypatch)


async def test_session_search_treats_like_wildcards_as_text(memory, request_context):
    """ "%", "_" and "!" in q match themselves: "%" is not every session, "_" is not any char."""
    bank, s = _bank(), memory.sessions
    for session_id in ("my_chat", "my!chat", "myxchat"):
        await s.append(
            bank, session_id, _req({"id": "1", "role": "user", "text": "hi"}), request_context=request_context
        )

    async def found(q: str) -> list[str]:
        return sorted(x.session_id for x in (await s.list(bank, q=q, request_context=request_context)).items)

    assert await found("%") == []
    assert await found("y_c") == ["my_chat"]
    assert await found("y!c") == ["my!chat"]
    assert await found("chat") == ["my!chat", "my_chat", "myxchat"]


@pytest.mark.parametrize(
    "extension,match,order",
    [
        (
            "native",
            "AND t.search_vector @@ to_tsquery('simple', $2)",
            "ts_rank_cd(t.search_vector, to_tsquery('simple', $2)) DESC",
        ),
        ("pg_search", "AND t.search_vector @@@ paradedb.boolean(", "paradedb.score(t.search_vector) DESC"),
        (
            "pg_textsearch",
            "AND t.text <@> to_bm25query($2, 'idx_session_turns_text_search') < 0",
            "t.text <@> to_bm25query($2, 'idx_session_turns_text_search') ASC",
        ),
        ("pgroonga", "AND t.text &@~ ", "pgroonga_score(t.tableoid, t.ctid) DESC, t.session_id, t.seq"),
        ("vchord", "to_bm25query('idx_session_turns_text_search', tokenize($2, 'llmlingua2'))", "DESC"),
    ],
)
def test_session_search_uses_each_backends_bm25_over_the_text_column(extension, match, order):
    """The same BM25 clauses as the knowledge passages (one plain `text` column), native included."""
    from hindsight_api.engine.sql.postgresql import page_bm25_arm

    arm = page_bm25_arm(
        extension, table_alias="t", text_param="$2", table="session_turns", pgroonga_max_query_matches=3000
    )
    assert match in arm.match_filter and arm.order_by.endswith(order)
    oracle = page_bm25_arm(
        extension,
        table_alias="t",
        text_param="$2",
        table="session_turns",
        backend_type="oracle",
        pgroonga_max_query_matches=3000,
    )
    assert "CONTAINS(t.text," in oracle.match_filter


async def test_a_tool_output_kept_without_index_is_read_but_not_searched(memory, request_context):
    bank, s = _bank(), memory.sessions
    tool = {"id": "2", "role": "tool", "kind": "tool_result", "call_id": "c", "text": "secret-ish build log"}
    await s.append(
        bank,
        "quiet",
        _req({"id": "1", "role": "user", "text": "build it"}, tool, index_tool_output=False),
        request_context=request_context,
    )
    await s.append(bank, "loud", _req(dict(tool)), request_context=request_context)
    assert await _turns(memory, bank, "quiet", request_context) == [
        ("user", "build it"),
        ("tool", "secret-ish build log"),
    ]
    found = await s.search(bank, TurnSearch(query="log", limit=10), request_context=request_context)
    assert [(h.session_id, h.seq) for h in found.hits] == [("loud", 1)]


async def test_a_long_turn_is_indexed_by_its_first_and_last_4kb(memory, request_context):
    """The cap keeps the index small and ranking fast (_text_search.session_turns_indexed_text): a word
    only in the middle of a long tool output is not found, its head and tail are, and the turn reads
    back whole."""
    bank, s = _bank(), memory.sessions
    output = "headword " + "filler " * 2000 + "middleword " + "filler " * 2000 + "tailword"
    tool = {"id": "1", "role": "tool", "kind": "tool_result", "call_id": "c", "text": output}
    await s.append(bank, "s1", _req(tool), request_context=request_context)

    async def seqs(q: str) -> list[int]:
        found = await s.search(bank, TurnSearch(query=q, limit=5), request_context=request_context)
        return [h.seq for h in found.hits]

    assert await seqs("headword") == [1] and await seqs("tailword") == [1]
    assert await seqs("middleword") == []
    assert await _turns(memory, bank, "s1", request_context) == [("tool", output)]


async def test_the_native_turn_index_is_bank_scoped_with_no_pending_list(memory):
    """GIN over (bank_id, search_vector) with btree_gin, fastupdate off: see
    _text_search.create_session_turns_native_index for why."""
    from hindsight_api.config import get_config

    if get_config().text_search_extension != "native":
        pytest.skip("the native index only")
    backend = await memory._get_backend()
    async with backend.acquire() as conn:
        indexdef = await conn.fetchval(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'idx_session_turns_text_search' "
            "AND schemaname = current_schema()"
        )
    assert "USING gin (bank_id, search_vector)" in indexdef and "fastupdate=off" in indexdef


async def test_a_rare_word_ranks_above_a_common_one(memory, request_context):
    """Native search weights words by rarity (BM25 IDF): a turn with the rare word of the query beats
    turns that say only its common word, however often. ts_rank_cd alone ranked the common word first."""
    from hindsight_api.config import get_config

    if get_config().text_search_extension != "native":
        pytest.skip("the native ranking only")
    bank, s = _bank(), memory.sessions
    common = [{"id": str(i), "role": "assistant", "text": "labels labels labels on every chart"} for i in range(30)]
    await s.append(bank, "busy", _req(*common), request_context=request_context)
    await s.append(
        bank, "rare", _req({"id": "1", "role": "user", "text": "the sankey chart"}), request_context=request_context
    )
    found = await s.search(bank, TurnSearch(query="sankey labels", limit=3), request_context=request_context)
    assert [(h.session_id, h.seq) for h in found.hits] == [("rare", 1)]
    assert found.hits[0].snippet == "the sankey chart" and not found.more
    # The common word alone still finds its turns.
    only_common = await s.search(bank, TurnSearch(query="labels", limit=3), request_context=request_context)
    assert len(only_common.hits) == 3 and only_common.more


async def test_native_search_ranks_the_newest_matches_only(memory, request_context, monkeypatch):
    """Ranking reads each match's vector, so native search ranks a pool of the newest RANK_POOL
    matches (850k turns: 15-19 s for a common word, 29 ms with a pool of 2,000). Newest, not the
    index's storage order, which hands back the oldest first."""
    from hindsight_api.config import get_config
    from hindsight_api.engine.sessions import turns as T

    if get_config().text_search_extension != "native":
        pytest.skip("the native ranking only")
    monkeypatch.setattr(T, "RANK_POOL", 3)
    bank, s = _bank(), memory.sessions
    for i in range(1, 7):
        await s.append(
            bank,
            "s1",
            _req({"id": str(i), "role": "user", "text": f"deploy step {i}"}),
            request_context=request_context,
        )
    found = await s.search(bank, TurnSearch(query="deploy", limit=10), request_context=request_context)
    assert [h.seq for h in found.hits] == [6, 5, 4] and not found.more


def test_the_indexed_text_is_cut_by_character_in_python():
    """#5986: cut in SQL, a SQL_ASCII database split a multibyte character and failed the append."""
    from hindsight_api._text_search import SESSION_TURN_TEXT_KEEP_CHARS, session_turns_indexed_text

    assert session_turns_indexed_text("short") == "short"
    assert session_turns_indexed_text(None) == ""
    long = "作" * 3000 + "😀" * 3000  # 9 KB + 12 KB of multibyte characters
    capped = session_turns_indexed_text(long)
    # Whole characters: the first and the last 4,096 of them, never a split byte.
    head, tail = long[:SESSION_TURN_TEXT_KEEP_CHARS], long[-SESSION_TURN_TEXT_KEEP_CHARS:]
    assert capped == f"{head} {tail}" and head.startswith("作" * 3000) and tail.endswith("😀" * 3000)
    assert capped.encode().decode() == capped


async def test_a_long_multibyte_turn_is_stored_and_found(memory, request_context):
    bank, s = _bank(), memory.sessions
    # Far over the 8 KB cut, multibyte across both cut points; the word sits in the indexed head.
    text = "zanzibar " + "作业" * 3000 + "😀" * 3000
    await s.append(bank, "s1", _req({"id": "1", "role": "user", "text": text}), request_context=request_context)
    found = await s.search(bank, TurnSearch(query="zanzibar", limit=5), request_context=request_context)
    assert [(h.session_id, h.seq) for h in found.hits] == [("s1", 1)]
    assert await _turns(memory, bank, "s1", request_context) == [("user", text)]
