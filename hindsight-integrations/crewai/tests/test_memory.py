"""Contracts for the CrewAI text memory adapter (LIN-663, Codex Astra, 2026-12-26 23:46 UTC)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.memory import MemoryMatch, MemoryRecord
from crewai.tools.memory_tools import RecallMemoryTool, RememberTool
from hindsight_client_api.exceptions import NotFoundException
from hindsight_client_api.models.recall_request import RecallRequest
from hindsight_client_api.models.recall_result import RecallResult
from pydantic import ValidationError

from hindsight_crewai import HindsightCrew, HindsightError, HindsightMemory, HindsightStorage


def test_default_lock_does_not_include_chromadb() -> None:
    lock = (Path(__file__).parents[1] / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "chromadb"' not in lock.splitlines()


def _crew(memory: HindsightMemory, llm: BaseLLM) -> Crew:
    agent = Agent(role="Tutor", goal="Recall the schedule", backstory="Study guide", llm=llm)
    task = Task(description="When does the group meet?", expected_output="Weekday", agent=agent)
    return HindsightCrew(agents=[agent], tasks=[task], memory=memory, tracing=False)


def test_legacy_external_memory_argument_cannot_silently_disable_memory(memory: HindsightMemory) -> None:
    class OfflineLLM(BaseLLM):
        def call(self, messages: Any, **kwargs: Any) -> str:
            raise AssertionError("Invalid configuration must fail before kickoff")

    agent = Agent(role="Tutor", goal="Recall", backstory="Test", llm=OfflineLLM(model="offline"))
    task = Task(description="When?", expected_output="Answer", agent=agent)
    with pytest.raises(ValidationError, match="external_memory"):
        HindsightCrew(agents=[agent], tasks=[task], external_memory=memory, tracing=False)


@pytest.mark.parametrize("setting", ["cache", "checkpoint", "agent_cache"])
def test_rejects_unbound_or_cached_memory_tools(memory: HindsightMemory, setting: str) -> None:
    class OfflineLLM(BaseLLM):
        def call(self, messages: Any, **kwargs: Any) -> str:
            raise AssertionError("Unsafe crew must fail before kickoff")

    agent = Agent(
        role="Tutor", goal="Recall", backstory="Test", llm=OfflineLLM(model="offline"), cache=setting == "agent_cache"
    )
    task = Task(description="When?", expected_output="Answer", agent=agent)
    options = {setting: True} if setting != "agent_cache" else {}
    with pytest.raises(ValidationError, match="cache|caching|checkpoint"):
        HindsightCrew(agents=[agent], tasks=[task], memory=memory, tracing=False, **options)


@pytest.mark.parametrize("start_first", [False, True])
@pytest.mark.parametrize("read_only", [False, True])
def test_each_crew_owns_its_agents(start_first: bool, read_only: bool) -> None:
    class OfflineLLM(BaseLLM):
        def call(self, messages: Any, **kwargs: Any) -> str:
            return "Final Answer: Tuesday"

    def new_agent() -> Agent:
        return Agent(role="Tutor", goal="Recall", backstory="Test", llm=OfflineLLM(model="offline"))

    def build(agent: Agent, bank: str, locked: bool = False) -> HindsightCrew:
        task = Task(description=bank, expected_output="Answer", agent=agent)
        memory = HindsightMemory(backend=HindsightStorage(bank_id=bank), read_only=locked)
        return HindsightCrew(agents=[agent], tasks=[task], memory=memory, tracing=False)

    shared = new_agent()
    first = build(shared, "red")
    with (
        patch.object(HindsightStorage, "save", autospec=True) as save,
        patch.object(HindsightStorage, "search", return_value=[]),
    ):
        if start_first:
            first.kickoff()
        with pytest.raises(ValidationError, match="fresh agent"):
            build(shared, "blue", read_only)
        if not start_first:
            first.kickoff()
        build(new_agent(), "blue", read_only).kickoff()
    assert [c.args[0]._bank_id for c in save.call_args_list] == (["red"] if read_only else ["red", "blue"])


@pytest.mark.parametrize("action", ["search_memory", "save_to_memory"])
def test_two_agents_never_share_memory_tool_results(action: str) -> None:
    prompts: dict[str, list[str]] = {"red": [], "blue": []}
    payload = {"queries" if action == "search_memory" else "contents": ["same"]}

    class ScriptedLLM(BaseLLM):
        def call(self, messages: Any, **kwargs: Any) -> str:
            history = prompts[self.model]
            history.append(str(messages))
            if len(history) == 1:
                return f"Thought: use memory\nAction: {action}\nAction Input: {json.dumps(payload)}"
            return "Final Answer: Done"

    def search(storage: HindsightStorage, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        if query != "same":
            return []
        return [{"id": "fact", "context": f"FACT-{storage._bank_id}", "score": 1.0, "metadata": {}}]

    agents = [
        Agent(
            role=bank,
            goal="Recall",
            backstory="Test",
            llm=ScriptedLLM(model=bank),
            memory=HindsightMemory(backend=HindsightStorage(bank_id=bank)),
            max_iter=3,
        )
        for bank in prompts
    ]
    tasks = [Task(description=agent.role, expected_output="Answer", agent=agent, context=[]) for agent in agents]
    crew = HindsightCrew(agents=agents, tasks=tasks, tracing=False)
    with (
        patch.object(HindsightStorage, "search", search),
        patch.object(HindsightStorage, "save", autospec=True) as save,
    ):
        crew.kickoff()
    if action == "search_memory":
        assert "FACT-blue" in prompts["blue"][-1]
        assert "FACT-red" not in prompts["blue"][-1]
    else:
        assert [c.args[0]._bank_id for c in save.call_args_list if c.args[1] == "same"] == ["red", "blue"]


def test_crew_dump_never_exposes_the_configured_client() -> None:
    class UnusedLLM(BaseLLM):
        def call(self, messages: Any, **kwargs: Any) -> str:
            raise AssertionError("Serialization must not call the LLM")

    storage = HindsightStorage(bank_id="school", api_key="synthetic-test-key")
    crew = _crew(HindsightMemory(backend=storage), UnusedLLM(model="offline"))
    exported = crew.model_dump()["memory"]
    assert exported.get("storage") is None
    assert "backend" not in exported
    assert "synthetic-test-key" not in crew.model_dump_json()


def test_agent_batch_without_a_bound_bank_stops_before_the_task(
    memory: HindsightMemory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    prompts = []

    class OfflineLLM(BaseLLM):
        def call(self, messages: Any, **kwargs: Any) -> str:
            prompts.append(messages)
            return "Final Answer: Tuesday."

    agent = Agent(role="Tutor", goal="Recall", backstory="Study guide", llm=OfflineLLM(model="offline"), memory=memory)
    task = Task(description="When does the group meet?", expected_output="Weekday", agent=agent)
    crew = Crew(agents=[agent], tasks=[task], cache=False, tracing=False)
    with (
        patch.object(OpenAICompletion, "call", side_effect=AssertionError("Unexpected model call")) as provider,
        patch(
            "crewai.memory.unified_memory._default_embedder", side_effect=AssertionError("Unexpected embedding")
        ) as embed,
        patch.object(memory.backend, "_get_client") as client,
    ):
        with pytest.raises(RuntimeError, match="not bound"):
            crew.kickoff_for_each(inputs=[{}])
        provider.assert_not_called()
        embed.assert_not_called()
        client.assert_not_called()
    assert prompts == []


def test_crew_batch_keeps_the_hindsight_bank(memory: HindsightMemory) -> None:
    class OfflineLLM(BaseLLM):
        def call(self, messages: Any, **kwargs: Any) -> str:
            return "Final Answer: Tuesday."

    crew = _crew(memory, OfflineLLM(model="offline"))
    with (
        patch.object(OpenAICompletion, "call", side_effect=AssertionError("Unexpected model call")) as provider,
        patch.object(memory.backend, "save") as save,
        patch.object(memory.backend, "search", return_value=[]) as search,
    ):
        assert len(crew.kickoff_for_each(inputs=[{}, {}])) == 2
        assert save.call_count == search.call_count == 2
        assert all(call.kwargs["agent"] == "Tutor" for call in save.call_args_list)
        provider.assert_not_called()


@pytest.mark.parametrize("contents", [["private"], ["first", "second"]])
def test_tool_without_an_agent_cannot_write_to_the_shared_bank(contents: list[str]) -> None:
    storage = HindsightStorage(bank_id="school", per_agent_banks=True)
    memory = HindsightMemory(backend=storage)
    with patch.object(storage, "_get_client") as client:
        with pytest.raises(ValueError, match="agent"):
            RememberTool(memory=memory)._run(contents)
        client.assert_not_called()
        memory.remember("private", agent_role="Tutor")
        assert client.return_value.retain.call_args.kwargs["bank_id"] == "school-tutor"


@pytest.mark.parametrize("tags", [None, [], ["school"]])
def test_exact_scope_is_preserved_even_when_untagged(tags: list[str] | None) -> None:
    storage = HindsightStorage(bank_id="school", recall_tags=tags, recall_tags_match="exact")
    memory = HindsightMemory(backend=storage)
    with patch.object(storage, "_get_client") as client:
        client.return_value.recall.return_value.results = []
        memory.recall("schedule")
        args = client.return_value.recall.call_args.kwargs
        assert args["tags_match"] == "exact"
        assert args["tags"] == tags
        RecallRequest(query="schedule", tags=args["tags"], tags_match=args["tags_match"])
        with pytest.raises(ValueError):
            memory.reset_all()
        client.return_value.delete_bank.assert_not_called()


def test_crew_tool_deduplicates_repeated_recall_results(memory: HindsightMemory) -> None:
    with patch.object(memory.backend, "_get_client") as client:
        result = RecallResult(id="fact-1", text="Meet on Tuesday.")
        client.return_value.recall.return_value.results = [result]
        output = RecallMemoryTool(memory=memory)._run(["group meeting", "weekly schedule"])
        assert output.count(result.text) == 1


@pytest.fixture
def storage() -> HindsightStorage:
    return HindsightStorage(bank_id="crew-test", hindsight_api_url="http://127.0.0.1:9")


@pytest.fixture
def memory(storage: HindsightStorage) -> HindsightMemory:
    return HindsightMemory(backend=storage)


def test_crew_saves_output_and_recalls_it_on_the_next_run(
    memory: HindsightMemory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    prompts: list[str] = []
    answer = "The study group meets on Tuesday."

    class OfflineLLM(BaseLLM):
        def call(self, messages: Any, **kwargs: Any) -> str:
            prompts.append(str(messages))
            return f"Final Answer: {answer}"

    def run_crew() -> None:
        _crew(memory, OfflineLLM(model="offline")).kickoff()

    client = MagicMock()
    recalled = MagicMock()
    recalled.id = "task-1"
    recalled.text = answer
    recalled.metadata = {"agent": "Tutor"}
    recalled.context = recalled.tags = recalled.type = recalled.occurred_start = recalled.document_id = None
    client.recall.side_effect = [MagicMock(results=[]), MagicMock(results=[recalled])]
    with patch.object(memory.backend, "_get_client", return_value=client):
        run_crew()
        assert client.retain.call_count == 1
        saved = client.retain.call_args.kwargs
        assert saved["bank_id"] == "crew-test"
        assert answer in saved["content"]
        assert saved["metadata"]["agent"] == "Tutor"
        run_crew()
    assert client.recall.call_count == client.retain.call_count == 2
    assert answer not in prompts[0]
    assert answer in prompts[-1]
    assert client.close.call_count == 5


def test_blank_bank_is_empty_only_for_its_own_not_found_response(memory: HindsightMemory) -> None:
    client = MagicMock()
    client.recall.side_effect = NotFoundException(status=404, body=json.dumps({"detail": "Bank 'crew-test' not found"}))
    with patch.object(memory.backend, "_get_client", return_value=client):
        assert memory.recall("first task") == []
        client.create_bank.assert_not_called()
        with pytest.raises(HindsightError):
            memory.backend.search("direct search")
        for body in ("not json", '{"detail":"route not found"}', json.dumps({"detail": "Bank 'other' not found"})):
            client.recall.side_effect = NotFoundException(status=404, body=body)
            with pytest.raises(HindsightError):
                memory.recall("bad route")
    assert client.close.call_count == 5


def test_private_or_scoped_requests_cannot_widen_to_the_bank(memory: HindsightMemory) -> None:
    with patch.object(memory.backend, "_get_client") as client:
        with pytest.raises(ValidationError):
            HindsightMemory(backend=memory.backend, root_scope="/child")
        with pytest.raises(ValidationError):
            memory.root_scope = "/child"
        with pytest.raises(ValidationError):
            HindsightMemory(backend=memory.backend, scope="/child")
        with pytest.raises(ValueError):
            memory.remember_many(["private"], private=True)
        with pytest.raises(ValueError):
            memory.remember("child", root_scope="/child")
        with pytest.raises(ValueError):
            memory.recall("secret", source="other")
        with pytest.raises(ValueError):
            memory.recall("secret", categories=["other"])
        with pytest.raises(ValueError):
            memory.recall("secret", include_private=True)
        with pytest.raises(ValueError):
            memory.reset(scope="/child")
        client.assert_not_called()


def test_memory_copies_do_not_serialize_the_connection(memory: HindsightMemory) -> None:
    clone = copy.deepcopy(memory)
    assert clone.backend is not memory.backend
    assert "storage" not in clone.model_dump()
    with patch.object(clone.backend, "reset") as reset:
        clone.reset_all()
        reset.assert_called_once_with()
    with patch.object(clone.backend, "_get_client") as client:
        client.return_value.recall.return_value.results = []
        assert clone.recall("schedule") == []
        client.return_value.close.assert_called_once_with()


def test_batch_returns_written_records_in_order(memory: HindsightMemory) -> None:
    with patch.object(memory.backend, "save") as save:
        assert memory.remember_many([]) == []
        records = memory.remember_many(
            ["first", "  ", "last"], agent_role="Tutor", metadata={"days": 2}, importance=0.0
        )
        assert [(r.content, r.metadata, r.importance) for r in records] == [
            ("first", {"days": 2}, 0.0),
            ("last", {"days": 2}, 0.0),
        ]
        assert save.call_args_list == [
            call("first", metadata={"days": 2}, agent="Tutor"),
            call("last", metadata={"days": 2}, agent="Tutor"),
        ]


def test_batch_propagates_the_first_write_error(memory: HindsightMemory) -> None:
    with patch.object(memory.backend, "save", side_effect=[None, HindsightError("offline")]) as save:
        with pytest.raises(HindsightError, match="offline"):
            memory.remember_many(["first", "second", "last"])
        assert [entry.args[0] for entry in save.call_args_list] == ["first", "second"]


def test_read_only_memory_does_not_write(storage: HindsightStorage) -> None:
    view = HindsightMemory(backend=storage, read_only=True)
    with patch.object(storage, "_get_client") as client:
        assert view.extract_memories("  ") == []
        assert view.remember("keep out") is None
        assert view.remember_many(["one", "two"]) == []
        assert view.recall("zero", limit=0) == []
        with pytest.raises(ValueError):
            view.reset_all()
        client.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        {"per_agent_banks": True},
        {"bank_resolver": lambda base, agent: f"{base}-other"},
        {"tags": ["team"]},
        {"recall_tags": ["team"]},
    ],
)
def test_reset_cannot_delete_a_shared_or_filtered_bank(options: dict[str, Any]) -> None:
    storage = HindsightStorage(bank_id="shared", **options)
    memory = HindsightMemory(backend=storage)
    with patch.object(storage, "_get_client") as client:
        with pytest.raises(ValueError):
            memory.reset_all()
        client.assert_not_called()


def test_native_records_keep_metadata_and_limit(memory: HindsightMemory) -> None:
    with patch.object(memory.backend, "save") as save:
        record = memory.remember("fact", metadata={"days": 2}, importance=0.0, agent_role="Tutor")
        assert isinstance(record, MemoryRecord)
        assert record.importance == 0.0
        save.assert_called_once_with("fact", metadata={"days": 2}, agent="Tutor")
    with patch.object(
        memory.backend,
        "search",
        return_value=[{"id": "fact-2", "context": "fact", "score": 0.9, "metadata": {"days": 2}}],
    ) as search:
        (match,) = memory.recall("query", limit=1)
        assert isinstance(match, MemoryMatch)
        assert match.record.content == "fact" and match.record.metadata["days"] == 2
        assert match.score == 0.9
        assert search.call_args.kwargs["limit"] == 1


def test_crewai_positional_options_keep_their_meaning(memory: HindsightMemory) -> None:
    with patch.object(memory.backend, "save") as save:
        memory.remember_many(["first"], None, None, {"chapter": 3}, 0.1, None, False, "Teacher")
        save.assert_called_once_with("first", metadata={"chapter": 3}, agent="Teacher")
        with pytest.raises(ValueError):
            memory.remember("private", None, None, None, None, None, True)
        save.assert_called_once()
    with patch.object(memory.backend, "search", return_value=[]) as search:
        memory.recall("query", None, None, 2, "shallow")
        assert search.call_args.kwargs["limit"] == 2
        with pytest.raises(ValueError):
            memory.recall("secret", "/other")
        search.assert_called_once()
