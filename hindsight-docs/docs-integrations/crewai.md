---
sidebar_position: 5
title: "CrewAI Persistent Memory with Hindsight | Integration Guide"
description: "Add long-term memory to your CrewAI agent crews. Hindsight provides fact extraction, entity tracking, and temporal awareness — persisted automatically across all crew runs."
---

# CrewAI

Persistent memory for AI agent crews via [CrewAI](https://github.com/crewAIInc/crewAI). Give your crews long-term memory with fact extraction, entity tracking, and temporal awareness.

[View Changelog →](/changelog/integrations/crewai)

## Features

- **Crew memory** - Connect `HindsightMemory` to `HindsightCrew(memory=...)`
- **Automatic Memory Flow** - CrewAI automatically stores task outputs and retrieves relevant memories
- **Per-Agent Banks** - Route task outputs to a bank for each agent
- **Reflect Tool** - Agents can explicitly reason over memories with disposition-aware synthesis
- **Simple Configuration** - Configure once, use everywhere

## Installation

Use a fresh Python environment for CrewAI. A self-hosted Hindsight server runs in its own environment and communicates with the adapter over HTTP. From the repository root, install the adapter in the CrewAI environment.

```bash
python -m pip install ./hindsight-integrations/crewai
```

## Quick Start

Updated 2026-12-27 01:03 UTC by Codex Astra (LIN-663).

This version uses CrewAI 1.15.55 without the optional ChromaDB extra. When upgrading,
use `HindsightCrew` in place of `Crew` and replace
`external_memory=ExternalMemory(storage=storage)` with
`memory=HindsightMemory(backend=storage)`. Existing `HindsightStorage` calls still
accept text. CrewAI's vector storage protocol receives embeddings, while Hindsight
needs the original query. The adapter therefore connects at the text-level
`MemoryScope` API and lets Hindsight extract facts and compute embeddings.

Use `HindsightCrew` for crews that use Hindsight tools or memory. It rejects
tool caching on the crew and its agents. CrewAI's cache key omits the bank, so
a cached call can return another bank's answer or skip a write. A plain
`Crew(cache=True)` bypasses these checks. Create a fresh agent for each crew.
CrewAI reuses an agent's executor, which can keep writing to the previous
bank even when the new bank is read-only. Reuse the storage to share a bank.

For `kickoff_for_each()`, attach the adapter to the **crew**. CrewAI copies
agents through serialized settings that omit the bank connection. A copied
agent with its own adapter stops before the task because its scope is unbound.
Use a separate crew per bank when processing isolated batches. `HindsightCrew`
disables checkpoints because native restore can bind a default provider to
a serialized scope. To resume, rebuild the crew with the intended bank.

Each adapter targets a bank. Use separate banks for isolated data. CrewAI scope,
category and private filters are rejected to prevent access outside the requested
subset. `HindsightMemory.reset()` clears a whole bank, so it rejects read-only,
tag-filtered, per-agent and custom-routed configurations. Use Hindsight directly
for individual record management. Serialized settings omit the storage and
credentials.

With per-agent banks or a custom resolver, automatic task saves pass the agent
role. Explicit writes must supply `agent_role`. CrewAI's built-in save tool does
not identify the agent, so those writes are rejected. For tool-driven saves,
give each agent its own fixed bank. With Hindsight client 1.4.1 or newer,
`recall_tags_match="exact"` and no tags select only untagged memories.

:::tip Recommended: Hindsight Cloud
[Sign up free](https://ui.hindsight.ai) and grab an API key — no self-hosting required.
:::

```python
from hindsight_crewai import configure, HindsightCrew, HindsightMemory, HindsightStorage
from crewai import Agent, Task

configure(
    hindsight_api_url="https://api.hindsight.ai",
    api_key="hsk_...",  # or set HINDSIGHT_API_KEY env var
)

researcher = Agent(role="Researcher", goal="Find information", backstory="Research assistant")
crew = HindsightCrew(
    agents=[researcher],
    tasks=[Task(description="Research AI trends", expected_output="Report", agent=researcher)],
    memory=HindsightMemory(backend=HindsightStorage(bank_id="my-crew")),
)

crew.kickoff()
```

That's it. CrewAI will automatically:
- **Query memories** at the start of each task
- **Store task outputs** to Hindsight after each task completes

Memories persist across crew runs, so your crew learns over time.

### Self-hosting (local development)

If you're running Hindsight locally with `./scripts/dev/start-api.sh`, swap the URL:

```python
configure(hindsight_api_url="http://localhost:8888")
```

See the [installation guide](/developer/installation) for self-hosting setup.

## How It Works

`HindsightMemory` translates CrewAI text operations into these `HindsightStorage` calls.

| HindsightStorage | Hindsight | What happens |
|--------|-----------|--------------|
| `save(value, metadata, agent)` | `retain(bank_id, content, ...)` | Task output is stored. Hindsight extracts facts, entities, and relationships from the raw text. |
| `search(query, limit)` | `recall(bank_id, query, ...)` | CrewAI constructs a query from the task description. Hindsight runs semantic search, BM25, graph traversal, and reranking. |
| `reset()` | `delete_bank(bank_id)` | Wipes the bank and optionally recreates it with its original mission. |

`HindsightMemory.recall()` queries the bank before a task. `remember_many()` retains task outputs after completion.

## Configuration Options

```python
from hindsight_crewai import configure

configure(
    hindsight_api_url="https://api.hindsight.ai",  # Hindsight Cloud (default)
    api_key="your-api-key",                     # Or set HINDSIGHT_API_KEY env var
    budget="mid",                               # Recall budget: "low", "mid", "high"
    max_tokens=4096,                            # Max tokens for recall results
    tags=["env:prod"],                          # Tags for stored memories
    recall_tags=["scope:global"],               # Tags to filter recall
    recall_tags_match="any",                    # Tag match: any/all/any_strict/all_strict/exact
    verbose=True,                               # Enable logging
)
```

### Per-Storage Overrides

Constructor arguments override global configuration:

```python
storage = HindsightStorage(
    bank_id="my-crew",
    budget="high",
    max_tokens=8192,
    tags=["team:alpha"],
)
```

## Bank Missions

Set a mission to guide how Hindsight processes and organizes memories:

```python
storage = HindsightStorage(
    bank_id="my-crew",
    mission="Track software architecture decisions, technical debt, and team preferences.",
)
```

## Per-Agent Memory Banks

Route each agent's writes to its own bank:

```python
storage = HindsightStorage(
    bank_id="my-crew",
    per_agent_banks=True,
    # Researcher -> "my-crew-researcher"
    # Writer     -> "my-crew-writer"
)
```

Or use a custom bank resolver for full control:

```python
storage = HindsightStorage(
    bank_id="my-crew",
    bank_resolver=lambda base, agent: f"{base}-{agent.lower()}" if agent else base,
)
```

:::info
Automatic recall still uses the shared base bank because CrewAI provides no agent role on reads. For isolated reads and writes, use one fixed bank per crew.
:::

## Reflect Tool

Hindsight also supports reflection. To give agents access to Hindsight's `reflect` (disposition-aware memory synthesis), add it as a tool:

```python
from hindsight_crewai import HindsightReflectTool

reflect_tool = HindsightReflectTool(
    bank_id="my-crew",
    budget="mid",
    reflect_context="You are helping a software team track decisions.",
)

agent = Agent(
    role="Analyst",
    goal="Analyze project history",
    backstory="...",
    tools=[reflect_tool],
)
```

When the agent calls this tool, it gets a synthesized, contextual answer based on all relevant memories rather than raw fact snippets.

## Full Example

A research crew that remembers findings across runs:

```python
from hindsight_crewai import configure, HindsightCrew, HindsightMemory, HindsightStorage, HindsightReflectTool
from crewai import Agent, Task

configure(
    hindsight_api_url="https://api.hindsight.ai",
    api_key="hsk_...",
)

storage = HindsightStorage(
    bank_id="research-crew",
    mission="Track technology research findings and comparisons.",
)

reflect_tool = HindsightReflectTool(bank_id="research-crew", budget="mid")

researcher = Agent(
    role="Researcher",
    goal="Research topics, building on prior knowledge.",
    backstory="Before starting, use hindsight_reflect to check what you already know.",
    tools=[reflect_tool],
)

writer = Agent(
    role="Writer",
    goal="Write summaries incorporating prior findings.",
    backstory="Use hindsight_reflect to recall prior research.",
    tools=[reflect_tool],
)

crew = HindsightCrew(
    agents=[researcher, writer],
    tasks=[
        Task(description="Research the benefits of Rust", expected_output="Analysis", agent=researcher),
        Task(description="Write an executive summary", expected_output="Summary", agent=writer),
    ],
    memory=HindsightMemory(backend=storage),
)

# Run 1: researches Rust, stores findings
crew.kickoff()

# Run 2: recalls Rust research when comparing with Go
crew.tasks[0].description = "Compare Rust with Go"
crew.kickoff()
```

## API Reference

### Configuration

| Function | Description |
|----------|-------------|
| `configure(...)` | Set global connection and default settings |
| `get_config()` | Get current configuration |
| `reset_config()` | Reset configuration to None |

### Storage

| Parameter | Default | Description |
|-----------|---------|-------------|
| `bank_id` | required | Hindsight memory bank ID |
| `hindsight_api_url` | from config | Override API URL |
| `api_key` | from config | Override API key |
| `budget` | `"mid"` | Recall budget (low/mid/high) |
| `max_tokens` | `4096` | Max tokens for recall results |
| `tags` | `None` | Tags applied when storing |
| `recall_tags` | `None` | Tags to filter when searching |
| `recall_tags_match` | `"any"` | Tag matching mode |
| `per_agent_banks` | `False` | Route writes by agent role |
| `bank_resolver` | `None` | Custom `(bank_id, agent) -> bank_id` |
| `mission` | `None` | Bank mission for memory organization |
| `verbose` | `False` | Enable verbose logging |

### Reflect Tool

| Parameter | Default | Description |
|-----------|---------|-------------|
| `bank_id` | required | Hindsight memory bank ID |
| `budget` | `"mid"` | Reflect budget (low/mid/high) |
| `reflect_context` | `None` | Additional context for reasoning |
| `hindsight_api_url` | from config | Override API URL |
| `api_key` | from config | Override API key |

## Requirements

- Python >= 3.10
- crewai >= 1.15.55, < 1.16
- A running Hindsight API server
