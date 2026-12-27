---
title: "Guide: Add CrewAI Persistent Memory with Hindsight"
authors: [benfrank241]
date: 2026-05-04T15:00:00Z
tags: [how-to, crewai, multi-agent, memory]
description: "Add CrewAI persistent memory with Hindsight using HindsightCrew, HindsightMemory, and HindsightStorage so repeated crew runs build on earlier work."
image: /img/guides/guide-crewai-memory-with-hindsight.png
hide_table_of_contents: true
---

Updated 2026-12-27 00:59 UTC by Codex Astra (LIN-663).

![Guide: Add CrewAI Persistent Memory with Hindsight](/img/guides/guide-crewai-memory-with-hindsight.png)

To add **CrewAI persistent memory with Hindsight**, wrap `HindsightStorage` in `HindsightMemory` and pass it to `HindsightCrew`. Reuse the bank across runs and create fresh agents for every new crew.

This is especially useful for research, planning, and operational crews that repeat the same job over time. Hindsight preserves facts, entities, and relationships from earlier runs, so later runs can build on what the crew already learned.

If you want the underlying reference open while you work, keep [the CrewAI integration docs](https://hindsight.ai/oss/docs/integrations/crewai), [the docs home](https://hindsight.ai/oss/docs), [the quickstart guide](https://hindsight.ai/oss/docs/quickstart), [Hindsight's recall API](https://hindsight.ai/oss/docs/api/recall), and [Hindsight's retain API](https://hindsight.ai/oss/docs/api/retain) nearby.

<!-- truncate -->

> **Quick answer**
>
> 1. Install the CrewAI integration or plugin.
> 2. Point it at Hindsight Cloud or a local Hindsight API.
> 3. Wire memory into your CrewAI runtime with a stable bank ID.
> 4. Store one preference or project fact, then start a fresh run.
> 5. Confirm that recall brings the earlier context back automatically.

## Why this setup works

Before a task, `HindsightMemory.recall()` searches the bank. After a task, `remember_many()` sends the output to Hindsight for extraction and storage.

## Prerequisites

- CrewAI installed and a crew you can run end to end
- Python and `hindsight-crewai` installed
- A clear memory plan, one shared crew bank or isolated per agent banks

## Step 1: Install the integration

Use a fresh Python environment for CrewAI. A self-hosted Hindsight server runs in its own environment and communicates with the adapter over HTTP. From the repository root, install the adapter in the CrewAI environment.

```bash
python -m pip install ./hindsight-integrations/crewai
```

## Step 2: Connect CrewAI to Hindsight

> ✨ **Recommended:** [Hindsight Cloud](https://ui.hindsight.ai) — free tier, no self-hosting required.

```python
from hindsight_crewai import configure

configure(
    hindsight_api_url="https://api.hindsight.ai",
    api_key="hsk_...",  # or set HINDSIGHT_API_KEY env var
    budget="mid",
    max_tokens=4096,
)
```

If you're self-hosting Hindsight locally instead, swap the API URL for `http://localhost:8888` and drop the `api_key`.

## Step 3: Wire memory into your runtime

```python
from crewai import Agent, Task
from hindsight_crewai import HindsightCrew, HindsightMemory, HindsightStorage

researcher = Agent(role="Researcher", goal="Find information", backstory="Research assistant")
crew = HindsightCrew(
    agents=[researcher],
    tasks=[Task(description="Research AI trends", expected_output="Report", agent=researcher)],
    memory=HindsightMemory(
        backend=HindsightStorage(bank_id="my-crew")
    ),
)

crew.kickoff()
```

If you want explicit reasoning over memory, add `HindsightReflectTool` to the agents that need it. That is useful when a crew should synthesize memory before planning a new step.

## Step 4: Choose the right bank strategy

Start with one shared crew bank if agents collaborate on the same deliverable. Turn on `per_agent_banks=True` when each role should retain its own narrower memory, for example when a researcher and a writer should not mix every retained detail. Shared memory is better for coordination, isolated memory is better for specialization.

## Step 5: Verify that memory is working

1. Run a crew once and have it produce an output that contains a memorable fact or decision.
2. Kick off the same crew again with a related task.
3. Check that the crew recalls the earlier output or preference without being reminded manually.
4. If you enabled per agent banks, inspect behavior carefully because automatic task start search still queries the base bank by default.

If the second run can answer with details from the first run, your setup is working. If it cannot, turn on debug logging, check the configured bank ID, and confirm that the retain call actually completed.

## Common mistakes

- Expecting per agent search isolation without creating separate storage instances when CrewAI does not pass the agent into `search()`
- Using a bank mission that is too vague to guide memory extraction well
- Testing a second run with a different bank ID and assuming recall is broken

## FAQ

### Can each CrewAI agent have its own bank?

Use separate crews with fixed banks for full isolation. `per_agent_banks=True` routes writes by role, while automatic recall still reads the base bank.

### What does CrewAI store automatically?

`HindsightMemory` passes task output to `HindsightStorage.save()` for retention and later recall.

### When should I add the reflect tool?

Use it when an agent needs a synthesized view of memory rather than a raw recall result.

## Next Steps

- Start with [Hindsight Cloud](https://hindsight.ai) if you want a hosted memory backend
- Read [the full Hindsight docs](https://hindsight.ai/oss/docs)
- Follow [the quickstart guide](https://hindsight.ai/oss/docs/quickstart)
- Review [Hindsight's recall API](https://hindsight.ai/oss/docs/api/recall)
- Review [Hindsight's retain API](https://hindsight.ai/oss/docs/api/retain)
- Compare a related workflow in [team shared memory for AI coding agents](https://hindsight.ai/oss/blog/team-shared-memory-ai-coding-agents)
