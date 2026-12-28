// Updated 2026-12-28 06:12 UTC by Codex Astra (LIN-656).
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HOOK_HARNESSES } from "../harness/hook-lifecycle";
import * as config from "./config";
import * as diag from "./diag";
import * as headers from "./header-command";
import * as locks from "./session-lock";
import { runHook } from "./hook";
import { runSessionStartHook } from "./session-start";

let root: string;
let sandbox: string;
let rawConfig: config.RawConfig;
let stdin: Record<string, unknown>;
const sessionId = "reused-session";
const grok = HOOK_HARNESSES["grok-build"];
const git = (...args: string[]) => execFileSync("git", ["-C", root, ...args]);
const grokEvent = (hookEventName: string, hook_event_name: string, extra = {}) => ({
  hookEventName,
  hook_event_name,
  sessionId,
  session_id: sessionId,
  cwd: root,
  workspaceRoot: root,
  ...extra,
});
const toolUse = () => grokEvent("post_tool_use", "PostToolUse", { toolName: "read_file" });
const promptClient = () => () => ({
  reflect: async () => "",
  listPages: async () => ({ items: [] }),
  searchPages: async () => [],
  recallObservations: async () => [],
  pagesSupported: false,
});

beforeEach(() => {
  sandbox = mkdtempSync(join(tmpdir(), "hs-scoped-tool-"));
  for (const name of ["TMPDIR", "TMP", "TEMP", "GROK_HOME"]) vi.stubEnv(name, sandbox);
  vi.stubEnv("HINDSIGHT_DIAG_FILE", join(sandbox, "diag.log"));
  root = join(sandbox, "ai-hub");
  execFileSync("git", ["init", "-q", root]);
  git("remote", "add", "origin", "https://github.com/example/ai-hub.git");
  git("symbolic-ref", "HEAD", "refs/heads/fix/LIN-494");
  rawConfig = {
    apiToken: "synthetic",
    autoSeed: false,
    autoUpdate: false,
    sessionsApi: false,
    autoInject: "scoped-recall",
    bankId: "shared",
    retainMetadata: { project: "ai-hub" },
    pageRefreshEveryTurns: 0,
  };
  vi.spyOn(config, "loadConfig").mockImplementation(() => config.resolveConfig(rawConfig));
  vi.spyOn(diag, "readHookEvent").mockImplementation(() => stdin);
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  rmSync(sandbox, { recursive: true, force: true });
});
const captured = async (run: () => Promise<void>): Promise<string> => {
  const write = vi.spyOn(process.stdout, "write").mockReturnValue(true);
  try {
    await run();
    return write.mock.calls.map((c) => String(c[0])).join("");
  } finally {
    write.mockRestore();
  }
};

describe("Scoped tool delivery", () => {
  function deferredEvidence(change: string) {
    const expiry: Record<string, string> = ["expiry", "historical"].includes(change)
      ? { valid_until: "2026-12-27" }
      : {};
    const evidence = (issue: string, text: string) => ({
      results: [{ id: "obs", type: "observation", text, source_fact_ids: ["123"], proof_count: 1 }],
      source_facts: {
        "123": {
          id: "123",
          type: "world",
          document_id: "chat:task",
          metadata: {
            project: "ai-hub",
            repository: "example/ai-hub",
            issue,
            decision_id: "A",
            decision_kind: "decision",
            valid_from: "2020-01-01",
            ...expiry,
          },
        },
      },
    });
    const initial = evidence("LIN-494", "Goldfish");
    if (change === "replacement") {
      const source = initial.source_facts["123"];
      const metadata = {
        ...source.metadata,
        decision_id: "B",
        supersedes: "A",
        valid_from: "2026-12-27",
      };
      Object.assign(initial.source_facts, { "124": { ...source, id: "124", metadata } });
      initial.results.push({
        ...initial.results[0],
        id: "new",
        text: "Successor",
        source_fact_ids: ["124"],
      });
    }
    return { initial, evidence };
  }

  const followUps: Record<string, string> = {
    same: "E agora?",
    other: "E agora?",
    "no-source": "E agora?",
    conflict: "Resuma a LIN-594",
    notice:
      '[T3 Code: the agent in T3 thread "agent" sent this message, not the user.]\n\nResuma a LIN-594',
  };

  it("blocks the old tool handoff while a different prompt waits for pages", async () => {
    rawConfig = {
      ...rawConfig,
      pageRefreshEveryTurns: 1,
    };
    const { initial } = deferredEvidence("same");
    let release!: () => void;
    const delay = new Promise<void>((resolve) => {
      release = resolve;
    });
    const listPages = vi.fn(async () => ({ items: [] }));
    const client = () => ({
      ...promptClient()(),
      bank: "shared",
      listPages,
      recallEvidence: async () => initial,
    });
    const ask = (prompt: string) => {
      stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt });
      return runHook(grok.prompt, client);
    };
    await captured(() => ask("Como devo delegar nesta tarefa?"));
    listPages.mockClear().mockImplementationOnce(async () => {
      await delay;
      return { items: [] };
    });
    const next = ask("Resuma a LIN-594");
    try {
      await vi.waitFor(() => expect(listPages).toHaveBeenCalledTimes(1));
      stdin = toolUse();
      expect(await captured(() => runHook(grok.prompt, client))).not.toContain("Goldfish");
    } finally {
      release();
      await captured(() => next);
    }
    stdin = toolUse();
    expect(await captured(() => runHook(grok.prompt, client))).not.toContain("Goldfish");
  });

  it("cancels a scoped tool handoff when a notice arrives during recall", async () => {
    const { initial } = deferredEvidence("same");
    let release!: () => void;
    const delay = new Promise<void>((resolve) => {
      release = resolve;
    });
    const recallEvidence = vi.fn(async () => {
      await delay;
      return initial;
    });
    const client = () => ({ ...promptClient()(), bank: "shared", recallEvidence });
    const ask = (prompt: string) => {
      stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt });
      return runHook(grok.prompt, client);
    };
    await captured(async () => {
      const previous = ask("Como devo delegar nesta tarefa?");
      try {
        await vi.waitFor(() => expect(recallEvidence).toHaveBeenCalledTimes(1));
        await ask(followUps.notice);
      } finally {
        release();
        await previous;
      }
    });
    expect(recallEvidence).toHaveBeenCalledTimes(1);
    stdin = toolUse();
    expect(await captured(() => runHook(grok.prompt, client))).not.toContain("Goldfish");
    await captured(() => ask("E agora?"));
    stdin = toolUse();
    expect(await captured(() => runHook(grok.prompt, client))).toContain("Goldfish");
  });

  it.each([
    "same",
    "other",
    "notice",
    "no-source",
    "conflict",
    "checkout",
    "disabled",
    "tags",
    "expiry",
    "replacement",
    "historical",
  ])("only delivers deferred memory for the current scope (%s)", async (change) => {
    const branch = (issue: string) => git("symbolic-ref", "HEAD", "refs/heads/fix/" + issue);
    const clock = vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-12-26T23:59:59Z"));
    rawConfig = {
      ...rawConfig,
      recallTags: ["branch:{branch}"],
      recallTagsMatch: "all_strict",
      recallOptions: change === "historical" ? { query_timestamp: "2026-12-25" } : {},
      pageRefreshEveryTurns: 0,
    };
    const { initial, evidence } = deferredEvidence(change);
    const recallEvidence = vi.fn(async () => initial);
    const client = vi.fn(() => ({ ...promptClient()(), bank: "shared", recallEvidence }));
    const run = () => captured(() => runHook(grok.prompt, client));
    const prompt = (text: string) =>
      grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt: text });
    stdin = prompt("Como devo delegar nesta tarefa?");
    await run();
    expect(recallEvidence).toHaveBeenCalledTimes(1);
    if (change === "disabled") rawConfig.disabled = true;
    if (change === "tags") branch("LIN-494-second");
    clock.mockReturnValue(Date.parse("2026-12-27T00:00:01Z"));
    if (["other", "no-source", "checkout"].includes(change)) branch("LIN-594");
    if (change === "other") recallEvidence.mockResolvedValue(evidence("LIN-594", "Local review"));
    if (followUps[change]) {
      stdin = prompt(followUps[change]);
      await run();
    }
    if (change === "notice") expect(recallEvidence).toHaveBeenCalledTimes(1);
    stdin = toolUse();
    const delivered = await run();
    expect(delivered.includes("Goldfish")).toBe(["same", "historical"].includes(change));
    expect(delivered.includes("Local review")).toBe(change === "other");
    expect(await run()).toBe("");
  });

  const question = (prompt = "Como devo delegar nesta tarefa?") =>
    grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt });
  const scripted = (recallEvidence = vi.fn(async () => deferredEvidence("same").initial)) => {
    const client = vi.fn(() => ({ ...promptClient()(), bank: "shared", recallEvidence }));
    const hook = (event: Record<string, unknown>, spec = grok.prompt) => {
      stdin = event;
      return captured(() => runHook(spec, client));
    };
    return { hook, client, recallEvidence };
  };

  it("keeps A's approved preamble and answer through a denied tool, notice and timeout in B", async () => {
    const b = join(sandbox, "other");
    execFileSync("git", ["init", "-q", b]);
    const inB = (event: Record<string, unknown>) => ({ ...event, cwd: b, workspaceRoot: b });
    Object.assign(rawConfig, { optInOnly: true, optInPaths: [root], sessionContext: ["page:one"] });
    stdin = grokEvent("session_start", "SessionStart", { source: "new" });
    await captured(() =>
      runSessionStartHook(grok.sessionStart, () => ({
        listPages: async () => ({ items: [] }),
        getPage: async () => ({ body: "CONTEXT_A" }),
        getMentalModel: async () => null,
        listDocumentIds: async () => new Set<string>(),
      }))
    );
    const { hook, client, recallEvidence } = scripted();
    await hook(question());
    expect(await hook(inB(toolUse()))).toBe("");
    expect(await hook(inB(question(followUps.notice)))).toBe("");
    expect(await hook(inB(question()))).toBe("");
    expect(client).toHaveBeenCalledTimes(1);
    rawConfig.optInPaths = [root, b];
    rawConfig.pageRefreshEveryTurns = 1;
    client.mockReturnValueOnce({
      ...promptClient()(),
      bank: "shared",
      recallEvidence,
      listPages: async () => {
        throw new Error("timeout");
      },
    });
    expect(await hook(inB(question()))).not.toMatch(/Goldfish|CONTEXT_A/);
    expect(await hook(inB(toolUse()))).not.toMatch(/Goldfish|CONTEXT_A/);
    const delivered = await hook(toolUse());
    expect(delivered).toContain("CONTEXT_A");
    expect(delivered).toContain("Goldfish");
    expect(await hook(toolUse())).toBe("");
  });

  it.each([false, true])(
    "keeps another branch's handoff without recallTags (prompt %s)",
    async (ask) => {
      const { hook, recallEvidence } = scripted();
      await hook(question());
      git("symbolic-ref", "HEAD", "refs/heads/fix/LIN-594");
      if (ask) {
        recallEvidence.mockResolvedValueOnce(
          deferredEvidence("other").evidence("LIN-594", "Local review")
        );
        await hook(question());
      }
      const inB = await hook(toolUse());
      expect(inB).not.toContain("Goldfish");
      expect(inB.includes("Local review")).toBe(ask);
      git("symbolic-ref", "HEAD", "refs/heads/fix/LIN-494");
      expect(await hook(toolUse())).toContain("Goldfish");
      expect(await hook(toolUse())).toBe("");
    }
  );

  it.each(["branch", "permission"])(
    "checks the %s again after resolving tool credentials and before claiming a batch",
    async (change) => {
      rawConfig.apiHeadersCommand = { tenant: "synthetic" };
      const provider = vi.fn(async () => ({ tenant: "one" }));
      vi.spyOn(headers, "commandHeaders").mockReturnValue(provider);
      const { hook } = scripted();
      await hook(question());
      provider.mockImplementationOnce(async () => {
        if (change === "branch") git("symbolic-ref", "HEAD", "refs/heads/fix/LIN-594");
        else rawConfig.disabled = true;
        return { tenant: "one" };
      });
      expect(await hook(toolUse())).toBe("");
      rawConfig.disabled = false;
      git("symbolic-ref", "HEAD", "refs/heads/fix/LIN-494");
      expect(await hook(toolUse())).toContain("Goldfish");
      expect(await hook(toolUse())).toBe("");
    }
  );

  it.each(["notice", "conflict", "valid"])(
    "keeps prompt order through credential delays (%s)",
    async (change) => {
      rawConfig.apiHeadersCommand = { tenant: "synthetic" };
      const provider = vi.fn(async () => ({ tenant: "one" }));
      vi.spyOn(headers, "commandHeaders").mockReturnValue(provider);
      const { hook, client, recallEvidence } = scripted();
      if (change !== "notice") {
        await hook(question(followUps.conflict)); // establish the root without a delivery
        expect(await hook(toolUse())).not.toContain("Goldfish");
      }

      let release!: () => void;
      const waiting = new Promise<void>((resolve) => {
        release = resolve;
      });
      provider.mockClear().mockImplementationOnce(async () => {
        await waiting;
        return { tenant: "one" };
      });
      const ask = (prompt?: string) => {
        stdin = question(prompt);
        return runHook(grok.prompt, client);
      };
      await captured(async () => {
        const previous = ask(change === "conflict" ? followUps.conflict : undefined);
        try {
          await vi.waitFor(() => expect(provider).toHaveBeenCalledTimes(1));
          await ask(change === "notice" ? followUps.notice : undefined);
        } finally {
          release();
          await previous;
        }
      });
      const result = await hook(toolUse());
      if (change === "notice") {
        expect(result).not.toContain("Goldfish");
        expect(recallEvidence).not.toHaveBeenCalled();
        await hook(question());
        expect(await hook(toolUse())).toContain("Goldfish");
      } else {
        expect(result).toContain("Goldfish");
        expect(recallEvidence).toHaveBeenCalledTimes(1);
      }
      expect(await hook(toolUse())).toBe("");
    }
  );

  it("a notice cancels both the first producer and a prompt queued for the session root", async () => {
    rawConfig.apiHeadersCommand = { tenant: "synthetic" };
    const lock = vi.spyOn(locks, "sessionLock");
    let release!: () => void;
    const waiting = new Promise<void>((resolve) => {
      release = resolve;
    });
    const provider = vi
      .fn(async () => ({ tenant: "one" }))
      .mockImplementationOnce(async () => {
        await waiting;
        return { tenant: "one" };
      });
    vi.spyOn(headers, "commandHeaders").mockReturnValue(provider);
    const { hook, client, recallEvidence } = scripted();
    const ask = (prompt?: string) => {
      stdin = question(prompt);
      return runHook(grok.prompt, client);
    };
    await captured(async () => {
      const pending = [ask()];
      try {
        await vi.waitFor(() => expect(provider).toHaveBeenCalledTimes(1));
        pending.push(ask("E agora?"));
        await vi.waitFor(() => expect(lock).toHaveBeenCalledTimes(2));
        await ask(followUps.notice);
      } finally {
        release();
        await Promise.all(pending);
      }
    });
    expect(await hook(toolUse())).not.toContain("Goldfish");
    expect(recallEvidence).not.toHaveBeenCalled();
    await hook(question());
    expect(await hook(toolUse())).toContain("Goldfish");
    expect(await hook(toolUse())).toBe("");
  });

  it("invalidates a conflicting prompt before waiting for credentials", async () => {
    rawConfig.apiHeadersCommand = { tenant: "synthetic" };
    const provider = vi.fn(async () => ({ tenant: "one" }));
    vi.spyOn(headers, "commandHeaders").mockReturnValue(provider);
    const { hook, recallEvidence } = scripted();
    await hook(question());
    provider.mockRejectedValueOnce(new Error("timeout"));
    await hook(question(followUps.conflict));
    expect(recallEvidence).toHaveBeenCalledTimes(1);
    expect(await hook(toolUse())).not.toContain("Goldfish");
    await hook(question());
    expect(await hook(toolUse())).toContain("Goldfish");
  });

  it("cancels a direct Codex answer when a host notice arrives during retrieval", async () => {
    const { initial } = deferredEvidence("same");
    let unblock!: () => void;
    const delay = new Promise<void>((resolve) => {
      unblock = resolve;
    });
    const recallEvidence = vi.fn(async () => {
      await delay;
      return initial;
    });
    const client = () => ({ ...promptClient()(), bank: "shared", recallEvidence });
    const ask = (event: Record<string, unknown>) => {
      stdin = event;
      return runHook(HOOK_HARNESSES.codex.prompt, client);
    };
    const output = await captured(async () => {
      const pending = ask(question());
      try {
        await vi.waitFor(() => expect(recallEvidence).toHaveBeenCalledTimes(1));
        await ask(question(followUps.notice));
      } finally {
        unblock();
        await pending;
      }
    });
    expect(recallEvidence).toHaveBeenCalledTimes(1);
    expect(output).not.toContain("Goldfish");
    expect(await captured(() => ask(question()))).toContain("Goldfish");
  });

  it("invalidates a notice locally without running a credential command or recalling", async () => {
    rawConfig.apiHeadersCommand = { tenant: "synthetic" };
    const provider = vi.fn(async () => ({ tenant: "one" }));
    vi.spyOn(headers, "commandHeaders").mockReturnValue(provider);
    const { hook, recallEvidence } = scripted();
    await hook(question());
    expect(provider).toHaveBeenCalledTimes(1);
    expect(await hook(question(followUps.notice))).toBe("");
    expect(provider).toHaveBeenCalledTimes(1);
    expect(recallEvidence).toHaveBeenCalledTimes(1);
    expect(await hook(toolUse())).not.toContain("Goldfish");
    await hook(question());
    expect(await hook(toolUse())).toContain("Goldfish");
  });

  it("does not give the original scoped block to a different result of the same credential command", async () => {
    rawConfig.apiHeadersCommand = { tenant: "synthetic" };
    const provider = vi.fn(async () => ({ tenant: "one" }));
    vi.spyOn(headers, "commandHeaders").mockReturnValue(provider);
    const { hook } = scripted();
    await hook(question());
    provider.mockResolvedValueOnce({ tenant: "two" });
    expect(await hook(toolUse())).toBe("");
    expect(await hook(toolUse())).toContain("Goldfish");
    expect(provider).toHaveBeenCalledTimes(3);
  });

  it("does not revive a pending decision when compaction reuses the same turn number", async () => {
    const { hook, recallEvidence } = scripted();
    await hook(question());
    stdin = grokEvent("session_start", "SessionStart", { source: "compact" });
    await captured(() =>
      runSessionStartHook(grok.sessionStart, () => ({
        listPages: async () => ({ items: [] }),
        getPage: async () => null,
        getMentalModel: async () => null,
        listDocumentIds: async () => new Set<string>(),
      }))
    );
    recallEvidence.mockResolvedValueOnce(deferredEvidence("same").evidence("LIN-494", "Current"));
    await hook(question());
    const output = await hook(toolUse());
    expect(output).toContain("Current");
    expect(output).not.toContain("Goldfish");
  });

  it.each(["codex", "grok-build"] as const)(
    "rechecks opt-in after retrieval for %s",
    async (harness) => {
      const { hook, recallEvidence } = scripted(
        vi.fn(async () => {
          rawConfig.optInOnly = true;
          rawConfig.optInPaths = [];
          return deferredEvidence("same").initial;
        })
      );
      const answer = await hook(question(), HOOK_HARNESSES[harness].prompt);
      expect(recallEvidence).toHaveBeenCalledTimes(1);
      expect(answer).not.toContain("Goldfish");
      rawConfig.optInOnly = false;
      expect(await hook(toolUse())).not.toContain("Goldfish");
    }
  );
});
