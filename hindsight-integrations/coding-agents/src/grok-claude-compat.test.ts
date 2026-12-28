/**
 * Grok Build runs the hooks in ~/.claude/settings.json as well as its own, so on a machine wired
 * for both hosts every Grok event reaches Claude Code's entry points too. These drive the real
 * lifecycle declarations with Grok's envelope and assert which ones do any work.
 */
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { runHook } from "./core/hook";
import { runRetainHook } from "./core/retain-hook";
import { runSessionStartHook } from "./core/session-start";
import { pendingContextFile } from "./core/session-cache";
import type { RawConfig } from "./core/config";
import { HOOK_HARNESSES } from "./harness/hook-lifecycle";

let stdin = "";
vi.mock("node:fs", async (importOriginal) => {
  const actual = await importOriginal<typeof import("node:fs")>();
  return {
    ...actual,
    readFileSync: (target: unknown, ...rest: unknown[]) =>
      target === 0 ? stdin : (actual.readFileSync as (...a: unknown[]) => unknown)(target, ...rest),
  };
});

let rawConfig: RawConfig = {};
vi.mock("./core/config", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./core/config")>();
  return {
    ...actual,
    loadConfig: () => actual.resolveConfig({ apiToken: "test-key", ...rawConfig }),
  };
});

let root: string;
let sessionId: string;

/** Grok 1.0.41's envelope: its camelCase fields plus Claude-named aliases. */
const grokEvent = (hookEventName: string, hook_event_name: string, extra = {}) =>
  JSON.stringify({
    hookEventName,
    hook_event_name,
    sessionId,
    session_id: sessionId,
    cwd: root,
    workspaceRoot: `${root}/`,
    permissionMode: "auto",
    ...extra,
  });

const promptClient = () =>
  vi.fn(() => ({
    reflect: async () => "",
    listPages: async () => ({ items: [] }),
    searchPages: async () => [],
    recallObservations: async () => [],
    pagesSupported: false,
  }));

const quietly = async (run: () => Promise<void>) => {
  const write = vi.spyOn(process.stdout, "write").mockReturnValue(true);
  try {
    await run();
  } finally {
    write.mockRestore();
  }
};

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "hs-grok-compat-"));
  execFileSync("git", ["init", "-q", root]);
  sessionId = `sess-grok-${basename(root)}`;
  rawConfig = { autoSeed: false, autoUpdate: false };
  vi.stubEnv("HINDSIGHT_DIAG_FILE", join(root, "diag.log"));
});

afterEach(() => {
  vi.unstubAllEnvs();
  rmSync(root, { recursive: true, force: true });
});

describe("Claude Code hooks run by Grok", () => {
  it("the prompt hook recalls under Claude Code", async () => {
    const makeClient = promptClient();
    stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt: "which parser?" });
    await quietly(() => runHook(HOOK_HARNESSES["claude-code"].prompt, makeClient as never));
    expect(makeClient).toHaveBeenCalled();
  });

  it("the prompt hook stays silent when Grok's hook runner started it", async () => {
    vi.stubEnv("GROK_HOOK_EVENT", "user_prompt_submit");
    const makeClient = promptClient();
    stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt: "which parser?" });
    await quietly(() => runHook(HOOK_HARNESSES["claude-code"].prompt, makeClient as never));
    expect(makeClient).not.toHaveBeenCalled();
  });

  it("the session-start hook stays silent when Grok's hook runner started it", async () => {
    vi.stubEnv("GROK_HOOK_EVENT", "session_start");
    const makeClient = vi.fn();
    stdin = grokEvent("session_start", "SessionStart", { source: "new" });
    await quietly(() =>
      runSessionStartHook(HOOK_HARNESSES["claude-code"].sessionStart, makeClient)
    );
    expect(makeClient).not.toHaveBeenCalled();
  });

  it("the stop hook stays silent when Grok's hook runner started it", async () => {
    vi.stubEnv("GROK_HOOK_EVENT", "stop");
    const makeClient = vi.fn();
    stdin = grokEvent("stop", "Stop", { reason: "end_turn", transcript_path: join(root, "t") });
    await runRetainHook(HOOK_HARNESSES["claude-code"].retain, makeClient);
    expect(makeClient).not.toHaveBeenCalled();
  });

  it("leave Grok's own prompt hook running", async () => {
    vi.stubEnv("GROK_HOOK_EVENT", "user_prompt_submit");
    const makeClient = promptClient();
    stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt: "which parser?" });
    await quietly(() => runHook(HOOK_HARNESSES["grok-build"].prompt, makeClient as never));
    expect(makeClient).toHaveBeenCalled();
  });
});

/** Everything a hook wrote to stdout. */
const captured = async (run: () => Promise<void>): Promise<string> => {
  const write = vi.spyOn(process.stdout, "write").mockReturnValue(true);
  try {
    await run();
    return write.mock.calls.map((c) => String(c[0])).join("");
  } finally {
    write.mockRestore();
  }
};

// Grok hands the model `additionalContext` from tool hooks only: SessionStart is observe-only and
// UserPromptSubmit can only block, so context emitted there never reached the model (#5467).
describe("Grok Build context delivery", () => {
  const grok = HOOK_HARNESSES["grok-build"];
  const toolUse = () => grokEvent("post_tool_use", "PostToolUse", { toolName: "read_file" });

  it("delivers SessionStart and prompt context once, on the next PostToolUse", async () => {
    vi.stubEnv("GROK_HOOK_EVENT", "session_start");
    stdin = grokEvent("session_start", "SessionStart", { source: "new" });
    const started = await captured(() =>
      runSessionStartHook(grok.sessionStart, () => ({
        listPages: async () => ({ items: [] }),
        listDocumentIds: async () => new Set<string>(),
      }))
    );
    expect(started).not.toContain("additionalContext");

    vi.stubEnv("GROK_HOOK_EVENT", "user_prompt_submit");
    stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt: "which parser?" });
    const prompted = await captured(() => runHook(grok.prompt, promptClient() as never));
    expect(prompted).not.toContain("additionalContext");

    vi.stubEnv("GROK_HOOK_EVENT", "post_tool_use");
    stdin = toolUse();
    const delivered = JSON.parse(
      await captured(() => runHook(grok.prompt, promptClient() as never))
    );
    expect(delivered.hookSpecificOutput.hookEventName).toBe("PostToolUse");
    const context: string = delivered.hookSpecificOutput.additionalContext;
    // Both stashed blocks arrive: the session preamble and the prompt's roster refresh.
    expect(context).toContain("<hindsight_pages>");
    expect(context).toContain("<hindsight_page_refresh>");

    // Delivered once: the next tool call has nothing to hand over, and never builds a client.
    stdin = toolUse();
    const makeClient = promptClient();
    expect(await captured(() => runHook(grok.prompt, makeClient as never))).toBe("");
    expect(makeClient).not.toHaveBeenCalled();
  });

  it("installs the prompt entry on PostToolUse; other hosts still emit on the prompt", async () => {
    expect(grok.additionalHooks).toEqual([
      { event: "PostToolUse", entry: "grok-hook.js", timeout: 30 },
    ]);
    stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt: "which parser?" });
    // A memory to inject: Claude Code's turn 1 carries no page refresh of its own (#7222).
    const client = vi.fn(() => ({ ...promptClient()(), reflect: async () => "REFLECT_ANSWER" }));
    const out = await captured(() =>
      runHook(HOOK_HARNESSES["claude-code"].prompt, client as never)
    );
    expect(JSON.parse(out).hookSpecificOutput.additionalContext).toContain("REFLECT_ANSWER");
  });
});

describe("Grok deferred context isolation", () => {
  const grok = HOOK_HARNESSES["grok-build"];
  const marker = "SYNTHETIC_CONTEXT_A";
  let other: string;

  beforeEach(() => {
    other = mkdtempSync(join(tmpdir(), "hs-grok-other-"));
    execFileSync("git", ["init", "-q", other]);
    vi.stubEnv("TMPDIR", root);
    vi.stubEnv("TMP", root);
    vi.stubEnv("TEMP", root);
    rawConfig = { ...rawConfig, optInOnly: true, optInPaths: [root], autoInject: "reflect" };
  });

  afterEach(() => rmSync(other, { recursive: true, force: true }));

  const prompt = async (cwd = root, timeout = false) => {
    stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", {
      cwd,
      workspaceRoot: cwd,
      prompt: "which parser?",
    });
    const client = {
      ...promptClient()(),
      reflect: async () => (timeout ? Promise.reject(new Error("timeout")) : marker),
      listPages: async () =>
        timeout ? Promise.reject(new Error("timeout")) : { items: [{ id: "p1", name: "PAGE_A" }] },
    };
    return captured(() => runHook(grok.prompt, () => client));
  };

  const tool = async (cwd = root, workspaceRoot = cwd) => {
    stdin = grokEvent("post_tool_use", "PostToolUse", { cwd, workspaceRoot });
    const makeClient = vi.fn();
    const result = await captured(() => runHook(grok.prompt, makeClient));
    expect(makeClient).not.toHaveBeenCalled();
    return result;
  };

  it.each(["UserPromptSubmit", "SessionStart"])("keeps %s for the opted-in repo", async (event) => {
    if (event === "SessionStart") {
      rawConfig.sessionContext = ["page:p1"];
      stdin = grokEvent("session_start", "SessionStart");
      await captured(() =>
        runSessionStartHook(grok.sessionStart, () => ({
          listPages: async () => ({ items: [] }),
          getPage: async () => ({ body: marker }),
          getMentalModel: async () => null,
          listDocumentIds: async () => new Set<string>(),
        }))
      );
    } else {
      await prompt();
    }
    expect(await tool(other)).toBe("");
    expect(await tool()).toContain(marker);
    expect(await tool()).toBe("");
  });

  it("does not reuse a shared bank's other roster on timeout", async () => {
    rawConfig = {
      ...rawConfig,
      bankId: "shared",
      optInPaths: [root, other],
      pageRefreshEveryTurns: 1,
    };
    await prompt();
    await prompt(other, true);
    const result = await tool(other);
    expect(result).not.toContain(marker);
    expect(result).not.toContain("1 Hindsight page covers");
    expect(result).not.toContain("1 page covers");
    expect(result).toContain("<hindsight_page_refresh>");
    expect(await tool()).toContain(marker);
  });

  it("requires both the live repository and workspace to match", async () => {
    rawConfig = { ...rawConfig, bankId: "shared", optInOnly: false };
    await prompt();
    expect(await tool(other)).toBe("");
    expect(await tool(other, root)).toBe("");
    expect(await tool(root, other)).toBe("");
    expect(await tool()).toContain(marker);
  });

  it.each([
    { disabled: true },
    { autoInject: "none" as const },
    { optInPaths: [] },
    { banks: { shared: { disabled: true } } },
    { banks: { shared: { bank: "renamed" } } },
    { apiToken: "synthetic-other" },
    { apiHeaders: { authorization: "synthetic-other" } },
    { apiHeadersCommand: { authorization: "synthetic-other" } },
    { apiUrl: "https://other.invalid" },
  ])("rechecks policy and destination before claiming %j", async (change) => {
    const original = { ...rawConfig, bankId: "shared" };
    rawConfig = original;
    await prompt();
    rawConfig = { ...original, ...change };
    expect(await tool()).toBe("");
    rawConfig = original;
    expect(await tool()).toContain(marker);
    expect(await tool()).toBe("");
  });

  it("keeps global configuration working in a subdirectory without exposing credentials", async () => {
    rawConfig = {
      ...rawConfig,
      optInOnly: false,
      apiToken: "synthetic-private",
      apiHeaders: { x: "synthetic-header" },
    };
    await prompt();
    const dir = join(tmpdir(), "hindsight-grok-build");
    const files = readdirSync(dir).filter((name) => name.endsWith(".pending"));
    expect(files.length).toBeGreaterThan(0);
    for (const name of files) {
      expect(name + readFileSync(join(dir, name), "utf8")).not.toMatch(
        /synthetic-private|synthetic-header/
      );
    }
    expect(readFileSync(join(root, "diag.log"), "utf8")).not.toMatch(
      /synthetic-private|synthetic-header/
    );
    const sub = join(root, "src");
    mkdirSync(sub);
    expect(await tool(sub, root + "/")).toContain(marker);
  });

  it("supports an explicit global bank outside Git and honors a later Git requirement", async () => {
    rmSync(join(other, ".git"), { recursive: true });
    rawConfig = { ...rawConfig, optInOnly: false, bankId: "global", requireGitRepo: false };
    await prompt(other);
    rawConfig.requireGitRepo = true;
    expect(await tool(other)).toBe("");
    rawConfig.requireGitRepo = false;
    expect(await tool(other)).toContain(marker);
  });

  it("ignores an unscoped legacy file", async () => {
    const legacy = pendingContextFile(grok.prompt.harness, sessionId);
    mkdirSync(join(tmpdir(), "hindsight-grok-build"), { recursive: true });
    writeFileSync(legacy, marker);
    expect(await tool()).toBe("");
  });

  it("a later refresh does not extend the five-minute lifetime of the first answer", async () => {
    rawConfig.pageRefreshEveryTurns = 1;
    await prompt();
    vi.useFakeTimers({ toFake: ["Date"] });
    try {
      vi.setSystemTime(Date.now() + 4 * 60_000);
      await prompt();
      vi.setSystemTime(Date.now() + 2 * 60_000);
      const result = await tool();
      expect(result).not.toContain(marker);
      expect(result).toContain("<hindsight_page_refresh>");
      expect(await tool()).toBe("");
    } finally {
      vi.useRealTimers();
    }
  });
});
