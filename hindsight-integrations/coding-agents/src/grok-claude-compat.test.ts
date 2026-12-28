/**
 * Grok Build runs the hooks in ~/.claude/settings.json as well as its own, so on a machine wired
 * for both hosts every Grok event reaches Claude Code's entry points too. These drive the real
 * lifecycle declarations with Grok's envelope and assert which ones do any work.
 */
import { execFileSync } from "node:child_process";
import {
  existsSync,
  symlinkSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, join, parse, sep } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ClientOpts } from "./core/hindsight";
import { runHook } from "./core/hook";
import { runRetainHook } from "./core/retain-hook";
import { runSessionStartHook } from "./core/session-start";
import { pendingContextFile } from "./core/session-cache";
import { hookStorage, takeToolContext } from "./core/tool-context";
import { resolveConfig, type RawConfig } from "./core/config";
import { HOOK_HARNESSES } from "./harness/hook-lifecycle";

let stdin = "";
let beforeWrite: (() => void) | undefined;
const readHeaders = vi.fn<() => Promise<Record<string, string>>>();
vi.mock("./core/header-command", () => ({
  commandHeaders: (commands: Record<string, string>) =>
    Object.keys(commands).length ? readHeaders : undefined,
}));
vi.mock("node:fs", async (importOriginal) => {
  const actual = await importOriginal<typeof import("node:fs")>();
  return {
    ...actual,
    writeFileSync: (...args: Parameters<typeof actual.writeFileSync>) => {
      const pause = beforeWrite;
      beforeWrite = undefined;
      pause?.();
      actual.writeFileSync(...args);
    },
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
    readHeaders.mockReset().mockResolvedValue({});
    other = mkdtempSync(join(tmpdir(), "hs-grok-other-"));
    execFileSync("git", ["init", "-q", other]);
    vi.stubEnv("TMPDIR", root);
    vi.stubEnv("TMP", root);
    vi.stubEnv("TEMP", root);
    rawConfig = { ...rawConfig, optInOnly: true, optInPaths: [root], autoInject: "reflect" };
  });

  afterEach(() => rmSync(other, { recursive: true, force: true }));

  const prompt = async (cwd = root, timeout = false, workspaceRoot: string | null = cwd) => {
    stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", {
      cwd,
      workspaceRoot: workspaceRoot ?? undefined,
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

  const tool = async (cwd = root, workspaceRoot: string | null = cwd) => {
    stdin = grokEvent("post_tool_use", "PostToolUse", {
      cwd,
      workspaceRoot: workspaceRoot ?? undefined,
    });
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

  const rootFiles = () => {
    const dir = join(tmpdir(), "hindsight-grok-build");
    return existsSync(dir) ? readdirSync(dir).filter((name) => name.endsWith(".root")) : [];
  };

  const promptBank = async (cwd: string, label: string, workspaceRoot = cwd) => {
    stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", {
      cwd,
      workspaceRoot,
      prompt: "which parser?",
    });
    await captured(() =>
      runHook(grok.prompt, ({ bank }) => ({
        ...promptClient()(),
        reflect: async () => label + bank,
      }))
    );
  };

  it.each([true, false])(
    "a first tool cannot choose a later prompt's bank (denied=%s)",
    async (denied) => {
      rmSync(join(root, ".git"), { recursive: true });
      rawConfig.requireGitRepo = false;
      rawConfig.optInOnly = denied;
      rawConfig.apiHeadersCommand = { tenant: "synthetic" };
      readHeaders.mockResolvedValue({ tenant: "A" });
      expect(await tool(other)).toBe("");
      if (denied) expect(readHeaders).not.toHaveBeenCalled();
      expect(rootFiles()).toEqual([]);
      await promptBank(root, "MARKER_");
      const recorded = rootFiles();
      expect(recorded).toContain(sessionId + ".root");
      const result = await tool();
      expect(rootFiles()).toEqual(recorded);
      expect(result).toContain("MARKER_coding-agent::" + basename(root));
      expect(await tool()).toBe("");
    }
  );

  it.each(["prompt", "start"])(
    "a denied %s cannot pin the next workspace's bank",
    async (source) => {
      rmSync(join(root, ".git"), { recursive: true });
      rawConfig.requireGitRepo = false;
      rawConfig.apiHeadersCommand = { tenant: "synthetic" };
      readHeaders.mockResolvedValue({ tenant: "A" });
      if (source === "prompt") await prompt(other);
      else {
        stdin = grokEvent("session_start", "SessionStart", { cwd: other, workspaceRoot: other });
        const makeClient = vi.fn();
        await captured(() => runSessionStartHook(grok.sessionStart, makeClient));
        expect(makeClient).not.toHaveBeenCalled();
      }
      expect(readHeaders).not.toHaveBeenCalled();
      expect(rootFiles()).toEqual([]);
      await promptBank(root, "APPROVED_");
      expect(await tool()).toContain("APPROVED_coding-agent::" + basename(root));
    }
  );

  it.each([false, true])(
    "delivers within a plain workspace but rejects spoofed siblings (shared=%s)",
    async (shared) => {
      rmSync(join(root, ".git"), { recursive: true });
      rmSync(join(other, ".git"), { recursive: true });
      rawConfig = {
        ...rawConfig,
        requireGitRepo: false,
        optInOnly: false,
        bankId: shared ? "global" : undefined,
      };
      const a = join(root, "plain");
      const b = join(root, "plain-other");
      const child = join(a, "src");
      mkdirSync(child, { recursive: true });
      mkdirSync(b);
      symlinkSync(other, join(a, "outside"), "junction");
      await promptBank(a, "A_");
      expect(await tool(b, a)).toBe("");
      expect(await tool(other, a)).toBe("");
      expect(await tool(join(a, "outside"), a)).toBe("");
      await promptBank(b, "B_");
      expect(await tool(a, b)).toBe("");
      expect(await tool(child, a)).toContain(shared ? "A_global" : "A_coding-agent::plain");
      expect(await tool(a)).toBe("");
      expect(await tool(b)).toContain(shared ? "B_global" : "B_coding-agent::plain-other");
      expect(await tool(b)).toBe("");
    }
  );

  const plainSiblings = () => {
    rmSync(join(root, ".git"), { recursive: true });
    const a = join(root, "a");
    const b = join(root, "b");
    mkdirSync(a);
    mkdirSync(b);
    rawConfig.optInPaths = [a, other];
    rawConfig.apiHeadersCommand = { tenant: "synthetic" };
    readHeaders.mockResolvedValue({ tenant: "A" });
    return { a, b };
  };

  it.each([true, false])(
    "a plain sibling cannot use Claude's approval (inherited=%s)",
    async (inherited) => {
      const { a, b } = plainSiblings();
      vi.stubEnv("CLAUDE_PROJECT_DIR", inherited ? other : undefined);
      await prompt(a, false, root);
      expect(readHeaders).toHaveBeenCalledTimes(1);
      expect.soft(await tool(b, root)).toBe("");
      expect.soft(readHeaders).toHaveBeenCalledTimes(1);
      expect(await tool(a, root)).toContain(marker);
      expect(await tool(a, root)).toBe("");
    }
  );

  it.each(["optInPaths", "mapPathToBank", "requireGitRepo"])(
    "Claude's root cannot satisfy %s for a producer",
    async (gate) => {
      const { b } = plainSiblings();
      vi.stubEnv("CLAUDE_PROJECT_DIR", other);
      if (gate === "mapPathToBank") {
        rawConfig.optInPaths = [];
        rawConfig.mapPathToBank = { [other]: "outside" };
      }
      if (gate === "requireGitRepo") {
        rawConfig.optInOnly = false;
        rawConfig.requireGitRepo = true;
        rawConfig.resolveWorktrees = false;
      }
      await prompt(b, false, root);
      expect.soft(readHeaders).not.toHaveBeenCalled();
      expect(rootFiles()).toEqual([]);
    }
  );

  it("keeps Claude's checkout out of the bank, page project, tags and path overrides", async () => {
    const { a } = plainSiblings();
    vi.stubEnv("CLAUDE_PROJECT_DIR", other);
    execFileSync(
      "git",
      ["config", "remote.origin.url", "https://example.invalid/team/outside.git"],
      { cwd: other }
    );
    rawConfig.bankIdTemplate = "bank::{gitProject}::{gitOwner}::{gitRepoFullName}";
    rawConfig.recallTags = ["project:{gitProject}", "owner:{gitOwner}", "repo:{repoUrl}"];
    rawConfig.paths = { [other]: { apiToken: "wrong-tenant" } };
    const client = vi.fn((_opts: ClientOpts) => ({
      listPages: async () => ({ items: [] }),
      listDocumentIds: async () => new Set<string>(),
    }));
    stdin = grokEvent("session_start", "SessionStart", { cwd: a });
    await captured(() => runSessionStartHook(grok.sessionStart, client));
    expect.soft(client.mock.calls[0]?.[0]).toMatchObject({
      bank: "bank::a::unknown::unknown",
      project: "a",
      apiToken: "test-key",
      recallTags: ["project:a", "owner:unknown", "repo:unknown"],
    });
    expect(process.env.CLAUDE_PROJECT_DIR).toBe(other);
    vi.stubEnv("CLAUDE_PROJECT_DIR", undefined);
    expect(await tool(a, root)).toContain("<hindsight_pages>");
  });

  it("isolates deferred mapping without changing Claude's exported root fallback", async () => {
    const { a } = plainSiblings();
    vi.stubEnv("CLAUDE_PROJECT_DIR", other);
    rawConfig.mapPathToBank = { [other]: "claude-bank" };
    await promptBank(a, "GROK_", root);
    expect.soft(await tool(a, root)).toContain("GROK_coding-agent::a");
    const cfg = resolveConfig({ apiToken: "test-key", ...rawConfig });
    const claude = await hookStorage(
      { harness: "claude-code", defer: false },
      {},
      { cfg, cwd: a, sessionId }
    );
    expect(claude?.client.bank).toBe("claude-bank");
  });

  it("keeps approval and mapping from a real linked checkout", async () => {
    vi.stubEnv("CLAUDE_PROJECT_DIR", root);
    const linked = join(root, "linked");
    execFileSync(
      "git",
      [
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-qm",
        "seed",
        "--allow-empty",
      ],
      { cwd: other }
    );
    execFileSync("git", ["worktree", "add", "-q", "--detach", linked], { cwd: other });
    rawConfig.optInPaths = [other];
    rawConfig.requireGitRepo = true;
    rawConfig.mapPathToBank = { [other]: "linked-bank" };
    await promptBank(linked, "REAL_");
    expect(await tool(linked)).toContain("REAL_linked-bank");
    expect(await tool(linked)).toBe("");
  });

  const unicodeSiblings = () => {
    const a = join(root, "café");
    const b = a.normalize("NFD");
    mkdirSync(a);
    mkdirSync(b);
    rawConfig = { ...rawConfig, bankId: "A", apiHeadersCommand: { tenant: "synthetic" } };
    readHeaders.mockResolvedValue({ tenant: "A" });
    return { a, b };
  };

  it.runIf(process.platform === "linux").each([true, false])(
    "only the exact opt-in grants access inside one workspace (Git=%s)",
    async (git) => {
      if (!git) rmSync(join(root, ".git"), { recursive: true });
      const { a, b } = unicodeSiblings();
      rawConfig.optInPaths = [a];
      await promptBank(a, "ONLY_", root);
      expect.soft(await tool(b, root)).toBe("");
      expect.soft(await tool(a, root)).toContain("ONLY_A");
      expect.soft(readHeaders).toHaveBeenCalledTimes(2);
      sessionId += "-reverse";
      rawConfig.optInPaths = [b];
      await promptBank(b, "OTHER_", root);
      expect.soft(await tool(a, root)).toBe("");
      expect(await tool(b, root)).toContain("OTHER_A");
    }
  );

  it.runIf(process.platform === "linux")(
    "an unlisted Unicode sibling cannot pin the root",
    async () => {
      const { a, b } = unicodeSiblings();
      rawConfig.optInPaths = [a];
      await prompt(b, false, root);
      expect(rootFiles()).toEqual([]);
      expect(readHeaders).not.toHaveBeenCalled();
    }
  );

  it.runIf(process.platform === "linux").each(["optInOnly", "requireGitRepo"] as const)(
    "a bank mapping cannot satisfy %s for a Unicode sibling",
    async (gate) => {
      rmSync(join(root, ".git"), { recursive: true });
      const { a, b } = unicodeSiblings();
      rawConfig.optInOnly = gate === "optInOnly";
      rawConfig.optInPaths = [];
      rawConfig.requireGitRepo = gate === "requireGitRepo";
      rawConfig.mapPathToBank = { [a]: "mapped" };
      await promptBank(a, "ONLY_", root);
      expect.soft(await tool(b, root)).toBe("");
      expect.soft(readHeaders).toHaveBeenCalledTimes(1);
      expect(await tool(a, root)).toContain("ONLY_mapped");
    }
  );

  it.runIf(process.platform === "linux")(
    "keeps each Unicode sibling's mapping and overrides",
    async () => {
      const { a, b } = unicodeSiblings();
      rawConfig.mapPathToBank = { [b]: "B", [a]: "A" };
      rawConfig.paths = { [a]: { disabled: true } };
      await promptBank(b, "OTHER_", root);
      expect.soft(await tool(a, root)).toBe("");
      expect.soft(await tool(b, root)).toContain("OTHER_B");
      rawConfig.paths = {};
      await promptBank(a, "ONLY_", root);
      expect.soft(await tool(b, root)).toBe("");
      expect(await tool(a, root)).toContain("ONLY_A");
    }
  );

  it.runIf(process.platform === "linux").each([false, true])(
    "distinct NFC and NFD directories cannot consume each other's context (Git=%s)",
    async (git) => {
      rmSync(join(root, ".git"), { recursive: true });
      rawConfig.bankId = "global";
      const a = join(root, "caf\u00e9");
      const b = join(root, "cafe\u0301");
      for (const dir of [a, b]) {
        mkdirSync(dir);
        if (git) mkdirSync(join(dir, ".git"));
      }
      await promptBank(a, "A_");
      expect.soft(await tool(b, a)).toBe("");
      await promptBank(b, "B_");
      expect.soft(await tool(a, b)).toBe("");
      expect.soft(await tool(a)).toContain("A_global");
      expect.soft(await tool(b)).toContain("B_global");
      expect(await tool(a)).toBe("");
      expect(await tool(b)).toBe("");
    }
  );

  it.runIf(process.platform === "linux").each([false, true])(
    "revalidates the recorded session root after a link redirects it to an NFD sibling (Git=%s)",
    async (git) => {
      rmSync(join(root, ".git"), { recursive: true });
      rawConfig.bankId = "global";
      const workspace = join(root, "caf\u00e9");
      const sibling = join(root, "cafe\u0301");
      const start = join(workspace, "start");
      mkdirSync(start, { recursive: true });
      mkdirSync(sibling);
      if (git) mkdirSync(join(workspace, ".git"));
      await prompt(start, false, workspace);
      rmSync(start, { recursive: true });
      symlinkSync(sibling, start, "dir");
      expect.soft(await tool(workspace)).toBe("");
      rmSync(start);
      mkdirSync(start);
      expect(await tool(workspace)).toContain(marker);
    }
  );

  it.each([false, true])(
    "requires real directories before auth and delivery (Git=%s)",
    async (git) => {
      if (!git) rmSync(join(root, ".git"), { recursive: true });
      rawConfig.bankId = "global";
      rawConfig.apiHeadersCommand = { tenant: "synthetic" };
      readHeaders.mockResolvedValue({ tenant: "A" });
      const file = join(root, "file");
      writeFileSync(file, "fixture");
      for (const invalid of [file, join(root, "missing")]) {
        await prompt(root, false, invalid);
        await prompt(invalid, false, root);
      }
      expect.soft(readHeaders).not.toHaveBeenCalled();
      const start = join(root, "start");
      mkdirSync(start);
      await prompt(start, false, root);
      rmSync(start, { recursive: true });
      expect(await tool(root)).toBe("");
      writeFileSync(start, "fixture");
      expect.soft(await tool(root)).toBe("");
      rmSync(start);
      mkdirSync(start);
      expect(await tool(root)).toContain(marker);
    }
  );

  it("accepts volume roots, directory links and children starting with two dots", async () => {
    rmSync(join(root, ".git"), { recursive: true });
    const child = join(root, "..cache");
    const alias = join(root, "alias");
    mkdirSync(child);
    symlinkSync(child, alias, "junction");
    const volume = parse(root).root;
    await prompt(root, false, volume);
    expect(await tool(child, volume)).toContain(marker);
    await prompt(child, false, alias);
    expect(await tool(alias, child)).toContain(marker);
  });

  const aliasFixture = () => {
    const good = join(root, "good");
    const off = join(root, "off");
    const alias = join(good, "alias");
    mkdirSync(good);
    mkdirSync(off);
    symlinkSync(off, alias, "junction");
    rawConfig = { ...rawConfig, bankId: "A", apiHeadersCommand: { tenant: "synthetic" } };
    readHeaders.mockResolvedValue({ tenant: "allowed" });
    return { good, off, alias };
  };

  it.each([false, true])(
    "a link cannot bypass a disabled or remapped target (Git=%s)",
    async (git) => {
      if (!git) rmSync(join(root, ".git"), { recursive: true });
      const { good, off, alias } = aliasFixture();
      await promptBank(good, "MARK-", root);
      rawConfig.paths = { [off]: { disabled: true } };
      expect.soft(await tool(alias, root)).toBe("");
      rawConfig.paths = {};
      rawConfig.mapPathToBank = { [off]: "B" };
      expect.soft(await tool(alias, root)).toBe("");
      await prompt(alias, true, root);
      expect.soft(readHeaders).toHaveBeenCalledTimes(1);
      expect.soft(await tool(good, root)).toContain("MARK-A");
      expect(await tool(good, root)).toBe("");
      await promptBank(off, "MARK-", root);
      expect(await tool(alias, root)).toBe("");
      expect(await tool(off, root)).toContain("MARK-B");
    }
  );

  it.each([
    { apiToken: "synthetic-other" },
    { apiHeadersCommand: { tenant: "other-command" } },
    { recallTags: ["private"], recallTagsMatch: "all_strict" as const },
    { autoInject: "none" as const },
  ])("checks the target's effective scope before fetching credentials %j", async (override) => {
    const { good, off, alias } = aliasFixture();
    rawConfig.paths = { [off]: override };
    const makeClient = vi.fn();
    stdin = grokEvent("session_start", "SessionStart", { cwd: alias });
    await captured(() => runSessionStartHook(grok.sessionStart, makeClient));
    expect.soft(makeClient).not.toHaveBeenCalled();
    expect.soft(rootFiles()).toEqual([]);
    await prompt(good, false, root);
    expect.soft(await tool(alias, root)).toBe("");
    expect.soft(readHeaders).toHaveBeenCalledTimes(1);
    expect(await tool(good, root)).toContain(marker);
  });

  it("checks the resolved recall tags even when both paths use the same template", async () => {
    const { alias } = aliasFixture();
    rawConfig.recallTags = ["project:{project}"];
    await prompt(alias, false, root);
    expect(readHeaders).not.toHaveBeenCalled();
    expect(rootFiles()).toEqual([]);
  });

  it("keeps a logical opt-out and resolves credentials once for an allowed alias", async () => {
    const { good, off, alias } = aliasFixture();
    rawConfig.paths = { [alias]: { disabled: true } };
    await prompt(off, false, root);
    expect(await tool(alias, root)).toBe("");
    expect(readHeaders).toHaveBeenCalledTimes(1);
    rawConfig.paths = {};
    readHeaders.mockRejectedValueOnce(new Error("synthetic timeout"));
    expect(await tool(alias, root)).toBe("");
    expect(await tool(alias, root)).toContain(marker);
    expect(readHeaders).toHaveBeenCalledTimes(3);
    expect(await tool(good, root)).toBe("");
  });

  it.runIf(process.platform === "linux").each([false, true])(
    "keeps the exact trailing space in the session root (sibling exists=%s)",
    async (sibling) => {
      const plain = join(root, "project");
      const spaced = plain + " ";
      mkdirSync(spaced);
      if (sibling) mkdirSync(plain);
      rawConfig.resolveWorktrees = false;
      rawConfig.bankIdTemplate = "test::{gitProject}:end";
      await promptBank(spaced, "MARK-", root);
      expect(await tool(spaced, root)).toContain("MARK-test::project :end");
      expect(await tool(spaced, root)).toBe("");
    }
  );

  it.runIf(process.platform === "linux")("resolves links before parent components", async () => {
    rmSync(join(root, ".git"), { recursive: true });
    rmSync(join(other, ".git"), { recursive: true });
    rawConfig.bankId = "global";
    const outside = join(other, "target");
    mkdirSync(outside);
    const link = join(root, "link");
    symlinkSync(outside, link, "dir");
    await prompt();
    expect.soft(await tool(link + sep + "..", root)).toBe("");
    expect(await tool()).toContain(marker);
  });

  it.each([true, false])("preserves a session started in a subdirectory (Git=%s)", async (git) => {
    if (!git) rmSync(join(root, ".git"), { recursive: true });
    rawConfig.requireGitRepo = false;
    rawConfig.resolveWorktrees = false;
    const start = join(root, "start");
    const child = join(start, "child");
    mkdirSync(child, { recursive: true });
    await promptBank(start, "START_", root);
    expect(await tool(child, root)).toContain("START_coding-agent::start");
    expect(await tool(start, root)).toBe("");
  });

  it.each(["profile", "backend"])(
    "separates daemon %s on the same port, in both directions",
    async (change) => {
      rawConfig = {
        ...rawConfig,
        serverMode: "daemon",
        apiPort: 9595,
        bankId: "shared",
        daemonProfile: "alpha",
      };
      const original = rawConfig;
      const alternate: RawConfig =
        change === "profile"
          ? { ...original, banks: { shared: { daemonProfile: "beta" } } }
          : { ...original, serverMode: "self-hosted", apiUrl: "http://127.0.0.1:9595" };
      await promptBank(root, "ALPHA_");
      rawConfig = alternate;
      expect(await tool()).toBe("");
      await promptBank(root, "BETA_");
      rawConfig = original;
      const first = await tool();
      expect(first).toContain("ALPHA_shared");
      expect(first).not.toContain("BETA_shared");
      expect(await tool()).toBe("");
      rawConfig = alternate;
      expect(await tool()).toContain("BETA_shared");
      expect(await tool()).toBe("");
    }
  );

  it("does not reuse a daemon profile's cached roster on timeout", async () => {
    rawConfig = {
      ...rawConfig,
      serverMode: "daemon",
      daemonProfile: "alpha",
      pageRefreshEveryTurns: 1,
    };
    await prompt();
    rawConfig.daemonProfile = "beta";
    await prompt(root, true);
    const beta = await tool();
    expect(beta).toContain("<hindsight_page_refresh>");
    expect(beta).not.toMatch(/SYNTHETIC_CONTEXT_A|1 (Hindsight )?page covers/);
    rawConfig.daemonProfile = "alpha";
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
    { recallTags: ["B"], recallTagsMatch: "all_strict" as const },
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

  it("isolates a rotated header and the timeout fallback even when the command is unchanged", async () => {
    rawConfig.apiHeadersCommand = { tenant: "synthetic" };
    rawConfig.pageRefreshEveryTurns = 1;
    readHeaders.mockResolvedValue({ tenant: "A" });
    await prompt();
    readHeaders.mockResolvedValue({ tenant: "B" });
    await prompt(root, true);
    const result = await tool();
    expect(result).toContain("<hindsight_page_refresh>");
    expect(result).not.toMatch(/SYNTHETIC_CONTEXT_A|1 (Hindsight )?page covers/);
    readHeaders.mockResolvedValue({ tenant: "A" });
    expect(await tool()).toContain(marker);
    expect(await tool()).toBe("");
    expect(readHeaders).toHaveBeenCalledTimes(5);
  });

  it.each(["prompt", "start"])(
    "pins one header snapshot for %s and rejects unresolved credentials",
    async (event) => {
      rawConfig.apiHeadersCommand = { tenant: "synthetic" };
      readHeaders.mockResolvedValueOnce({ tenant: "A" }).mockResolvedValue({ tenant: "B" });
      const client = vi.fn((_opts: ClientOpts) => ({
        ...promptClient()(),
        reflect: async () => marker,
        listDocumentIds: async () => new Set<string>(),
      }));
      if (event === "prompt") {
        stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt: "which parser?" });
        await captured(() => runHook(grok.prompt, client));
      } else {
        stdin = grokEvent("session_start", "SessionStart");
        await captured(() => runSessionStartHook(grok.sessionStart, client));
      }
      const [[opts]] = client.mock.calls;
      for (const refresh of [false, true]) {
        expect({ ...opts.headers, ...(await opts.headersProvider?.(refresh)) }).toMatchObject({
          tenant: "A",
        });
      }
      expect(readHeaders).toHaveBeenCalledTimes(1);
      expect(await tool(other)).toBe("");
      expect(readHeaders).toHaveBeenCalledTimes(1);
      expect(await tool()).toBe("");
      readHeaders.mockResolvedValue({});
      expect(await tool()).toBe("");
      readHeaders.mockResolvedValue({ tenant: "A" });
      expect(await tool()).toContain(event === "prompt" ? marker : "<hindsight_pages>");
    }
  );

  it.each([true, false])(
    "isolates linked worktrees with a shared workspace field present=%s",
    async (present) => {
      const admin = join(root, ".git", "worktrees", "linked");
      mkdirSync(admin, { recursive: true });
      writeFileSync(join(admin, "commondir"), "../..");
      rmSync(join(other, ".git"), { recursive: true });
      writeFileSync(join(other, ".git"), "gitdir: " + admin);
      rawConfig.bankId = "shared";
      const workspace = present ? root : null;
      await prompt(root, false, workspace);
      expect(await tool(other, workspace)).toBe("");
      await prompt(other, true, workspace);
      const fallback = await tool(other, workspace);
      expect(fallback).toContain("<hindsight_page_refresh>");
      expect(fallback).not.toMatch(/SYNTHETIC_CONTEXT_A|1 (Hindsight )?page covers/);
      expect(await tool(root, workspace)).toContain(marker);
    }
  );

  it("binds resolved tag placeholders, match mode and groups before using the cache", async () => {
    rawConfig.recallTags = ["team:{user}"];
    rawConfig.recallTagsMatch = "all_strict";
    vi.stubEnv("HINDSIGHT_USER_ID", "A");
    await prompt();
    vi.stubEnv("HINDSIGHT_USER_ID", "B");
    expect(await tool()).toBe("");
    await prompt(root, true);
    expect(await tool()).not.toMatch(/1 (Hindsight )?page covers/);
    vi.stubEnv("HINDSIGHT_USER_ID", "A");
    rawConfig.recallTagsMatch = "any";
    expect(await tool()).toBe("");
    await prompt();
    rawConfig.recallTagGroups = [["team:A", "team:B"]];
    expect(await tool()).toBe("");
    rawConfig.recallTagsMatch = "all_strict";
    expect(await tool()).toContain(marker);
  });

  it.each([{ cwd: undefined }, { sessionId: undefined }, { workspaceRoot: "relative" }])(
    "requires a known origin before resolving credentials %j",
    async (change) => {
      rawConfig.apiHeadersCommand = { tenant: "synthetic" };
      readHeaders.mockResolvedValue({ tenant: "A" });
      const makeClient = vi.fn();
      stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", {
        prompt: "which parser?",
        ...change,
      });
      await captured(() => runHook(grok.prompt, makeClient));
      stdin = grokEvent("session_start", "SessionStart", change);
      await captured(() => runSessionStartHook(grok.sessionStart, makeClient));
      expect(makeClient).not.toHaveBeenCalled();
      expect(readHeaders).not.toHaveBeenCalled();
    }
  );

  it("fails closed before any client call when credentials are incomplete", async () => {
    rawConfig.apiHeadersCommand = { tenant: "synthetic", scope: "synthetic" };
    readHeaders.mockResolvedValue({ tenant: "A" });
    const makeClient = vi.fn();
    stdin = grokEvent("user_prompt_submit", "UserPromptSubmit", { prompt: "which parser?" });
    await captured(() => runHook(grok.prompt, makeClient));
    expect(makeClient).not.toHaveBeenCalled();
    readHeaders.mockRejectedValue(new Error("synthetic failure"));
    expect(await tool()).toBe("");
    rawConfig.disabled = true;
    expect(await tool()).toBe("");
    expect(readHeaders).toHaveBeenCalledTimes(2);
  });

  it.each([299999, 300000])("expires each unique block at five minutes (%i ms)", async (age) => {
    vi.useFakeTimers({ toFake: ["Date"] });
    try {
      const harness = grok.prompt.harness;
      const cfg = resolveConfig({ apiToken: "test-key", ...rawConfig });
      const target = { cfg, cwd: root, sessionId };
      const store = await hookStorage({ harness, defer: true }, {}, target);
      const at = Date.now();
      store!.deliver(marker);
      vi.setSystemTime(at + 1000);
      store!.deliver(marker);
      store!.deliver("LATER");
      vi.setSystemTime(at + age);
      const outputs = await Promise.all(
        Array.from({ length: 4 }, () => takeToolContext(harness, {}, target))
      );
      expect(outputs.filter(Boolean)).toEqual([age < 300000 ? marker + "\n\nLATER" : "LATER"]);
    } finally {
      vi.useRealTimers();
    }
  });

  it.each([
    { childFirst: false, resolveWorktrees: false },
    { childFirst: true, resolveWorktrees: false },
    { childFirst: true, resolveWorktrees: true },
  ])(
    "elects one root before concurrent producers choose a bank %j",
    async ({ childFirst, resolveWorktrees }) => {
      const start = join(root, "start");
      const child = join(start, "child");
      mkdirSync(child, { recursive: true });
      const [first, second] = childFirst ? [child, start] : [start, child];
      const harness = grok.prompt.harness;
      const cfg = resolveConfig({
        ...rawConfig,
        apiToken: "test-key",
        resolveWorktrees,
        apiHeadersCommand: { tenant: "synthetic" },
      });
      readHeaders.mockResolvedValue({ tenant: "A" });
      const produce = (cwd: string, sessionStart: boolean) =>
        hookStorage(
          { harness, defer: true, sessionStart },
          { workspaceRoot: root },
          { cfg, cwd, sessionId }
        );
      const stores = await Promise.all([produce(first, true), produce(second, false)]);
      expect(readHeaders).toHaveBeenCalledTimes(2);
      const bank = "coding-agent::" + basename(resolveWorktrees ? root : first);
      for (const store of stores) {
        expect.soft(store?.destination.sessionRoot).toBe(first);
        expect.soft(store?.client.bank).toBe(bank);
      }
      stores[0]!.deliver("FIRST");
      stores[1]!.deliver("SECOND");
      const consume = () =>
        takeToolContext(harness, { workspaceRoot: root }, { cfg, cwd: second, sessionId });
      expect((await consume())?.split("\n\n").sort()).toEqual(["FIRST", "SECOND"]);
      expect(await consume()).toBeFalsy();
    }
  );

  it("leaves the first root open after a disabled bank or failed credentials", async () => {
    const denied = join(root, "denied");
    const approved = join(root, "approved");
    mkdirSync(denied);
    mkdirSync(approved);
    rawConfig.resolveWorktrees = false;
    rawConfig.banks = { "coding-agent::denied": { disabled: true } };
    rawConfig.apiHeadersCommand = { tenant: "synthetic" };
    await prompt(denied, false, root);
    expect(readHeaders).not.toHaveBeenCalled();
    expect(rootFiles()).toEqual([]);
    rawConfig.banks = {};
    readHeaders.mockRejectedValueOnce(new Error("timeout")).mockResolvedValue({ tenant: "A" });
    await prompt(denied, false, root);
    expect(rootFiles()).toEqual([]);
    await promptBank(approved, "OK_", root);
    expect(await tool(approved, root)).toContain("OK_coding-agent::approved");
    expect(readHeaders).toHaveBeenCalledTimes(3);
  });

  it("keeps both writers when a second prompt publishes during the first write", async () => {
    const harness = grok.prompt.harness;
    const cfg = resolveConfig({ apiToken: "test-key", ...rawConfig });
    const target = { cfg, cwd: root, sessionId };
    const first = await hookStorage({ harness, defer: true }, {}, target);
    const second = await hookStorage({ harness, defer: true }, {}, target);
    beforeWrite = () => second!.deliver("SECOND");
    first!.deliver("FIRST");
    const result = await takeToolContext(harness, {}, target);
    expect(result?.split("\n\n").sort()).toEqual(["FIRST", "SECOND"]);
    expect(await takeToolContext(harness, {}, target)).toBeFalsy();
  });

  it("keeps global configuration working in a subdirectory without exposing credentials", async () => {
    rawConfig = {
      ...rawConfig,
      optInOnly: false,
      apiToken: "synthetic-private",
      apiHeaders: { x: "synthetic-header" },
      apiHeadersCommand: { tenant: "synthetic", scope: "synthetic" },
    };
    readHeaders
      .mockResolvedValueOnce({ tenant: "synthetic-dynamic", scope: "A" })
      .mockResolvedValue({ scope: "A", tenant: "synthetic-dynamic" });
    await prompt();
    const dir = join(tmpdir(), "hindsight-grok-build");
    const files = readdirSync(dir)
      .filter((name) => name.endsWith(".pending"))
      .flatMap((batch) => readdirSync(join(dir, batch)).map((name) => join(batch, name)));
    expect(files.length).toBeGreaterThan(0);
    for (const name of files) {
      expect(name + readFileSync(join(dir, name), "utf8")).not.toMatch(
        /synthetic-private|synthetic-header|synthetic-dynamic/
      );
    }
    expect(readFileSync(join(root, "diag.log"), "utf8")).not.toMatch(
      /synthetic-private|synthetic-header|synthetic-dynamic/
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
