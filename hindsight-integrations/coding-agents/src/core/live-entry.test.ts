// Updated 2026-12-27 15:28 UTC by Codex Astra (LIN-788).
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// CONFIG_PATH is read when config.ts loads, so each test points HINDSIGHT_CONFIG at its own file
// and imports a fresh copy.
let root: string;

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "hs-live-entry-"));
  vi.stubEnv("TMPDIR", root);
  vi.resetModules();
});

afterEach(() => {
  vi.unstubAllEnvs();
  delete process.env.HINDSIGHT_CONFIG;
  rmSync(root, { recursive: true, force: true });
});

async function liveConfigWith(config: object) {
  process.env.HINDSIGHT_CONFIG = join(root, "coding-agent.json");
  // A local server: with the default Cloud URL and no key, memory is off before liveness is decided.
  writeFileSync(
    process.env.HINDSIGHT_CONFIG,
    JSON.stringify({ apiUrl: "http://localhost:8888", ...config })
  );
  const { liveConfig } = await import("./live-entry");
  return liveConfig("claude-code", { cwd: root });
}

describe("liveConfig: the per-repo override decides whether this session is live", () => {
  it("is not live by default on Claude Code: live is opt-in", async () => {
    expect(await liveConfigWith({ bankId: "b1" })).toBeNull();
  });

  it("a repo set to reflect is not live, though the global setting is live", async () => {
    expect(
      await liveConfigWith({
        bankId: "b1",
        autoInject: "thoughts",
        banks: { b1: { autoInject: "reflect" } },
      })
    ).toBeNull();
  });

  it("a repo set to live is live, though the global setting is reflect", async () => {
    const got = await liveConfigWith({
      bankId: "b1",
      autoInject: "reflect",
      banks: { b1: { autoInject: "thoughts" } },
    });
    expect(got?.cfg.autoInject).toBe("thoughts");
  });

  it("a disabled repo is not live", async () => {
    expect(
      await liveConfigWith({
        bankId: "b1",
        autoInject: "thoughts",
        banks: { b1: { disabled: true } },
      })
    ).toBeNull();
  });

  it("never lends an approved repository's settings to another repository", async () => {
    const first = join(root, "first");
    const next = join(root, "next");
    for (const dir of [first, next]) execFileSync("git", ["init", "-q", dir]);
    const sessionId = `s-switch-${Math.random().toString(36).slice(2)}`;
    const { sessionRootDir } = await import("./session-cache");
    sessionRootDir("claude-code", sessionId, first);
    process.env.HINDSIGHT_CONFIG = join(root, "coding-agent.json");
    const { liveConfig } = await import("./live-entry");
    const config = {
      apiUrl: "http://localhost:8888",
      autoInject: "thoughts",
      optInOnly: true,
      optInPaths: [first],
      paths: {
        [first]: { apiUrl: "http://localhost:8881" },
        [next]: { apiUrl: "http://localhost:8882" },
      },
    };
    const moved = { cwd: next, session_id: sessionId };
    try {
      writeFileSync(process.env.HINDSIGHT_CONFIG, JSON.stringify(config));
      expect(liveConfig("claude-code", moved)).toBeNull();
      config.optInPaths.push(next);
      writeFileSync(process.env.HINDSIGHT_CONFIG, JSON.stringify(config));
      expect(liveConfig("claude-code", moved)).toBeNull();
      const allowed = liveConfig("claude-code", { ...moved, session_id: "fresh" });
      expect(allowed?.bankId).toBe("coding-agent::next");
      expect(allowed?.cfg.apiUrl).toBe("http://localhost:8882");
    } finally {
      rmSync(join(tmpdir(), "hindsight-claude-code", `${sessionId}.root`), { force: true });
    }
  });

  it.each([true, false])(
    "respects local opt-in after leaving the recorded repository (approved %s)",
    async (approved) => {
      const repo = join(root, "repo-a");
      const scratch = join(root, "non-git-dir");
      mkdirSync(repo, { recursive: true });
      mkdirSync(scratch, { recursive: true });
      execFileSync("git", ["init", "-q"], { cwd: repo });
      execFileSync("git", ["remote", "add", "origin", "https://github.com/acme/repo-a.git"], {
        cwd: repo,
      });
      const sessionId = `s-root-${Math.random().toString(36).slice(2)}`;
      const { sessionRootDir } = await import("./session-cache");
      sessionRootDir("claude-code", sessionId, repo);

      process.env.HINDSIGHT_CONFIG = join(root, "coding-agent.json");
      writeFileSync(
        process.env.HINDSIGHT_CONFIG,
        JSON.stringify({
          apiUrl: "http://localhost:8888",
          dynamicBankId: true,
          bankIdTemplate: "coding-agent::{gitProject}",
          optInOnly: true,
          optInPaths: approved ? [repo, scratch] : [repo],
          autoInject: "thoughts",
        })
      );
      const { liveConfig } = await import("./live-entry");
      const got = liveConfig("claude-code", { cwd: scratch, session_id: sessionId });
      if (approved) {
        expect(got?.bankId).toBe("coding-agent::repo-a");
        expect(got?.cfg.autoInject).toBe("thoughts");
      } else {
        expect(got).toBeNull();
      }
      rmSync(join(tmpdir(), "hindsight-claude-code", `${sessionId}.root`), { force: true });
    }
  );
});

describe("background Stop retry", () => {
  it.each([
    [{}, true],
    [{ sessionsApi: false }, false],
    [{ retainSessions: false }, false],
    [{ banks: { b1: { disabled: true } } }, false],
    [{ optInOnly: true, optInPaths: [] }, false],
  ] as const)(
    "respects session write-back settings in reflect mode (%j)",
    async (overrides, allowed) => {
      const ordinary = await liveConfigWith({
        autoInject: "reflect",
        bankId: "b1",
        sessionsApi: true,
        retainSessions: true,
        ...overrides,
      });
      expect(ordinary).toBeNull();
      const { liveConfig } = await import("./live-entry");
      const ev = { cwd: root, turn_end: true, retry_until: Date.now() + 60_000 };
      const retry = liveConfig("claude-code", ev, true);
      expect(retry?.bankId === "b1").toBe(allowed);
    }
  );
});

describe("every live harness is wired to its session", () => {
  it("has a PostToolUse live hook and a Stop hook that ends the session's turn", async () => {
    const { LIVE_HARNESSES } = await import("./config");
    const { SESSION_HARNESSES } = await import("./session-events");
    const { HOOK_HARNESSES } = await import("../harness/hook-lifecycle");
    for (const harness of LIVE_HARNESSES) {
      const spec = HOOK_HARNESSES[harness as keyof typeof HOOK_HARNESSES];
      expect(spec, harness).toBeDefined();
      expect(
        spec.additionalHooks?.map((h) => h.entry),
        harness
      ).toContain(SESSION_HARNESSES[harness].entry);
      // Without it the Stop hook writes the transcript itself next to the session's own save.
      expect(spec.retain?.harness, harness).toBe(harness);
    }
  });
});

describe("retrying", () => {
  it("tries again until it works, and gives up once the deadline is past", async () => {
    let calls = 0;
    const flaky = async () => {
      if (++calls < 3) throw new Error("down");
      return "ok";
    };
    const { retrying } = await import("./live-entry");
    expect(await retrying(flaky, Date.now() + 1_000, 1)).toBe("ok");
    expect(calls).toBe(3);
    await expect(retrying(async () => Promise.reject(new Error("down")), 0, 1)).rejects.toThrow(
      "down"
    );
  });
});

describe("syncHarnessSession: retainActions (#7588)", () => {
  /** The message roles one Stop sync sends for a prompt, a tool call and its result. */
  async function sentRoles(cfg: { retainActions: boolean; autoInject?: string }) {
    const { HindsightClient } = await import("./hindsight");
    const { resolveConfig } = await import("./config");
    const { sessionStateDir, syncHarnessSession } = await import("./live-entry");
    const sessionId = `s-${Math.random().toString(36).slice(2)}`;
    const bodies: { messages: { role: string }[] }[] = [];
    vi.spyOn(HindsightClient.prototype, "appendSession").mockImplementation(async (_id, body) => {
      bodies.push(body as (typeof bodies)[number]);
      return { supported: true, thoughts: [] };
    });
    const transcript = join(root, "t.jsonl");
    const line = (o: unknown) => `${JSON.stringify(o)}\n`;
    writeFileSync(
      transcript,
      line({ type: "user", uuid: "u1", message: { content: "fix it" } }) +
        line({
          type: "assistant",
          uuid: "a1",
          message: {
            content: [{ type: "tool_use", id: "t1", name: "Bash", input: { command: "ls" } }],
          },
        }) +
        line({
          type: "user",
          uuid: "r1",
          message: { content: [{ type: "tool_result", tool_use_id: "t1", content: "ok" }] },
        })
    );
    await syncHarnessSession(
      "claude-code",
      { session_id: sessionId, transcript_path: transcript, cwd: root },
      { cfg: resolveConfig({ apiUrl: "http://localhost:8888", ...cfg } as never), bankId: "b" },
      true
    );
    vi.restoreAllMocks();
    rmSync(sessionStateDir(sessionId), { recursive: true, force: true });
    return bodies.flatMap((b) => b.messages.map((m) => m.role));
  }

  it("sends tool calls by default, none with retainActions false, and all again for the live session", async () => {
    expect(await sentRoles({ retainActions: true })).toEqual(["user", "assistant", "tool"]);
    expect(await sentRoles({ retainActions: false })).toEqual(["user"]);
    expect(await sentRoles({ retainActions: false, autoInject: "thoughts" })).toEqual([
      "user",
      "assistant",
      "tool",
    ]);
  });
});
