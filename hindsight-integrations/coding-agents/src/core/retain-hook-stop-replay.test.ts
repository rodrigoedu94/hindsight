// Updated 2026-12-28 05:50 UTC by Codex (LIN-788).
import { execFileSync } from "node:child_process";
import { appendFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resolveConfig, type RawConfig } from "./config";
import { HOOK_HARNESSES } from "../harness/hook-lifecycle";
import * as gitLayout from "./git-layout";
import { HindsightClient } from "./hindsight";
import { sessionStateDir, startSync } from "./live-entry";
import { fileCursorStore } from "./session-cache";
import { replayOrphanedSessions, runRetainHook, type RetainHookSpec } from "./retain-hook";
import type { SessionAppend, SessionMessage } from "./session-events";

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
vi.mock("./config", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./config")>();
  return {
    ...actual,
    loadConfig: (o?: { harness?: string }) =>
      actual.resolveConfig({
        apiUrl: "https://first.invalid",
        apiToken: "tok-a",
        bankId: "bank-a",
        autoInject: "reflect",
        sessionsApi: true,
        retainSessions: true,
        ...rawConfig,
        ...(o?.harness ? rawConfig.harnesses?.[o.harness] : undefined),
      }),
  };
});

vi.mock("./live-entry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./live-entry")>();
  return { ...actual, startSync: vi.fn() };
});

const stopSpec: RetainHookSpec = {
  harness: "claude-code",
  hostTimeoutSec: 60,
  parse: (ev) => ({
    sessionId: ev.session_id as string,
    transcriptPath: ev.transcript_path as string,
    cwd: ev.cwd as string,
    reply: ev.last_assistant_message as string | undefined,
  }),
};

const userLine = (spec: { uuid?: string; text: string }) =>
  `${JSON.stringify({ type: "user", uuid: spec.uuid, message: { role: "user", content: spec.text } })}\n`;

const assistantLine = (spec: { uuid?: string; text: string }) =>
  `${JSON.stringify({
    type: "assistant",
    uuid: spec.uuid,
    message: { role: "assistant", content: [{ type: "text", text: spec.text }] },
  })}\n`;

let root: string;
const createdSessionIds: string[] = [];

function trackSession(prefix: string): string {
  const sid = `${prefix}-${Math.random().toString(36).slice(2)}`;
  createdSessionIds.push(sid);
  return sid;
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "hs-retain-stop-"));
  rawConfig = {};
  vi.mocked(startSync).mockClear();
});

afterEach(() => {
  vi.restoreAllMocks();
  for (const sid of createdSessionIds.splice(0)) {
    rmSync(sessionStateDir(sid), { recursive: true, force: true });
  }
  rmSync(root, { recursive: true, force: true });
});

function saveUniqueMessages(stored: Map<string, SessionMessage>, messages: SessionMessage[]) {
  for (const m of messages) if (!stored.has(m.id)) stored.set(m.id, m);
}

function collectAssistantIds(replyIds: string[], messages: SessionMessage[]) {
  for (const m of messages) if (m.role === "assistant") replyIds.push(m.id);
}

function installLostStopDouble(committed: boolean) {
  const stored = new Map<string, SessionMessage>();
  const replyIds: string[] = [];
  let dropped = false;
  vi.spyOn(HindsightClient.prototype, "appendSession").mockImplementation(
    async (_id, body: SessionAppend) => {
      collectAssistantIds(replyIds, body.messages);
      const shouldDrop = body.turn_end === true && !dropped;
      if (!shouldDrop || committed) saveUniqueMessages(stored, body.messages);
      if (shouldDrop) {
        dropped = true;
        throw new Error("lost response");
      }
      return { supported: true, thoughts: [] };
    }
  );
  return { stored, replyIds };
}

describe("runRetainHook Stop replay identity and scope isolation", () => {
  it("deduplicates repeated Stop hooks for the same turn before and after transcript flush", async () => {
    const sid = trackSession("stop-rep");
    const transcript = join(root, "t.jsonl");
    writeFileSync(transcript, userLine({ uuid: "u1", text: "First question" }));
    const stored = new Map<string, SessionMessage>();
    vi.spyOn(HindsightClient.prototype, "appendSession").mockImplementation(async (_id, body) => {
      for (const m of body.messages) if (!stored.has(m.id)) stored.set(m.id, m);
      return { supported: true, thoughts: [] };
    });
    stdin = JSON.stringify({
      session_id: sid,
      transcript_path: transcript,
      cwd: root,
      last_assistant_message: "Done.",
    });
    await runRetainHook(stopSpec);
    await runRetainHook(stopSpec);
    appendFileSync(transcript, assistantLine({ uuid: "a1", text: "Done." }));
    await runRetainHook(stopSpec);

    const replies = [...stored.values()].filter((m) => m.role === "assistant");
    expect(replies).toHaveLength(1);
    expect(replies[0].content).toBe("Done.");
  });

  it.each([true, false])(
    "reuses the same reply id on repeated Stop after a lost response (committed: %s)",
    async (committed) => {
      const sid = trackSession(`stop-lost-${committed}`);
      const transcript = join(root, "t.jsonl");
      writeFileSync(transcript, userLine({ uuid: "u1", text: "First" }));
      const { stored, replyIds } = installLostStopDouble(committed);
      stdin = JSON.stringify({
        session_id: sid,
        transcript_path: transcript,
        cwd: root,
        last_assistant_message: "Done.",
      });
      await runRetainHook(stopSpec);
      const [, queued] = vi.mocked(startSync).mock.calls[0];
      expect(queued.stop_id).toBeUndefined();
      await runRetainHook(stopSpec);

      expect(new Set(replyIds).size).toBe(1);
      const replies = [...stored.values()].filter((m) => m.role === "assistant");
      expect(replies).toHaveLength(1);
    }
  );

  it("preserves identical replies across two distinct turns through runRetainHook", async () => {
    const sid = trackSession("stop-two-turns");
    const transcript = join(root, "t.jsonl");
    const stored = new Map<string, SessionMessage>();
    vi.spyOn(HindsightClient.prototype, "appendSession").mockImplementation(async (_id, body) => {
      for (const m of body.messages) if (!stored.has(m.id)) stored.set(m.id, m);
      return { supported: true, thoughts: [] };
    });
    writeFileSync(transcript, userLine({ uuid: "u1", text: "First" }));
    stdin = JSON.stringify({
      session_id: sid,
      transcript_path: transcript,
      cwd: root,
      last_assistant_message: "Done.",
    });
    await runRetainHook(stopSpec);
    appendFileSync(transcript, userLine({ uuid: "u2", text: "Second" }));
    await runRetainHook(stopSpec);

    const replies = [...stored.values()].filter((m) => m.role === "assistant");
    expect(replies.map((m) => m.content)).toEqual(["Done.", "Done."]);
    expect(new Set(replies.map((m) => m.id)).size).toBe(2);
  });

  it.each([
    { label: "colliding session id", collide: true, nextConfig: {} as RawConfig },
    { label: "account", collide: false, nextConfig: { apiToken: "tok-b" } as RawConfig },
    { label: "bank", collide: false, nextConfig: { bankId: "bank-b" } as RawConfig },
    {
      label: "endpoint",
      collide: false,
      nextConfig: { apiUrl: "https://second.invalid" } as RawConfig,
    },
  ])(
    "does not let unsupported state cross $label in runRetainHook",
    async ({ collide, nextConfig }) => {
      const sidA = `${trackSession("stop-unsup")}.b`;
      const sidB = collide ? sidA.replace(".", ":") : sidA;
      const txA = join(root, "a.jsonl");
      const txB = join(root, "b.jsonl");
      writeFileSync(txA, userLine({ uuid: "u1", text: "A" }));
      writeFileSync(txB, userLine({ uuid: "u2", text: "B" }));
      const appendSpy = vi
        .spyOn(HindsightClient.prototype, "appendSession")
        .mockResolvedValueOnce({ supported: false })
        .mockResolvedValue({ supported: true, thoughts: [] });
      const retainSpy = vi.fn().mockResolvedValue(undefined);
      const makeClient = () => ({ retain: retainSpy, supportsAppendRetain: async () => false });

      stdin = JSON.stringify({
        session_id: sidA,
        transcript_path: txA,
        cwd: root,
        last_assistant_message: "First reply",
      });
      await runRetainHook(stopSpec, makeClient);
      expect(retainSpy).toHaveBeenCalledTimes(1);

      rawConfig = nextConfig;
      stdin = JSON.stringify({
        session_id: sidB,
        transcript_path: txB,
        cwd: root,
        last_assistant_message: "Second reply",
      });
      await runRetainHook(stopSpec, makeClient);
      expect(retainSpy).toHaveBeenCalledTimes(1);
      expect(appendSpy.mock.calls.length).toBeGreaterThanOrEqual(2);
    }
  );
});

function codexTurn(text: string) {
  const message = { type: "message", role: "user", content: [{ type: "input_text", text }] };
  const item = { type: "UserMessage", content: [{ type: "text", text }] };
  return [
    JSON.stringify({ type: "response_item", payload: message }),
    JSON.stringify({ type: "event_msg", payload: { type: "item_completed", item } }),
    "",
  ].join("\n");
}

describe("per-turn write-back and session fallback", () => {
  beforeEach(() => {
    vi.stubEnv("TMPDIR", root);
    vi.stubEnv("HINDSIGHT_DIAG_FILE", join(root, "diag.log"));
    rawConfig = { bankId: undefined, sessionsApi: true, autoInject: "reflect" };
  });

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("keeps per-turn boundaries when the session moves to another approved bank and back", async () => {
    const first = join(root, "first");
    const other = join(root, "other");
    for (const dir of [first, other]) execFileSync("git", ["init", "-q", dir]);
    rawConfig = { ...rawConfig, optInOnly: true, optInPaths: [first, other] };
    const stream = vi
      .spyOn(HindsightClient.prototype, "appendSession")
      .mockResolvedValue({ supported: false });
    const sessionId = trackSession("stream-404");
    const file = join(root, "session.jsonl");
    const sent: [string, string][] = [];
    const stop = async (cwd: string, text: string) => {
      appendFileSync(file, userLine({ uuid: text, text }));
      stdin = JSON.stringify({ session_id: sessionId, transcript_path: file, cwd });
      await runRetainHook(stopSpec, ({ bank }) => ({
        bank,
        retain: vi.fn(async (content: string) => {
          sent.push([bank, content]);
        }),
        supportsAppendRetain: async () => false,
      }));
    };
    await stop(first, "first-only");
    await stop(other, "other-only");
    await stop(first, "back-again");
    expect(stream).toHaveBeenCalledTimes(1);
    expect(sent).toEqual([
      ["coding-agent::first", expect.stringContaining("first-only")],
      ["coding-agent::other", expect.stringContaining("other-only")],
      ["coding-agent::first", expect.stringContaining("back-again")],
    ]);
    expect(sent[1][1]).not.toContain("first-only");
    expect(sent[2][1]).not.toContain("other-only");
  });

  function recording(append: boolean) {
    const a = join(root, "a");
    const b = join(root, "b");
    for (const dir of [a, b]) execFileSync("git", ["init", "-q", dir]);
    rawConfig = { ...rawConfig, sessionsApi: false, optInOnly: true, optInPaths: [a, b] };
    const sessionId = trackSession("codex-watermark");
    const sent: [string, string][] = [];
    const cursor = () => fileCursorStore("codex").read(sessionId);
    async function stop(cwd: string, messages: string[], file = "one.jsonl") {
      const transcript = join(root, file);
      writeFileSync(transcript, messages.map(codexTurn).join(""));
      stdin = JSON.stringify({ session_id: sessionId, transcript_path: transcript, cwd });
      await runRetainHook(HOOK_HARNESSES.codex.retain, ({ bank }) => ({
        bank,
        supportsAppendRetain: async () => append,
        retain: vi.fn(async (content: string) => {
          sent.push([bank, content]);
        }),
      }));
    }
    return { a, b, stop, sent, cursor };
  }

  it.each([true, false])(
    "isolates repeated turns at an intact Codex boundary without IDs or times (append %s)",
    async (append) => {
      const { a, b, stop, sent, cursor } = recording(append);
      await stop(a, ["private a", "OK"]);
      await stop(b, ["private a", "OK", "private b", "OK"]);
      await stop(a, ["private a", "OK", "private b", "OK", "again a", "OK"]);
      expect(sent).toHaveLength(3);
      expect(sent[1][0]).toBe("coding-agent::b");
      expect(sent[1][1]).toContain("private b");
      expect(sent[1][1]).not.toContain("private a");
      expect(sent[2][0]).toBe("coding-agent::a");
      expect(sent[2][1]).toContain("again a");
      expect(sent[2][1]).not.toContain("private b");
      if (append) expect(sent[2][1]).not.toContain("private a");
      expect(sent[2][1].match(/"OK"/g)).toHaveLength(append ? 1 : 2);
      expect(cursor()?.turns).toBe(6);
    }
  );

  for (const append of [true, false]) {
    it.each([
      { reason: "edit", messages: ["edited", "private b", "new"] },
      { reason: "truncation", messages: ["private a"] },
      { reason: "full truncation", messages: [] },
      { reason: "fork", messages: ["private a", "private b", "new"], file: "other.jsonl" },
      { reason: "replacement", messages: ["private b", "new"] },
    ])(
      `skips the entire multi-bank write after a $reason (append ${append})`,
      async ({ messages, file }) => {
        const { a, b, stop, sent, cursor } = recording(append);
        await stop(a, ["private a"]);
        await stop(b, ["private a", "private b"]);
        const before = cursor();
        expect(before?.turns).toBe(2);
        await stop(a, messages, file);
        expect(sent).toHaveLength(2);
        expect(cursor()).toEqual(before);
        const trace = readFileSync(join(root, "diag.log"), "utf8");
        expect(trace).toContain("retain_ambiguous_cross_bank_rewrite");
        expect(trace.match(/"retain_ok"/g)).toHaveLength(2);
        expect(trace).not.toMatch(/private a|private b/);
      }
    );
  }

  it.each(["a", "b"])(
    "blocks a return from an unverified bank when Git recovers in %s",
    async (recovery) => {
      const { a, b, stop, sent, cursor } = recording(true);
      rawConfig.mapPathToBank = { [a]: "first", [b]: "other" };
      await stop(a, ["only-a"]);
      const before = cursor();
      expect(before?.turns).toBe(1);
      const probe = gitLayout.probeGitLayout;
      const failed = vi
        .spyOn(gitLayout, "probeGitLayout")
        .mockImplementation((dir) =>
          dir === b ? { status: "failed", reason: "EIO" } : probe(dir)
        );
      await stop(b, ["only-a", "only-b"]);
      expect(cursor()).toEqual(before);
      if (recovery === "a") failed.mockRestore();
      await stop(a, ["only-a", "only-b", "back-a"]);
      if (recovery === "b") {
        failed.mockRestore();
        await stop(b, ["only-a", "only-b", "back-a", "back-b"]);
      }
      expect(sent).toHaveLength(1);
      expect(cursor()).toEqual(before);
      expect(readFileSync(join(root, "diag.log"), "utf8")).toContain(
        "retain_ambiguous_cross_bank_rewrite"
      );
      await stop(b, ["only-a", "only-b", "back-a", "back-b", "later"]);
      expect(sent).toHaveLength(1);
    }
  );

  it("refuses a rewrite on the first bank change before a segment exists", async () => {
    const { a, b, stop, sent, cursor } = recording(true);
    await stop(a, ["private a"]);
    const before = cursor();
    await stop(b, ["modified a", "private b"]);
    expect(sent).toHaveLength(1);
    expect(cursor()).toEqual(before);
    expect(readFileSync(join(root, "diag.log"), "utf8")).toContain(
      "retain_ambiguous_cross_bank_rewrite"
    );
  });

  it.each([
    { reason: "edit", messages: ["changed", "private b"] },
    { reason: "truncation", messages: [] },
    { reason: "fork", messages: ["private a", "private b"], file: "other.jsonl" },
  ])("keeps a restored prefix blocked after a rejected $reason", async ({ messages, file }) => {
    const { a, b, stop, sent, cursor } = recording(true);
    await stop(a, ["private a"]);
    const before = cursor();
    await stop(b, messages, file);
    expect(sent).toHaveLength(1);
    expect(cursor()).toEqual(before);
    await stop(a, ["private a", "private b", "back"]);
    expect(sent).toHaveLength(1);
    expect(cursor()).toEqual(before);
    const trace = readFileSync(join(root, "diag.log"), "utf8");
    expect(trace.match(/retain_ambiguous_cross_bank_rewrite/g)).toHaveLength(1);
  });

  it("still replaces a rewritten or shortened single-bank transcript", async () => {
    const { a, stop, sent, cursor } = recording(true);
    await stop(a, ["first", "second"]);
    await stop(a, ["changed", "second"]);
    await stop(a, ["changed"]);
    expect(sent).toHaveLength(3);
    expect(sent[1][1]).toContain("changed");
    expect(sent[1][1]).toContain("second");
    expect(sent[2][1]).not.toContain("second");
    expect(cursor()?.turns).toBe(1);
  });

  it("keeps the project hint when a turn-session fallback fails and a later Stop retries", async () => {
    const harness = "qwen-code";
    const project = join(root, "repo");
    execFileSync("git", ["init", "-q", project]);
    vi.stubEnv("CLAUDE_PROJECT_DIR", project);
    rawConfig = { ...rawConfig, apiUrl: "https://first.invalid", apiToken: "tok-a" };
    const sessionId = trackSession("turn-retry");
    const file = join(root, "session.jsonl");
    writeFileSync(file, userLine({ uuid: "u1", text: "A turn to recover" }));
    stdin = JSON.stringify({ session_id: sessionId, transcript_path: file, cwd: root });
    const appendSession = vi.fn(async () => ({ supported: false }));
    const retain = vi.fn().mockRejectedValueOnce(new Error("lost"));
    const makeClient = ({ bank }: { bank: string }) => ({
      bank,
      appendSession,
      retain,
      supportsAppendRetain: async () => false,
    });
    await runRetainHook({ ...stopSpec, harness }, makeClient);
    const cursors = fileCursorStore(harness);
    const cursor = cursors.read(sessionId)!;
    expect(cursor.dirty).toBe(true);
    expect(cursor.bank).toBe("coding-agent::repo");
    vi.stubEnv("CLAUDE_PROJECT_DIR", undefined);
    await replayOrphanedSessions({
      harness,
      cfg: resolveConfig(rawConfig),
      currentSessionId: "next",
      deadline: Date.now() + 60000,
      orphans: [{ sessionId, cursor }],
      makeClient,
    });
    expect(appendSession).toHaveBeenCalledTimes(1);
    expect(retain).toHaveBeenCalledTimes(2);
    expect(cursors.read(sessionId)?.dirty).toBeFalsy();
  });
});
