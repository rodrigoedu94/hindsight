import { appendFileSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { RawConfig } from "./config";
import { HindsightClient } from "./hindsight";
import { sessionStateDir, startSync } from "./live-entry";
import { runRetainHook, type RetainHookSpec } from "./retain-hook";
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

const userLine = (spec: { uuid: string; text: string }) =>
  `${JSON.stringify({ type: "user", uuid: spec.uuid, message: { role: "user", content: spec.text } })}\n`;

const assistantLine = (spec: { uuid: string; text: string }) =>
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
    { label: "endpoint", collide: false, nextConfig: { apiUrl: "https://second.invalid" } as RawConfig },
  ])("does not let unsupported state cross $label in runRetainHook", async ({ collide, nextConfig }) => {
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
  });
});
