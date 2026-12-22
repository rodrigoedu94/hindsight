import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { resolveConfig } from "./config";
import { HindsightClient } from "./hindsight";
import { retrying, sessionStateDir, syncHarnessSession } from "./live-entry";
import { claudeEventsOf, codexEventsOf, type SessionAppend } from "./session-events";
import { syncSession } from "./session-sync";

const timestamp = "2026-12-20T06:46:34Z";
const long = "x".repeat(49_999) + "🚀" + "y".repeat(50_000) + " final decision";
const line = (record: unknown) => JSON.stringify(record) + "\n";
const claude = (text: string) =>
  line({ type: "user", uuid: "u", timestamp, message: { content: text } });
const codex = (text: string) =>
  line({
    type: "response_item",
    timestamp,
    payload: { type: "message", role: "assistant", content: [{ type: "output_text", text }] },
  });

function fixture(harness: string, records: string) {
  const cwd = mkdtempSync(join(tmpdir(), "session-boundaries-"));
  const transcriptPath = join(cwd, "t.jsonl");
  writeFileSync(transcriptPath, records);
  const appendSession = vi.fn(async (_id: string, _body: SessionAppend) => ({
    supported: true as const,
    thoughts: [],
  }));
  const args = {
    harness,
    sessionId: "s",
    cwd,
    dir: cwd,
    transcriptPath,
    eventsOf: harness === "codex" ? codexEventsOf : claudeEventsOf,
    options: () => ({}),
    client: { appendSession },
  };
  return { args, appendSession };
}

afterEach(() => vi.restoreAllMocks());

it.each([
  ["claude-code", claude(long)],
  ["codex", codex(long)],
])(
  "preserves the full %s message and stable ids across a lost response",
  async (harness, records) => {
    const { args, appendSession } = fixture(harness, records);
    appendSession.mockRejectedValueOnce(new Error("lost response"));
    await expect(syncSession(args)).rejects.toThrow("lost response");
    await syncSession(args);
    const [first, retry] = appendSession.mock.calls.map(([, body]) => body.messages);
    expect(first).toEqual(retry);
    expect(retry.map((m) => m.content).join("")).toBe(long);
    expect(new Set(retry.map((m) => m.id)).size).toBe(retry.length);
    for (const m of retry) {
      expect(m.timestamp).toBe(timestamp);
      expect(m.content!.length).toBeLessThanOrEqual(50_000);
      expect(Buffer.from(m.content!).toString()).toBe(m.content);
    }
  }
);

it("deduplicates the entire hook prompt before splitting the transcript copy", async () => {
  const { args, appendSession } = fixture("claude-code", "");
  await syncSession({ ...args, prompt: { text: long } });
  writeFileSync(args.transcriptPath, claude(long));
  await syncSession(args);
  const [first, second] = appendSession.mock.calls.map(([, body]) => body.messages);
  expect(first.map((m) => m.content).join("")).toBe(long);
  expect(first.every((m) => m.content!.length <= 50_000)).toBe(true);
  expect(second).toEqual([]);
});

it("skips background sync for excluded Codex clients without advancing the cursor", async () => {
  const { args } = fixture(
    "codex",
    line({ type: "session_meta", payload: { originator: "Claude Code" } }) + codex("decision")
  );
  const append = vi
    .spyOn(HindsightClient.prototype, "appendSession")
    .mockResolvedValue({ supported: true, thoughts: [] });
  const ev = {
    session_id: args.cwd.split(/[/\\]/).pop()!,
    transcript_path: args.transcriptPath,
    cwd: args.cwd,
    prompt: "private",
  };
  const run = (skipOriginators: string[]) =>
    syncHarnessSession("codex", ev, {
      cfg: resolveConfig({ autoInject: "thoughts", retainSessions: true, skipOriginators }),
      bankId: "b",
    });
  try {
    await run(["Claude Code"]);
    expect(append).not.toHaveBeenCalled();
    await run(["another client"]);
    expect(append.mock.calls[0][1].messages.map((m) => m.content)).toEqual(["decision", "private"]);
  } finally {
    rmSync(sessionStateDir(ev.session_id), { recursive: true, force: true });
  }
});

it("resumes inside split text after a confirmed batch and keeps the next block's id", async () => {
  const prefix = Array.from({ length: 199 }, (_, i) => ({ type: "text", text: String(i) }));
  const content = [...prefix, { type: "text", text: long }, { type: "text", text: "after" }];
  const { args, appendSession } = fixture(
    "claude-code",
    line({ type: "assistant", uuid: "a", message: { content } })
  );
  appendSession
    .mockResolvedValueOnce({ supported: true, thoughts: [] })
    .mockRejectedValueOnce(new Error("lost second batch"));
  await expect(syncSession(args)).rejects.toThrow("lost second batch");
  await syncSession(args);
  const [first, second, retry] = appendSession.mock.calls.map(([, body]) => body.messages);
  expect(first).toHaveLength(200);
  expect(retry).toEqual(second);
  expect(retry.at(-1)).toMatchObject({ id: "a:200", content: "after" });
  expect([first.at(-1), ...retry.slice(0, -1)].map((m) => m?.content).join("")).toBe(long);
});

it("retries a Stop that timed out behind another sync without stealing the lock", async () => {
  const { args, appendSession } = fixture("claude-code", "");
  const lock = join(args.dir, "session.lock");
  writeFileSync(lock, "other sync");
  vi.useFakeTimers();
  try {
    const background = syncSession(args);
    const stop = () => syncSession({ ...args, turnEnd: true, reply: "only on Stop" });
    const attempt = vi.fn(stop);
    const result = retrying(attempt, Date.now() + 30_000);
    await vi.advanceTimersByTimeAsync(5_000);
    await expect(background).resolves.toEqual({ notes: [], unsupported: false });
    expect(readFileSync(lock, "utf8")).toBe("other sync");
    expect(existsSync(join(args.dir, "session.json"))).toBe(false);
    expect(appendSession).not.toHaveBeenCalled();
    rmSync(lock);
    await vi.advanceTimersByTimeAsync(15_000);
    await result;
    expect(attempt).toHaveBeenCalledTimes(2);
    expect(appendSession).toHaveBeenCalledTimes(1);
    expect(appendSession.mock.calls[0][1]).toMatchObject({
      messages: [{ role: "assistant", content: "only on Stop" }],
      turn_end: true,
    });
    expect(existsSync(lock)).toBe(false);
  } finally {
    vi.useRealTimers();
    rmSync(args.dir, { recursive: true, force: true });
  }
});
