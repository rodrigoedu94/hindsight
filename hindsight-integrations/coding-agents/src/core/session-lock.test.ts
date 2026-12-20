import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { claudeEventsOf } from "./session-events";
import { syncSession, type SessionClient } from "./session-sync";

const ok = { supported: true as const, thoughts: [] };
const roots: string[] = [];

function setup(appendSession: SessionClient["appendSession"]) {
  const dir = mkdtempSync(join(tmpdir(), "session-lock-"));
  roots.push(dir);
  const transcriptPath = join(dir, "t.jsonl");
  const records = Array.from({ length: 201 }, (_, i) =>
    JSON.stringify({ type: "user", uuid: String(i), message: { content: "text" } })
  );
  writeFileSync(transcriptPath, records.join("\n") + "\n");
  const args = {
    harness: "claude-code",
    sessionId: "s",
    dir,
    cwd: dir,
    transcriptPath,
    eventsOf: claudeEventsOf,
    options: () => ({}),
    client: { appendSession },
  };
  return { args, lock: join(dir, "session.lock"), cursor: join(dir, "session.json") };
}

afterEach(() => {
  vi.useRealTimers();
  for (const dir of roots.splice(0)) rmSync(dir, { recursive: true, force: true });
});

it("keeps a slow upload exclusive past the stale interval", async () => {
  vi.useFakeTimers();
  const append = vi.fn(async () => ok);
  let resume!: () => void;
  const held = new Promise<typeof ok>((resolve) => {
    resume = () => resolve(ok);
  });
  append.mockReturnValueOnce(held);
  const { args, lock, cursor } = setup(append);
  const first = syncSession(args);
  await vi.advanceTimersByTimeAsync(65_000);
  const age = Date.now() - statSync(lock).mtimeMs;
  const other = syncSession(args);
  await vi.advanceTimersByTimeAsync(5_000);
  await other;
  const sent = append.mock.calls.length;
  const advanced = existsSync(cursor);
  resume();
  await first;
  expect(age).toBeLessThan(60_000);
  expect(sent).toBe(1);
  expect(advanced).toBe(false);
  expect(append).toHaveBeenCalledTimes(2);
  expect(existsSync(lock)).toBe(false);
  expect(vi.getTimerCount()).toBe(0);
});

it("cannot overwrite a newer cursor or unlink another owner's lock", async () => {
  const append = vi.fn(async () => ok);
  const { args, lock, cursor } = setup(append);
  append.mockImplementationOnce(async () => {
    rmSync(lock);
    writeFileSync(lock, "another owner");
    writeFileSync(cursor, "new checkpoint");
    return ok;
  });
  await expect(syncSession(args)).rejects.toThrow(/lock/i);
  expect(append).toHaveBeenCalledTimes(1);
  expect(readFileSync(lock, "utf8")).toBe("another owner");
  expect(readFileSync(cursor, "utf8")).toBe("new checkpoint");
});

it("recovers an abandoned legacy lock", async () => {
  const { args, lock } = setup(async () => ok);
  writeFileSync(lock, "");
  const old = new Date(Date.now() - 61_000);
  utimesSync(lock, old, old);
  await syncSession(args);
  expect(existsSync(lock)).toBe(false);
});
