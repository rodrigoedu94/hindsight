// Codex, 2026-12-23 UTC. Exercise both arrival orders through the real rollout reader.
import { appendFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { codexEventsOf, type SessionAppend } from "./session-events";
import { syncSession, type SessionClient } from "./session-sync";

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), "codex-prompt-"));
  const transcriptPath = join(dir, "rollout.jsonl");
  const sent: SessionAppend[] = [];
  let fail = false;
  const client: SessionClient = {
    async appendSession(_id, body) {
      if (fail) {
        fail = false;
        throw new Error("lost append");
      }
      sent.push(body);
      return { supported: true, thoughts: [] };
    },
  };
  let id = 0;
  function record(content: string, type = "UserMessage") {
    const item = { type, content, id: "item-" + ++id };
    const payload = { type: "item_completed", item };
    appendFileSync(transcriptPath, JSON.stringify({ type: "event_msg", payload }) + "\n");
  }
  const sync = (text?: string, eventId?: string) =>
    syncSession({
      harness: "codex",
      sessionId: "s1",
      transcriptPath,
      dir,
      cwd: dir,
      client,
      eventsOf: codexEventsOf,
      options: () => ({ thoughts: true }),
      prompt: text === undefined ? undefined : { text, eventId },
    });
  const users = () => sent.flatMap((body) => body.messages.filter((m) => m.role === "user"));
  function failNext() {
    fail = true;
  }
  return { record, sync, users, failNext };
}

describe("Codex prompt delivery", () => {
  it("uses the transcript ID without leaving a stale match for the next turn", async () => {
    const f = fixture();
    f.record("same");
    await f.sync("same");
    expect(f.users().map((m) => m.id)).toEqual(["item-1@0:0"]);
    f.record("done", "AgentMessage");
    f.record("same");
    await f.sync();
    expect(f.users()).toHaveLength(2);
  });

  it("consumes just one transcript copy when the hook arrives first", async () => {
    const f = fixture();
    await f.sync("same");
    f.record("same");
    f.record("same");
    await f.sync();
    expect(f.users()).toHaveLength(2);
  });

  it("does not match an earlier turn across a reply", async () => {
    const f = fixture();
    f.record("again");
    f.record("ok", "AgentMessage");
    await f.sync("again");
    f.record("again");
    await f.sync();
    expect(f.users()).toHaveLength(2);
  });

  it("keeps both intentional occurrences already in the transcript", async () => {
    const f = fixture();
    f.record("again");
    f.record("again");
    await f.sync("again");
    expect(new Set(f.users().map((m) => m.id)).size).toBe(2);
  });

  it("preserves an unmatched new prompt", async () => {
    const f = fixture();
    f.record("first");
    await f.sync("next");
    expect(f.users().map((m) => m.content)).toEqual(["first", "next"]);
  });

  it("matches only the current delta, including identical text in later submissions", async () => {
    const f = fixture();
    f.record("olá");
    await f.sync("olá");
    await f.sync("olá");
    f.record("olá");
    await f.sync();
    expect(f.users()).toHaveLength(2);
  });

  it("recognizes a retried explicit event after its transcript was confirmed", async () => {
    const f = fixture();
    f.record("again");
    await f.sync("again", "evt-1");
    await f.sync("again", "evt-1");
    expect(f.users().map((m) => m.id)).toEqual(["item-1@0:0"]);
    await f.sync("again", "evt-2");
    expect(f.users()).toHaveLength(2);
  });

  it("keeps a new event when the transcript recovers a different pending ID", async () => {
    const f = fixture();
    f.failNext();
    await expect(f.sync("again", "evt-1")).rejects.toThrow("lost append");
    f.record("again");
    await f.sync("again", "evt-2");
    expect(f.users().map((m) => m.id.split(":").at(-1))).toEqual(["evt-1", "evt-2"]);
  });
});
