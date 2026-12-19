import { appendFileSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { codexEventsOf, type SessionAppend } from "./session-events";
import { syncSession, type SessionClient } from "./session-sync";
import { setKeptToolInputs } from "./transcript-util";

const timestamp = "2026-12-15T11:00:00.123Z";

function completed(command: unknown, extra: Record<string, unknown> = {}) {
  const item = { type: "CommandExecution", id: "c", command, status: "completed", ...extra };
  return { type: "event_msg", timestamp, payload: { type: "item_completed", item } };
}

function direct(cmd: string) {
  const payload = {
    type: "function_call",
    name: "exec_command",
    call_id: "c",
    arguments: JSON.stringify({ cmd }),
  };
  return { type: "response_item", timestamp, payload };
}

function output(output: string) {
  return { type: "response_item", payload: { type: "function_call_output", call_id: "c", output } };
}

describe("Codex replies delivered through exec_command", () => {
  let dir: string;
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "codex-reply-"));
    setKeptToolInputs({
      exec_command: { field: "command", match: '^send-reply "(?<text>[\\s\\S]*)"$' },
    });
  });

  afterEach(() => {
    setKeptToolInputs({});
    rmSync(dir, { recursive: true, force: true });
  });

  function session(sendTools = true) {
    const transcriptPath = join(dir, "rollout.jsonl");
    const appends: SessionAppend[] = [];
    const client: SessionClient = {
      async appendSession(_, body) {
        appends.push(body);
        return { supported: true, thoughts: [] };
      },
    };
    const add = (line: unknown) => appendFileSync(transcriptPath, JSON.stringify(line) + "\n");
    const sync = (turnEnd = false) =>
      syncSession({
        dir,
        cwd: dir,
        transcriptPath,
        harness: "codex",
        sessionId: "demo",
        sendTools,
        eventsOf: codexEventsOf,
        files: () => [],
        client,
        turnEnd,
        options: () => ({ document: true }),
      });
    const messages = () => appends.flatMap((body) => body.messages);
    const prose = () => messages().filter((m) => m.role === "assistant" && !m.tool_calls);
    return { add, sync, messages, prose };
  }

  it.each([true, false])(
    "keeps the original reply and its time with sendTools=%s",
    async (sendTools) => {
      const { add, sync, prose, messages } = session(sendTools);
      const text = "hello " + "á".repeat(3100);
      add(
        completed(["/bin/zsh", "-lc", 'send-reply "' + text + '"'], {
          exit_code: 0,
          stdout: "receipt",
        })
      );
      await sync();
      await sync();
      expect(prose()).toEqual([
        { id: expect.any(String), role: "assistant", content: text, timestamp },
      ]);
      expect(messages().filter((m) => m.role === "tool")).toHaveLength(sendTools ? 1 : 0);
      expect(new Set(messages().map((m) => m.id)).size).toBe(messages().length);
    }
  );

  it.each([
    { status: "failed" },
    { status: "declined" },
    { status: "cancelled" },
    { exit_code: 3 },
  ])("never counts an unsuccessful command as spoken (%j)", async (extra) => {
    const { add, sync, prose, messages } = session();
    add(completed('send-reply "never delivered"', extra));
    await sync();
    expect(prose()).toEqual([]);
    expect(messages()[1]).toMatchObject({ role: "tool", is_error: true });
  });

  it("does not expose unrelated commands, unconfigured inputs or output as replies", async () => {
    const { add, sync, prose } = session();
    add(completed('echo "send-reply"', { stdout: 'send-reply "noise"' }));
    await sync();
    setKeptToolInputs({});
    add(completed('send-reply "private"'));
    await sync();
    expect(prose()).toEqual([]);
  });

  it("matches a direct cmd and its result across reads without caching the reply text", async () => {
    const { add, sync, prose } = session(false);
    add(direct('send-reply "hello again"'));
    await sync();
    expect(prose()).toEqual([]);
    expect(readFileSync(join(dir, "session.json"), "utf8")).not.toContain("hello again");
    add(output("Process exited with code 0\nOutput:\nreceipt"));
    await sync();
    expect(prose()).toEqual([
      { id: expect.any(String), role: "assistant", content: "hello again", timestamp },
    ]);
  });

  it("keeps a plain direct call at turn end when the rollout has no result", async () => {
    const { add, sync, prose } = session();
    add(direct('send-reply "plain"'));
    await sync(true);
    expect(prose().map((m) => m.content)).toEqual(["plain"]);
  });

  it("settles a plain command at Stop even with no additional lines", async () => {
    const { add, sync, prose } = session();
    add(direct('send-reply "pending"'));
    await sync();
    await sync(true);
    await sync(true);
    expect(prose().map((m) => m.content)).toEqual(["pending"]);
  });

  it("does not emit a second reply when a completed item follows a direct result", async () => {
    const { add, sync, prose } = session();
    const command = 'send-reply "once"';
    add(direct(command));
    add(output("Process exited with code 0\nOutput:\nExit code: 1"));
    await sync();
    add(completed(command));
    await sync(true);
    expect(prose().map((m) => m.content)).toEqual(["once"]);
  });

  it("discards an explicitly failed exec_command_end even with an output record", async () => {
    const { add, sync, prose } = session();
    add(direct('send-reply "rejected"'));
    add({ type: "event_msg", payload: { type: "exec_command_end", call_id: "c", exit_code: 1 } });
    add(output("error"));
    await sync(true);
    expect(prose()).toEqual([]);
  });

  it("does not turn a failed direct command into a reply", async () => {
    const { add, sync, prose } = session();
    add(direct('send-reply "not sent"'));
    add(output("Process exited with code 2\nOutput:\nrefused"));
    await sync(true);
    expect(prose()).toEqual([]);
  });

  it.each(["completed", "failed"])("defers to a mirrored %s command once", async (status) => {
    const { add, sync, prose } = session();
    const cmd = 'send-reply "once"';
    add(direct(cmd));
    await sync();
    add(completed(cmd, { status }));
    add(output("receipt"));
    await sync(true);
    expect(prose().map((m) => m.content)).toEqual(status === "completed" ? ["once"] : []);
  });
});
