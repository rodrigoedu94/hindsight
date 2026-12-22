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

function mcp(arguments_: unknown, extra: Record<string, unknown> = {}) {
  return completed(undefined, {
    type: "McpToolCall",
    server: "chat",
    tool: "reply",
    arguments: arguments_,
    result: { content: [{ type: "text", text: "receipt" }] },
    ...extra,
  });
}

describe("Codex replies delivered through tools", () => {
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

  it.each(["function_call_output", "custom_tool_call_output"])(
    "sends %s failures with call id, timestamp and bounded output without reply settings",
    async (type) => {
      setKeptToolInputs({});
      const { add, sync, messages } = session();
      const result = "Process exited with code 2\nOutput:\n" + "x".repeat(9000);
      add(direct("test"));
      add({ type: "response_item", timestamp, payload: { type, call_id: "c", output: result } });
      await sync();
      await sync();
      expect(messages()).toHaveLength(2);
      expect(messages()[1]).toMatchObject({
        role: "tool",
        tool_call_id: "c",
        content: result.slice(0, 8000),
        is_error: true,
        timestamp,
      });
    }
  );

  it("keeps structured failures separate from successful output quoting an error", async () => {
    const { add, sync, messages } = session();
    const got = { isError: true, content: [{ type: "text", text: "failure" }] };
    add({
      type: "response_item",
      payload: { type: "function_call_output", call_id: "other", output: got },
    });
    add(output("Process exited with code 0\nOutput:\nExit code: 1"));
    await sync();
    expect(messages()[0]).toMatchObject({ tool_call_id: "other", is_error: true });
    expect(messages()[0].content).toContain("failure");
    expect(messages()[1].is_error).not.toBe(true);
  });

  it("does not mask a later failure or merge different calls with identical output", async () => {
    const { add, sync, messages } = session();
    add(completed("pwd", { stdout: "receipt" }));
    add({ type: "response_item", payload: { ...output("receipt").payload, is_error: true } });
    add({ type: "response_item", payload: { ...output("receipt").payload, call_id: "second" } });
    await sync();
    expect(
      messages()
        .filter((m) => m.role === "tool")
        .map((m) => [m.tool_call_id, !!m.is_error])
    ).toEqual([
      ["c", false],
      ["c", true],
      ["second", false],
    ]);
  });

  it.each([true, false])(
    "keeps one tool result across mirrored reads (completed first: %s)",
    async (first) => {
      const { add, sync, messages } = session();
      const done = completed("pwd", { stdout: "receipt" });
      const result = output("receipt");
      add(first ? done : result);
      await sync();
      add(first ? result : done);
      await sync();
      expect(messages().filter((m) => m.role === "tool")).toHaveLength(1);
    }
  );

  it.each([true, false])(
    "saves completed MCP replies once with sendTools=%s",
    async (sendTools) => {
      setKeptToolInputs({ mcp__chat__reply: "text" });
      const { add, sync, messages, prose } = session(sendTools);
      const text = "x".repeat(2400) + " the answer";
      add(mcp({ text }));
      add(mcp(JSON.stringify({ text: "second" }), { id: "next" }));
      await sync();
      await sync(true);
      expect(prose().map((m) => [m.content, m.timestamp])).toEqual([
        [text, timestamp],
        ["second", timestamp],
      ]);
      if (sendTools) {
        expect(messages()[0].tool_calls?.[0].function.name).toBe("mcp__chat__reply");
        expect(messages()[1]).toMatchObject({
          role: "tool",
          tool_call_id: "c",
          content: "receipt",
        });
      } else expect(messages()).toEqual(prose());
    }
  );

  it.each([
    { status: "failed" },
    { status: "declined" },
    { error: "timeout" },
    { result: { isError: true } },
  ])("keeps an unsuccessful MCP call only as a failed action (%j)", async (extra) => {
    setKeptToolInputs({ mcp__chat__reply: "text" });
    const { add, sync, messages, prose } = session();
    add(mcp({ text: "not delivered" }, extra));
    await sync();
    expect(prose()).toEqual([]);
    expect(messages()[1]).toMatchObject({ role: "tool", is_error: true });
  });

  it("distinguishes servers and drops the code-mode wrapper for an unconfigured MCP action", async () => {
    setKeptToolInputs({ mcp__other__reply: "text" });
    const { add, sync, messages, prose } = session();
    add({
      type: "response_item",
      payload: { type: "custom_tool_call", name: "exec", input: "wrapper" },
    });
    add(mcp({ text: "private" }));
    await sync();
    expect(messages().map((m) => m.role)).toEqual(["assistant", "tool"]);
    expect(prose()).toEqual([]);
  });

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

  it.each([false, true])("settles a plain MCP call across reads (isError=%s)", async (isError) => {
    setKeptToolInputs({ mcp__chat__reply: "text" });
    const { add, sync, prose } = session(false);
    add({
      type: "response_item",
      timestamp,
      payload: {
        type: "function_call",
        name: "mcp__chat__reply",
        call_id: "c",
        arguments: JSON.stringify({ text: "reply" }),
      },
    });
    await sync();
    expect(prose()).toEqual([]);
    add({
      type: "response_item",
      payload: { type: "function_call_output", call_id: "c", output: { isError } },
    });
    await sync();
    expect(prose().map((m) => m.content)).toEqual(isError ? [] : ["reply"]);
    add(mcp({ text: "reply" }, { result: { isError } }));
    await sync(true);
    expect(prose().map((m) => m.content)).toEqual(isError ? [] : ["reply"]);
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

  it.each([
    ["README:\nExit code: 1\n", false],
    ["Process exited with code 2\r\nOutput:\r\nerror", true],
    ['{"isError":true}', true],
    ['{"metadata":{"exit_code":1}}', true],
    ['{"metadata":{"exit_code":0},"output":"Exit code: 2"}', false],
  ] as const)("reads failure only from the envelope for %s", async (body, failed) => {
    const { add, sync, messages, prose } = session();
    add(direct('send-reply "sent"'));
    add(output(body));
    await sync();
    expect(messages().find((m) => m.role === "tool")?.is_error).toBe(failed);
    expect(prose().length).toBe(failed ? 0 : 1);
  });

  it.each([true, false])(
    "keeps an earlier command failure across reads (reply settings: %s)",
    async (configured) => {
      if (!configured) setKeptToolInputs({});
      const { add, sync, messages, prose } = session();
      add(direct('send-reply "rejected"'));
      add({ type: "event_msg", payload: { type: "exec_command_end", call_id: "c", exit_code: 1 } });
      await sync();
      add(output("error"));
      await sync(true);
      expect(messages().filter((m) => m.role === "tool")).toMatchObject([
        { tool_call_id: "c", is_error: true, content: "error" },
      ]);
      expect(prose()).toEqual([]);
    }
  );

  it("applies a failed exit to both mirrors before settling a delivered reply", async () => {
    const { add, sync, prose, messages } = session();
    const cmd = 'send-reply "not delivered"';
    add(direct(cmd));
    add(output("error"));
    add(completed(cmd));
    add({ type: "event_msg", payload: { type: "exec_command_end", call_id: "c", exit_code: 1 } });
    await sync(true);
    expect(messages().filter((m) => m.role === "tool")).toMatchObject([{ is_error: true }]);
    expect(prose()).toEqual([]);
  });

  it("discards an explicitly failed exec_command_end even with an output record", async () => {
    const { add, sync, prose, messages } = session();
    add(direct('send-reply "rejected"'));
    add({ type: "event_msg", payload: { type: "exec_command_end", call_id: "c", exit_code: 1 } });
    add(output("error"));
    await sync(true);
    expect(messages().find((m) => m.role === "tool")?.is_error).toBe(true);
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
