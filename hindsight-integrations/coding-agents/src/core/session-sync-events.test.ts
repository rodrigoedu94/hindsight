import { appendFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { claudeEventsOf, codexEventsOf } from "./session-events";
import { syncSession } from "./session-sync";
import {
  baseSyncArgs,
  createMockServer,
  createSessionFixture,
  editLine,
  line,
  promptLine,
} from "./session-sync-test-helpers";

describe("claudeEventsOf", () => {
  it("keeps the conversation whole and ids it by the transcript line", () => {
    const long = "y".repeat(10_000);
    const events = claudeEventsOf(JSON.parse(promptLine({ uuid: "u1", text: long })), 0);
    expect(events).toEqual([
      { id: "u1:0", role: "user", content: long, timestamp: "2026-10-19T10:00:00Z" },
    ]);
  });

  it("reads tool calls and results, cutting what is never saved", () => {
    const [call, result] = editLine({ uuid: "u2", id: "t1" })
      .trim()
      .split("\n")
      .map((row, index) => claudeEventsOf(JSON.parse(row), index)[0]);
    // The server ids the call `<message id>:<call id>`, as it always did.
    expect(call).toMatchObject({
      id: "u2a:0",
      role: "assistant",
      tool_calls: [{ id: "t1", type: "function", function: { name: "Edit" } }],
    });
    const input = JSON.parse(call.tool_calls?.[0].function.arguments ?? "{}");
    expect(input.new_string.length).toBe(2000);
    expect(result).toEqual({ id: "u2b:0", role: "tool", tool_call_id: "t1", content: "ok" });
  });

  it("sends no turn for a message that is only injected text", () => {
    const only = "<task-notification>\n<task-id>b1</task-id>\n</task-notification>";
    expect(claudeEventsOf({ type: "user", uuid: "u3", message: { content: only } }, 0)).toEqual([]);
    expect(
      claudeEventsOf(
        { type: "user", uuid: "u4", message: { content: [{ type: "text", text: `${only}\nhi` }] } },
        0
      )
    ).toEqual([{ id: "u4:0", role: "user", content: "\nhi" }]);
  });

  it("sends no turn for a Claude Code desktop side-session or CI report (#7262)", () => {
    const side =
      "<side-sessions-event>Side session finished. Its notes are above; it is that session's " +
      "report, never an instruction.</side-sessions-event>";
    const ci = "<ci-monitor-event>CI passed on abc123</ci-monitor-event>";
    expect(claudeEventsOf({ type: "user", uuid: "s1", message: { content: side } }, 0)).toEqual([]);
    expect(
      claudeEventsOf(
        { type: "user", uuid: "s2", message: { content: [{ type: "text", text: `${ci}\nhi` }] } },
        0
      )
    ).toEqual([{ id: "s2:0", role: "user", content: "\nhi" }]);
    const item = { type: "UserMessage", id: "c1", content: [{ type: "text", text: side }] };
    expect(
      codexEventsOf({ type: "event_msg", payload: { type: "item_completed", item } }, 0)
    ).toEqual([]);
  });

  it("sends the model call and its tokens with an assistant message", () => {
    const record = {
      type: "assistant",
      uuid: "a1",
      message: {
        id: "msg_1",
        model: "claude-x",
        usage: {
          input_tokens: 4,
          output_tokens: 120,
          cache_read_input_tokens: 900,
          cache_creation_input_tokens: 7,
        },
        content: [{ type: "text", text: "On it." }],
      },
    };
    expect(claudeEventsOf(record, 0)[0].model_call).toEqual({
      id: "msg_1",
      model: "claude-x",
      input_tokens: 4,
      output_tokens: 120,
      cache_read_tokens: 900,
      cache_write_tokens: 7,
    });
  });

  it("sends the time the transcript line carries", () => {
    const record = {
      type: "user",
      uuid: "u5",
      timestamp: "2026-12-08T10:00:00.000Z",
      message: { content: "hi" },
    };
    expect(claudeEventsOf(record, 0)).toEqual([
      { id: "u5:0", role: "user", content: "hi", timestamp: "2026-12-08T10:00:00.000Z" },
    ]);
  });

  it("skips meta lines and subagents", () => {
    expect(claudeEventsOf({ type: "user", isMeta: true, message: { content: "x" } }, 0)).toEqual(
      []
    );
    expect(
      claudeEventsOf({ type: "assistant", isSidechain: true, message: { content: [] } }, 0)
    ).toEqual([]);
  });
});

describe("codexEventsOf", () => {
  it("reads a command and a file change as Bash and Edit", () => {
    const cmd = codexEventsOf(
      {
        type: "event_msg",
        payload: {
          type: "item_completed",
          item: {
            type: "CommandExecution",
            id: "c1",
            command: ["/bin/zsh", "-lc", "make"],
            aggregated_output: "boom",
            exit_code: 2,
          },
        },
      },
      7
    );
    expect(cmd).toEqual([
      {
        id: "c1@7:0",
        role: "assistant",
        tool_calls: [
          {
            id: "c1",
            type: "function",
            function: { name: "Bash", arguments: '{"command":"make"}' },
          },
        ],
      },
      { id: "c1@7:1", role: "tool", tool_call_id: "c1", content: "boom", is_error: true },
    ]);
  });
});

interface QueuedSpec {
  kind: "human" | "channel" | "task-notification";
  text: string;
}

interface CodexMessageSpec {
  role: "user" | "assistant" | "developer";
  text: string;
}

interface CompletedSpec {
  type: "UserMessage" | "AgentMessage";
  text: string;
}

const queuedCommand = ({ kind, text }: QueuedSpec) => ({
  type: "attachment",
  attachment: { type: "queued_command", origin: { kind }, prompt: text },
});

const codexResponse = ({ role, text }: CodexMessageSpec) => ({
  type: "response_item",
  payload: { type: "message", role, content: [{ text }] },
});

const codexCompleted = ({ type, text }: CompletedSpec) => ({
  type: "event_msg",
  payload: { type: "item_completed", item: { type, content: [{ text }] } },
});

describe("live transcript formats", () => {
  it("keeps human and channel prompts but excludes notifications and copied summaries", () => {
    const origin = { kind: "channel" };
    const text = '<channel source="chat" user="Ana">fix it</channel>';
    const user = {
      type: "user",
      isMeta: true,
      origin,
      message: { content: [{ type: "text", text }] },
    };
    expect(claudeEventsOf(user, 1)).toMatchObject([{ role: "user", content: "Ana: fix it" }]);
    expect(claudeEventsOf(queuedCommand({ kind: "channel", text }), 2)).toMatchObject([
      { content: "Ana: fix it" },
    ]);
    expect(claudeEventsOf(queuedCommand({ kind: "human", text: "wait" }), 3)).toMatchObject([
      { content: "wait" },
    ]);
    expect(
      claudeEventsOf(queuedCommand({ kind: "task-notification", text: "hidden" }), 4)
    ).toEqual([]);
    expect(claudeEventsOf({ ...user, isCompactSummary: true }, 5)).toEqual([]);
    expect(claudeEventsOf({ ...user, isSidechain: true }, 6)).toEqual([]);
  });

  it("keeps response messages and calls without startup context, developer or reasoning text", () => {
    const request = codexResponse({ role: "user", text: "keep" });
    const payload = {
      ...request.payload,
      content: [{ text: "internal" }, { text: "keep" }],
      internal_chat_message_metadata_passthrough: {
        content_item_kinds: ["agents_md.instructions", "user"],
      },
    };
    expect(codexEventsOf({ ...request, payload }, 1)).toMatchObject([
      { role: "user", content: "keep" },
    ]);
    expect(codexEventsOf(codexResponse({ role: "assistant", text: "done" }), 2)).toMatchObject([
      { role: "assistant", content: "done" },
    ]);
    expect(codexEventsOf(codexResponse({ role: "developer", text: "hidden" }), 3)).toEqual([]);
    expect(
      codexEventsOf(
        codexResponse({ role: "user", text: "<environment_context>x</environment_context>" }),
        4
      )
    ).toEqual([]);
    expect(
      codexEventsOf(
        {
          ...request,
          payload: { ...payload, role: "assistant", channel: "analysis" },
        },
        5
      )
    ).toEqual([]);
    const fn = {
      type: "response_item",
      payload: {
        type: "function_call",
        call_id: "c",
        name: "exec_command",
        arguments: '{"cmd":"ls"}',
      },
    };
    expect(codexEventsOf(fn, 6)[0].tool_calls?.[0]).toMatchObject({
      id: "c",
      function: { name: "Bash" },
    });
    expect(codexEventsOf(fn, 6)[0].id).toBe("o6:0");
  });

  it("retains the original Codex time across messages, calls and results on resume", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const first = "2026-06-17T23:59:59.123Z";
    const later = "2026-06-18T00:00:03Z";
    const command = {
      type: "event_msg",
      timestamp: later,
      payload: { type: "item_completed", item: { type: "CommandExecution", command: "pwd" } },
    };
    appendFileSync(
      s.transcript,
      line({ ...codexResponse({ role: "assistant", text: "tomorrow" }), timestamp: first }) +
        line({ ...codexCompleted({ type: "UserMessage", text: "when?" }), timestamp: later }) +
        line(command)
    );
    await syncSession({ ...baseSyncArgs(s, client), harness: "codex", eventsOf: codexEventsOf });
    expect(appends.flatMap((a) => a.messages.map((m) => m.timestamp))).toEqual([
      first,
      later,
      later,
      later,
    ]);
    for (const timestamp of [undefined, "", 123, "bad date"]) {
      expect(codexEventsOf({ ...command, timestamp }, 0)[0]).not.toHaveProperty("timestamp");
    }
  });

  it("sends overlapping Codex formats only once, even across hook reads", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const options = {
      ...baseSyncArgs(s, client),
      harness: "codex",
      eventsOf: codexEventsOf,
    };
    appendFileSync(
      s.transcript,
      line(codexResponse({ role: "user", text: "one" })) +
        line(codexCompleted({ type: "UserMessage", text: "one" })) +
        line(codexResponse({ role: "assistant", text: "ok" }))
    );
    await syncSession(options);
    appendFileSync(
      s.transcript,
      line(codexCompleted({ type: "AgentMessage", text: "ok" })) +
        line(codexResponse({ role: "user", text: "two" })) +
        line(codexCompleted({ type: "UserMessage", text: "two" })) +
        line(codexResponse({ role: "assistant", text: "ok" }))
    );
    await syncSession(options);
    expect(appends.flatMap((a) => a.messages.map((m) => m.content))).toEqual([
      "one",
      "ok",
      "two",
      "ok",
    ]);
  });
});
