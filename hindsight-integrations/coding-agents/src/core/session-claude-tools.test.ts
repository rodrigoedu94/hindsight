import { appendFileSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { claudeEventsOf, type SessionAppend } from "./session-events";
import { syncSession, type SessionClient } from "./session-sync";
import { setKeptToolInputs, setRetainActions } from "./transcript-util";

const line = (o: unknown) => JSON.stringify(o) + "\n";
const dirs: string[] = [];

function session() {
  const dir = mkdtempSync(join(tmpdir(), "claude-tools-"));
  dirs.push(dir);
  const transcript = join(dir, "session.jsonl");
  const appends: SessionAppend[] = [];
  const client: SessionClient = {
    async appendSession(_, body) {
      appends.push(body);
      return { supported: true, thoughts: [] };
    },
  };
  const options = {
    dir,
    cwd: dir,
    transcriptPath: transcript,
    harness: "claude-code",
    sessionId: "s1",
    eventsOf: claudeEventsOf,
    options: () => ({ document: true }),
    files: () => [],
    client,
  };
  return { dir, transcript, appends, options };
}

describe("Claude messages delivered through tools", () => {
  afterEach(() => {
    setKeptToolInputs({});
    setRetainActions(true);
    for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
  });

  const calls = (...blocks: { id: string; name: string; input?: object }[]) =>
    line({
      type: "assistant",
      uuid: "a",
      message: { content: blocks.map((b) => ({ type: "tool_use", ...b })) },
    });
  const results = (...blocks: { tool_use_id: string; content: unknown; is_error?: boolean }[]) =>
    line({
      type: "user",
      uuid: "b",
      message: { content: blocks.map((b) => ({ type: "tool_result", ...b })) },
    });
  const prose = (append: SessionAppend) =>
    append.messages.filter((m) => m.role !== "tool" && m.content).map((m) => [m.role, m.content]);

  it("saves successful memory writes across reads, including text beyond the tool input cap", async () => {
    const { dir, transcript, appends, options } = session();
    const note = "lesson " + "x".repeat(2400) + " in cents";
    const shell = "echo 'keep me' >> /repo/memory/log.md";
    appendFileSync(
      transcript,
      calls(
        { id: "w", name: "Write", input: { file_path: "/repo/memory/lesson.md", content: note } },
        {
          id: "e",
          name: "Edit",
          input: { file_path: "/repo/MEMORY.md", old_string: "was", new_string: "now" },
        },
        { id: "b", name: "Bash", input: { command: shell } }
      )
    );
    await syncSession(options);
    expect(prose(appends[0])).toEqual([]);
    expect(readFileSync(join(dir, "session.json"), "utf8")).not.toContain("lesson");
    appendFileSync(
      transcript,
      results(...["w", "e", "b"].map((tool_use_id) => ({ tool_use_id, content: "ok" })))
    );
    await syncSession(options);
    await syncSession(options);
    expect(appends.flatMap(prose)).toEqual([
      ["assistant", note],
      ["assistant", "now"],
      ["assistant", shell],
    ]);
  });

  it("keeps note content out of the document when action retention is off", async () => {
    setRetainActions(false);
    const { transcript, appends, options } = session();
    appendFileSync(
      transcript,
      calls({
        id: "w",
        name: "Write",
        input: { file_path: "/repo/memory/file.md", content: "private" },
      }) + results({ tool_use_id: "w", content: "ok" })
    );
    await syncSession({ ...options, sendTools: false });
    expect(appends.flatMap(prose)).toEqual([]);
  });

  it("leaves failed notes, ordinary file contents and shell reads out of prose", async () => {
    const { transcript, appends, options } = session();
    appendFileSync(
      transcript,
      calls(
        { id: "w", name: "Write", input: { file_path: "/repo/src/memory.ts", content: "code" } },
        {
          id: "e",
          name: "Edit",
          input: { file_path: "/repo/memories/file.md", new_string: "failed" },
        },
        { id: "b", name: "Bash", input: { command: "cat /repo/memory/log.md" } }
      ) +
        results(
          { tool_use_id: "w", content: "ok" },
          { tool_use_id: "e", content: "error", is_error: true },
          { tool_use_id: "b", content: "secret" }
        )
    );
    await syncSession(options);
    expect(appends.flatMap(prose)).toEqual([]);
  });

  it("extracts a reply from the original input only after delivery, even across reads", async () => {
    setKeptToolInputs({ Bash: { field: "command", match: '^send-reply "(?<text>.*)"$' } });
    const { dir, transcript, appends, options } = session();
    const text = `${"a".repeat(2100)} tail`;
    const send = { id: "send", name: "Bash", input: { command: `send-reply "${text}"` } };
    appendFileSync(transcript, calls(send, { id: "ls", name: "Bash", input: { command: "ls" } }));
    await syncSession(options);
    expect(prose(appends[0])).toEqual([]);
    expect(readFileSync(join(dir, "session.json"), "utf8")).not.toContain(text);
    appendFileSync(
      transcript,
      results({ tool_use_id: "ls", content: "files" }, { tool_use_id: "send", content: "ok" })
    );
    await syncSession(options);
    expect(prose(appends[1])).toEqual([["assistant", text]]);
  });

  it("retries an answer under the same id and ignores failed and unrelated results", async () => {
    const { transcript, appends, options } = session();
    appendFileSync(
      transcript,
      calls({ id: "q", name: "AskUserQuestion" }, { id: "err", name: "AskUserQuestion" }) +
        results(
          { tool_use_id: "q", content: "Yes" },
          { tool_use_id: "err", content: "cancelled", is_error: true },
          { tool_use_id: "x", content: "no" }
        )
    );
    const failing: SessionClient = {
      appendSession: async (id, body, timeout) => {
        await options.client.appendSession(id, body, timeout);
        throw new Error("response lost");
      },
    };
    await expect(syncSession({ ...options, client: failing })).rejects.toThrow("response lost");
    await syncSession(options);
    expect(prose(appends[1])).toEqual([["user", "Yes"]]);
    expect(appends[1].messages).toEqual(appends[0].messages);
  });

  it("forgets a pending reply when the bank changes", async () => {
    setKeptToolInputs({ reply: "text" });
    const { transcript, appends, options } = session();
    appendFileSync(transcript, calls({ id: "id", name: "reply", input: { text: "bank A" } }));
    await syncSession({ ...options, bankId: "A" });
    appendFileSync(transcript, results({ tool_use_id: "id", content: "ok" }));
    await syncSession({ ...options, bankId: "B" });
    expect(prose(appends[1])).toEqual([]);
  });

  it.each([true, false])(
    "keeps replies and decisions once with sendTools=%s",
    async (sendTools) => {
      setKeptToolInputs({ reply: "text" });
      const { transcript, appends, options } = session();
      const sync = () => syncSession({ ...options, sendTools });
      appendFileSync(
        transcript,
        calls(
          { id: "q", name: "AskUserQuestion" },
          { id: "read", name: "Read" },
          { id: "failed", name: "reply", input: { text: "never delivered" } },
          { id: "sent", name: "reply", input: { text: "done" } }
        )
      );
      await sync();
      expect(prose(appends[0])).toEqual([]);
      appendFileSync(
        transcript,
        results(
          { tool_use_id: "read", content: "README.md" },
          { tool_use_id: "q", content: [{ type: "text", text: "Use Oracle Free" }] },
          { tool_use_id: "failed", content: "error", is_error: true },
          { tool_use_id: "sent", content: "ok" }
        )
      );
      await sync();
      expect(prose(appends[1])).toEqual([
        ["user", "Use Oracle Free"],
        ["assistant", "done"],
      ]);
      if (!sendTools) expect(appends.flatMap((a) => a.messages)).toHaveLength(2);
    }
  );
});
