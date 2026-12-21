import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Config } from "./config";
import { NOTE_LEAD, noteCredit, noteDismiss } from "./live";
import { claudeEventsOf } from "./session-events";
import {
  emptySyncState,
  sessionOptions,
  sessionsUnsupported,
  syncSession,
  THOUGHT_QUERY,
} from "./session-sync";
import {
  baseSyncArgs,
  createMockServer,
  createSessionFixture,
  editLine,
  line,
  promptLine,
  replyLine,
} from "./session-sync-test-helpers";

afterEach(() => {
  vi.unstubAllEnvs();
});

interface ForkTurnSpec {
  uuid: string;
  type: "user" | "assistant";
  text: string;
  extra?: object;
}

const forkTurn = ({ uuid, type, text, extra = {} }: ForkTurnSpec) =>
  line({ type, uuid, sessionId: "s1", message: { role: type, content: text }, ...extra });

describe("syncSession", () => {
  it("sends the new lines once, with the session's options on the first append only", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const options = vi.fn(() => ({ thoughts: true }));
    const sync = () => syncSession({ ...baseSyncArgs(s, client), options });
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "Fix parse_quantity." }));
    await sync();
    await sync();
    appendFileSync(s.transcript, editLine({ uuid: "u2", id: "t1" }));
    await sync();
    expect(options).toHaveBeenCalledTimes(1);
    expect(appends.map((a) => a.messages.map((m) => m.id))).toEqual([
      ["u1:0"],
      [],
      ["u2a:0", "u2b:0"],
    ]);
    expect(appends.map((a) => a.state)).toEqual([
      { thought_query: THOUGHT_QUERY },
      undefined,
      { files: [{ path: "units.py", added: 1, removed: 0 }] },
    ]);
    expect(appends.map((a) => a.session)).toEqual([{ thoughts: true }, undefined, undefined]);
  });

  it("looks at the changed files after any tool call, and sends them only when they moved", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const files = vi.fn(() => [{ path: "units.py", added: 1, removed: 0 }]);
    appendFileSync(s.transcript, promptLine({ uuid: "u0", text: "Fix units." }));
    await syncSession({ ...baseSyncArgs(s, client), files });
    expect(files).not.toHaveBeenCalled();
    appendFileSync(s.transcript, editLine({ uuid: "u1", id: "t1", name: "do_it" }));
    await syncSession({ ...baseSyncArgs(s, client), files });
    appendFileSync(s.transcript, editLine({ uuid: "u2", id: "t2", name: "Read" }));
    await syncSession({ ...baseSyncArgs(s, client), files });
    expect(appends.map((a) => a.state)).toEqual([
      { thought_query: THOUGHT_QUERY },
      { files: [{ path: "units.py", added: 1, removed: 0 }] },
      undefined,
    ]);
    expect(files).toHaveBeenCalledTimes(2);
  });

  it("sends no tool calls or output with sendTools: false, but still the files they changed (#7588)", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    appendFileSync(
      s.transcript,
      promptLine({ uuid: "u1", text: "Fix units." }) + editLine({ uuid: "u2", id: "t1" })
    );
    appendFileSync(s.transcript, replyLine({ uuid: "u3", text: "Done." }));
    await syncSession({ ...baseSyncArgs(s, client), sendTools: false });
    expect(appends[0].messages.map((m) => m.id)).toEqual(["u1:0", "u3:0"]);
    expect(appends[0].state?.files).toEqual([{ path: "units.py", added: 1, removed: 0 }]);
  });

  it("keeps a half-written last line for the next sync", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const whole = promptLine({ uuid: "u2", text: "Then K." });
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "Fix it." }) + whole.slice(0, 10));
    await syncSession(baseSyncArgs(s, client));
    appendFileSync(s.transcript, whole.slice(10));
    await syncSession(baseSyncArgs(s, client));
    expect(appends.map((a) => a.messages.map((m) => m.content))).toEqual([
      ["Fix it."],
      ["Then K."],
    ]);
  });

  it("skips a line over the cap and keeps syncing the lines after it (#7658)", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const diagFile = join(s.dir, "..", "diag.jsonl");
    vi.stubEnv("HINDSIGHT_DIAG_FILE", diagFile);
    const sync = () => syncSession({ ...baseSyncArgs(s, client), maxLineBytes: 300_000 });
    const huge = promptLine({ uuid: "u2", text: "z".repeat(1_000_000) });
    const wide = "€é😀".repeat(12_000);
    appendFileSync(
      s.transcript,
      promptLine({ uuid: "u1", text: "Fix it." }) + huge.slice(0, 500_000)
    );
    await sync();
    appendFileSync(s.transcript, huge.slice(500_000) + promptLine({ uuid: "u3", text: wide }));
    await sync();
    appendFileSync(s.transcript, promptLine({ uuid: "u4", text: "Next turn." }));
    await sync();
    expect(appends.map((a) => a.messages.map((m) => m.id))).toEqual([["u1:0"], ["u3:0"], ["u4:0"]]);
    expect(appends[1].messages[0].content === wide).toBe(true);
    const skipped = readFileSync(diagFile, "utf8")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(skipped).toMatchObject([
      {
        event: "session_line_skipped",
        offset: Buffer.byteLength(promptLine({ uuid: "u1", text: "Fix it." })),
        bytes: huge.length - 1,
      },
    ]);
  });

  it("skips a line the harness reader throws on, and records it, instead of stopping there", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const diagFile = join(s.dir, "..", "diag.jsonl");
    vi.stubEnv("HINDSIGHT_DIAG_FILE", diagFile);
    const eventsOf = (l: Record<string, unknown>, at: number) => {
      if (l.uuid === "bad") throw new TypeError("odd line");
      return claudeEventsOf(l, at);
    };
    appendFileSync(
      s.transcript,
      promptLine({ uuid: "bad", text: "x" }) + promptLine({ uuid: "u2", text: "After it." })
    );
    await syncSession({ ...baseSyncArgs(s, client), eventsOf });
    appendFileSync(s.transcript, promptLine({ uuid: "u3", text: "Next." }));
    await syncSession({ ...baseSyncArgs(s, client), eventsOf });
    expect(appends.map((a) => a.messages.map((m) => m.id))).toEqual([["u2:0"], ["u3:0"]]);
    expect(JSON.parse(readFileSync(diagFile, "utf8"))).toMatchObject({
      event: "session_line_unreadable",
      offset: 0,
      error: expect.stringContaining("odd line"),
    });
  });

  it("opens the session again in a new bank when it moves repo, without resending the transcript", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const options = vi.fn(() => ({ thoughts: true }));
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "Fix parse_quantity." }));
    await syncSession({ ...baseSyncArgs(s, client), options, bankId: "coding-agent::a" });
    appendFileSync(s.transcript, editLine({ uuid: "u2", id: "t1" }));
    await syncSession({ ...baseSyncArgs(s, client), options, bankId: "coding-agent::b" });
    await syncSession({ ...baseSyncArgs(s, client), options, bankId: "coding-agent::b" });
    expect(appends.map((a) => a.session)).toEqual([
      { thoughts: true },
      { thoughts: true },
      undefined,
    ]);
    expect(appends.map((a) => a.messages.map((m) => m.id))).toEqual([
      ["u1:0"],
      ["u2a:0", "u2b:0"],
      [],
    ]);
  });

  it("resets ack and filesHash when switching banks", async () => {
    const s = createSessionFixture();
    const firstNote = {
      seq: 5,
      text: "Repo A note.",
      source: { document_id: "conversation:a", quote: "A.", mentioned_at: "2026-10-01T10:00:00Z" },
    };
    const secondNote = {
      seq: 1,
      text: "Repo B note.",
      source: { document_id: "conversation:b", quote: "B.", mentioned_at: "2026-10-01T10:00:00Z" },
    };
    const { client, appends } = createMockServer([
      { supported: true, thoughts: [firstNote] },
      { supported: true, thoughts: [secondNote] },
    ]);
    appendFileSync(s.transcript, editLine({ uuid: "u1", id: "t1" }));
    await syncSession({ ...baseSyncArgs(s, client), bankId: "coding-agent::a" });
    appendFileSync(s.transcript, editLine({ uuid: "u2", id: "t2" }));
    const second = await syncSession({ ...baseSyncArgs(s, client), bankId: "coding-agent::b" });
    expect(appends[0].acked_thought).toBe(0);
    expect(appends[0].state?.files).toEqual([{ path: "units.py", added: 1, removed: 0 }]);
    expect(appends[1].acked_thought).toBe(0);
    expect(appends[1].state?.files).toEqual([{ path: "units.py", added: 1, removed: 0 }]);
    expect(second.notes).toHaveLength(1);
    expect(second.notes[0]).toContain("Repo B note.");
  });

  it("returns new notes rendered for the agent, and acknowledges them on the next append", async () => {
    const s = createSessionFixture();
    const note = {
      seq: 3,
      text: "Before you change units.py: K is 1024.",
      source: {
        document_id: "conversation:old",
        quote: "K is 1024, never 1000.",
        mentioned_at: "2026-10-01T10:00:00Z",
      },
    };
    const { client, appends } = createMockServer([{ supported: true, thoughts: [note] }]);
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "Fix it." }));
    const r = await syncSession(baseSyncArgs(s, client));
    expect(r.notes).toEqual([
      `${NOTE_LEAD.replace("thought:", "thought #3:")} Before you change units.py: K is 1024. Source: a past session (2026-10-01) — "K is 1024, never 1000.". Share it with the user in your next message: "${noteCredit(3)} …" if you did or will do something differently because of it, else "${noteDismiss(3)} …; all clear: …" (or "…; already had it: …", or "…; outdated: …" if it is wrong). Thoughts that changed nothing may share one line: "> Hindsight thoughts #3, #… — …; all clear: …"`,
    ]);
    await syncSession(baseSyncArgs(s, client));
    expect(appends.map((a) => a.acked_thought)).toEqual([0, 3]);
  });

  async function expectHookPromptDeduplicated(input: { text: string; expected: string }) {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    await syncSession({ ...baseSyncArgs(s, client), prompt: { text: input.text } });
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: `${input.text}\n` }));
    await syncSession({ ...baseSyncArgs(s, client), turnEnd: true });
    expect(appends[0].messages.map((m) => [m.role, m.content])).toEqual([["user", input.expected]]);
    expect(appends[1]).toMatchObject({ messages: [], turn_end: true });
  }

  it("sends the prompt from the prompt hook at once, and skips its copy in the transcript", async () => {
    await expectHookPromptDeduplicated({ text: "Fix it.", expected: "Fix it." });
  });

  it("strips a host wrapper from the prompt hook's prompt, and still skips its transcript copy (#7262)", async () => {
    const text = "<side-sessions-event>Side session done.</side-sessions-event>\nFix it.";
    await expectHookPromptDeduplicated({ text, expected: "\nFix it." });
  });

  it("marks a server without sessions, and stops asking it", async () => {
    const s = createSessionFixture();
    const { client } = createMockServer([{ supported: false }]);
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "Fix it." }));
    expect((await syncSession(baseSyncArgs(s, client))).unsupported).toBe(true);
    expect(sessionsUnsupported(s.dir)).toBe(true);
    expect((await syncSession(baseSyncArgs(s, client))).unsupported).toBe(true);
    expect(client.appendSession).toHaveBeenCalledTimes(1);
  });

  it("starts over when the transcript was replaced by a shorter one", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    appendFileSync(
      s.transcript,
      promptLine({ uuid: "u1", text: "Fix it." }) + promptLine({ uuid: "u2", text: "And this." })
    );
    await syncSession(baseSyncArgs(s, client));
    writeFileSync(s.transcript, promptLine({ uuid: "u3", text: "New file." }));
    await syncSession(baseSyncArgs(s, client));
    expect(appends[1].messages.map((m) => m.id)).toEqual(["u3:0"]);
  });

  it("does not send the history a fork or a continuation copied from another session (#7605)", async () => {
    const from = { forkedFrom: { sessionId: "parent", messageUuid: "p" } };
    const cases = [
      forkTurn({ uuid: "c1", type: "user", text: "old question", extra: from }) +
        forkTurn({ uuid: "c2", type: "assistant", text: "old answer", extra: from }),
      forkTurn({ uuid: "c1", type: "user", text: "old question" }) +
        forkTurn({
          uuid: "c2",
          type: "assistant",
          text: "old answer",
          extra: { requestSessionId: "parent" },
        }),
      line({ type: "user", uuid: "c1", sessionId: "old", message: { content: "old question" } }),
    ];
    for (const copied of cases) {
      const s = createSessionFixture();
      const { client, appends } = createMockServer();
      appendFileSync(
        s.transcript,
        copied + forkTurn({ uuid: "n1", type: "user", text: "new question" })
      );
      await syncSession(baseSyncArgs(s, client));
      expect(appends[0].messages.map((m) => m.content)).toEqual(["new question"]);
    }
  });
});

describe("sessionOptions", () => {
  it("saves into the conversation document the plugin always wrote, with its tags and scopes", () => {
    const cfg = {
      retainSessions: true,
      autoInject: "reflect",
      observationScopes: "shared",
      retainTags: ["team:a"],
    } as unknown as Config;
    const o = sessionOptions({
      cfg,
      harness: "claude-code",
      sessionId: "abc",
      bankId: "b",
      cwd: "/tmp/x",
    });
    expect(o).not.toHaveProperty("source");
    expect(o).toMatchObject({
      document_id: "conversation:abc",
      thoughts: false,
      document: true,
      tags: ["team:a", "source:chat", "harness:claude-code"],
      metadata: {
        source: "chat",
        session_id: "abc",
        ref_id: "conversation:abc",
        harness: "claude-code",
      },
      strategy: "conversation",
      observation_scopes: "shared",
    });
    expect(
      sessionOptions({
        cfg: { ...cfg, retainSessions: false },
        harness: "codex",
        sessionId: "x",
        bankId: "b",
        cwd: "/",
      }).document
    ).toBe(false);
    expect(
      sessionOptions({
        cfg: { ...cfg, autoInject: "thoughts" },
        harness: "claude-code",
        sessionId: "x",
        bankId: "b",
        cwd: "/",
      }).thoughts
    ).toBe(true);
  });

  it("starts from an empty state", () => {
    expect(emptySyncState()).toMatchObject({
      offset: 0,
      ack: 0,
      opened: false,
      unsupported: false,
    });
  });

  it("sends the final reply with the turn end, and not again when the transcript catches up", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "Fix it." }));
    const credit = "> 🧠 **From Hindsight memory (live session)** — K is 1024.";
    await syncSession({ ...baseSyncArgs(s, client), turnEnd: true, reply: credit });
    expect(appends[0].messages.map((m) => [m.role, m.content])).toEqual([["user", "Fix it."]]);
    expect(appends[0].turn_end).toBeUndefined();
    expect(appends[1].messages.map((m) => [m.role, m.content])).toEqual([["assistant", credit]]);
    expect(appends[1].turn_end).toBe(true);
    appendFileSync(
      s.transcript,
      replyLine({ uuid: "a1", text: credit }) + promptLine({ uuid: "u2", text: "Thanks." })
    );
    await syncSession(baseSyncArgs(s, client));
    expect(appends[2].messages.map((m) => m.content)).toEqual(["Thanks."]);
  });
});
