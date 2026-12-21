import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { once } from "node:events";
import { createServer, type IncomingMessage } from "node:http";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { HindsightClient } from "./hindsight";
import type { SessionAppend } from "./session-events";
import { syncSession, type SessionClient } from "./session-sync";
import {
  baseSyncArgs,
  createMockServer,
  createSessionFixture,
  editLine,
  line,
  promptLine,
  replyLine,
} from "./session-sync-test-helpers";

async function readAppendBody(req: IncomingMessage): Promise<SessionAppend> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) chunks.push(chunk as Buffer);
  return JSON.parse(Buffer.concat(chunks).toString("utf8")) as SessionAppend;
}

interface DropServerHandle {
  apiUrl: string;
  appends: SessionAppend[];
  retained: string[];
  droppedIndex: () => number | undefined;
  close: () => Promise<void>;
}

function createAppendRecorder() {
  const retained: string[] = [];
  let known = new Set<string>();
  const record = (append: SessionAppend) => {
    for (const m of append.messages) {
      if (!known.has(m.id) && m.content !== undefined) retained.push(m.content);
    }
    if (append.messages.length) known = new Set(append.messages.map((m) => m.id));
  };
  return { retained, record };
}

async function startDropStopServer(committed: boolean): Promise<DropServerHandle> {
  const appends: SessionAppend[] = [];
  const { retained, record } = createAppendRecorder();
  let droppedAt: number | undefined;
  const endpoint = createServer(async (req, res) => {
    const append = await readAppendBody(req);
    appends.push(append);
    const shouldDrop = droppedAt === undefined && append.turn_end === true;
    if (!shouldDrop || committed) record(append);
    if (shouldDrop) {
      droppedAt = appends.length - 1;
      req.socket.destroy();
      return;
    }
    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ thoughts: [] }));
  });
  endpoint.listen(0, "127.0.0.1");
  await once(endpoint, "listening");
  const address = endpoint.address() as AddressInfo;
  return {
    apiUrl: `http://127.0.0.1:${address.port}`,
    appends,
    retained,
    droppedIndex: () => droppedAt,
    close: async () => {
      endpoint.closeAllConnections();
      await new Promise<void>((resolve) => endpoint.close(() => resolve()));
    },
  };
}

describe("syncSession", () => {
  it("gives identical synthetic final replies distinct ids across turns and keeps retries idempotent", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "First task." }));
    await syncSession({ ...baseSyncArgs(s, client), turnEnd: true, reply: "Done." });
    appendFileSync(s.transcript, promptLine({ uuid: "u2", text: "Second task." }));
    await syncSession({ ...baseSyncArgs(s, client), turnEnd: true, reply: "Done." });
    const replyIds = appends
      .flatMap((a) => a.messages)
      .filter((m) => m.role === "assistant" && m.content === "Done.")
      .map((m) => m.id);
    expect(replyIds[0]).toMatch(/^reply:[0-9a-f]{16}:\d+$/);
    expect(replyIds[1]).toMatch(/^reply:[0-9a-f]{16}:\d+$/);
    expect(replyIds[0]).not.toBe(replyIds[1]);

    // Retrying a failed append at the same offset reuses the exact same reply id.
    const s2 = createSessionFixture();
    const failing: SessionClient = {
      appendSession: vi.fn(async (_, body) => {
        if (body.turn_end) throw new Error("down");
        return { supported: true, thoughts: [] };
      }),
    };
    const retry = createMockServer();
    appendFileSync(s2.transcript, promptLine({ uuid: "u1", text: "Only task." }));
    await expect(
      syncSession({ ...baseSyncArgs(s2, failing), turnEnd: true, reply: "Done." })
    ).rejects.toThrow("down");
    await syncSession({ ...baseSyncArgs(s2, retry.client), turnEnd: true, reply: "Done." });
    const firstAttempt = vi
      .mocked(failing.appendSession)
      .mock.calls.find(([, body]) => body.turn_end)?.[1]
      .messages.find((m) => m.role === "assistant")?.id;
    const secondAttempt = retry.appends[0].messages.find((m) => m.role === "assistant")?.id;
    expect(secondAttempt).toBe(firstAttempt);
  });

  it.each([true, false])(
    "replays a Stop append over HTTP before ingesting new transcript lines (first request committed: %s)",
    async (committed) => {
      const s = createSessionFixture();
      const srv = await startDropStopServer(committed);
      try {
        const client = new HindsightClient({ apiUrl: srv.apiUrl, bank: "test-bank" });
        const input = { ...baseSyncArgs(s, client), bankId: "test-bank", endpoint: srv.apiUrl };
        const stop = { ...input, stopId: "ending-1", turnEnd: true, reply: "Done." };
        appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "First task." }));
        await expect(syncSession(stop)).rejects.toThrow();
        const droppedIndex = srv.droppedIndex();
        expect(droppedIndex).toBeDefined();
        const firstStop = srv.appends[droppedIndex!];
        const stateFile = join(s.dir, "session.json");
        const staged = existsSync(stateFile) ? readFileSync(stateFile, "utf8") : "";
        expect(staged).not.toContain("Done.");
        expect(staged).not.toContain("First task.");
        appendFileSync(
          s.transcript,
          replyLine({ uuid: "transcript-copy", text: "Done." }) +
            Array.from({ length: 205 }, (_, i) =>
              promptLine({ uuid: `next-${i}`, text: `Prompt ${i}` })
            ).join("")
        );
        await syncSession(input);
        await syncSession(stop);
        expect(srv.retained.filter((text) => text === "Done.")).toHaveLength(1);
        expect(srv.appends[droppedIndex! + 1]).toEqual(firstStop);
        expect(
          srv.appends.flatMap((body) => body.messages).some((m) => m.id === "transcript-copy:0")
        ).toBe(false);
        expect(srv.retained).toHaveLength(207);
        expect(JSON.parse(readFileSync(stateFile, "utf8"))).not.toHaveProperty("pendingStop");
        expect(srv.appends.filter((body) => body.turn_end)).toHaveLength(2);

        // Equal text in a genuinely new turn remains a different reply.
        await syncSession({ ...stop, stopId: "ending-2" });
        expect(srv.retained.filter((text) => text === "Done.")).toHaveLength(2);
      } finally {
        await srv.close();
      }
    }
  );

  it("deduplicates repeated Stop calls for the same turn before and after transcript flush", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const stop = { ...baseSyncArgs(s, client), turnEnd: true, reply: "Done." };
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "First task." }));
    await syncSession(stop);
    await syncSession(stop);
    appendFileSync(s.transcript, replyLine({ uuid: "a1", text: "Done." }));
    await syncSession(stop);
    const replies = appends.flatMap((a) => a.messages).filter((m) => m.role === "assistant");
    expect(replies).toHaveLength(1);
    expect(appends.filter((a) => a.turn_end)).toHaveLength(1);
  });

  it("deduplicates repeated Stop calls when the transcript already contained the final reply", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const stop = { ...baseSyncArgs(s, client), turnEnd: true, reply: "Done." };
    appendFileSync(
      s.transcript,
      promptLine({ uuid: "u1", text: "First task." }) + replyLine({ uuid: "a1", text: "Done." })
    );
    await syncSession(stop);
    await syncSession(stop);
    const replies = appends.flatMap((a) => a.messages).filter((m) => m.role === "assistant");
    expect(replies.map((m) => m.id)).toEqual(["a1:0"]);
    expect(appends.filter((a) => a.turn_end)).toHaveLength(1);
  });

  it("preserves identical replies across two turns without a transcript while deduplicating same-turn Stop replays", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const noTranscript = { ...baseSyncArgs(s, client), transcriptPath: undefined };
    await syncSession({ ...noTranscript, prompt: { text: "First question" } });
    await syncSession({ ...noTranscript, turnEnd: true, reply: "Done." });
    await syncSession({ ...noTranscript, turnEnd: true, reply: "Done." });
    await syncSession({ ...noTranscript, prompt: { text: "Second question" } });
    await syncSession({ ...noTranscript, turnEnd: true, reply: "Done." });
    const replies = appends.flatMap((a) => a.messages).filter((m) => m.role === "assistant");
    expect(replies.map((m) => m.content)).toEqual(["Done.", "Done."]);
    expect(new Set(replies.map((m) => m.id)).size).toBe(2);
  });

  it("resumes after two saved batches when the server only retains the latest 200 ids", async () => {
    const s = createSessionFixture();
    const ids = Array.from({ length: 401 }, (_, i) => "p" + i);
    appendFileSync(
      s.transcript,
      ids.map((id) => promptLine({ uuid: id, text: "ação " + id })).join("")
    );
    const saved: string[] = [];
    const appends: SessionAppend[] = [];
    const client: SessionClient = {
      async appendSession(_, body) {
        appends.push(body);
        if (appends.length === 3) throw new Error("down");
        const recent = new Set(saved.slice(-200));
        for (const message of body.messages) {
          if (!recent.has(message.id)) saved.push(message.id);
        }
        return { supported: true, thoughts: [{ seq: 3, text: "undelivered" }] };
      },
    };
    const sync = () => syncSession({ ...baseSyncArgs(s, client), turnEnd: true });
    await expect(sync()).rejects.toThrow("down");
    expect(saved).toHaveLength(400);
    const result = await sync();
    expect(saved).toHaveLength(401);
    expect(saved).toEqual(ids.map((id) => id + ":0"));
    expect(appends.map((body) => body.messages.length)).toEqual([200, 200, 1, 1]);
    expect(appends[3].session).toBeUndefined();
    expect(appends[3]).toMatchObject({ turn_end: true, acked_thought: 0 });
    expect(result.notes).toHaveLength(1);
    await sync();
    expect(appends[4]).toMatchObject({ messages: [], acked_thought: 3 });
  });

  it("resumes inside a line when new lines arrive and keeps file changes for the last append", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const transcript = line({
      type: "assistant",
      uuid: "a",
      message: {
        content: Array.from({ length: 201 }, (_, i) => ({ type: "text", text: "response " + i })),
      },
    });
    appendFileSync(s.transcript, editLine({ uuid: "e", id: "tool" }) + transcript);
    const sync = () => syncSession({ ...baseSyncArgs(s, client), sendTools: false, turnEnd: true });
    vi.mocked(client.appendSession)
      .mockResolvedValueOnce({ supported: true, thoughts: [] })
      .mockRejectedValueOnce(new Error("down"));
    await expect(sync()).rejects.toThrow("down");
    appendFileSync(s.transcript, promptLine({ uuid: "p", text: "next" }));
    await sync();
    expect(appends[0].messages.map((m) => m.id)).toEqual(["a:200", "p:0"]);
    expect(appends[0].state?.files).toEqual(baseSyncArgs(s, client).files());
    await sync();
    expect(appends[1].messages).toEqual([]);
  });

  it("keeps hook messages pending and suppresses their transcript copies only after delivery", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const history = Array.from({ length: 199 }, (_, i) =>
      promptLine({ uuid: "p" + i, text: "past " + i })
    );
    appendFileSync(s.transcript, history.join(""));
    const sync = () =>
      syncSession({
        ...baseSyncArgs(s, client),
        prompt: { text: "Question" },
        turnEnd: true,
        reply: "Done",
      });
    vi.mocked(client.appendSession)
      .mockResolvedValueOnce({ supported: true, thoughts: [] })
      .mockRejectedValueOnce(new Error("down"));
    await expect(sync()).rejects.toThrow("down");
    await sync();
    expect(appends[0].messages.map((m) => m.content)).toEqual(["Done"]);
    appendFileSync(
      s.transcript,
      promptLine({ uuid: "new", text: "Question" }) + replyLine({ uuid: "end", text: "Done" })
    );
    await syncSession(baseSyncArgs(s, client));
    expect(appends[1].messages).toEqual([]);
  });

  it("does not apply an interrupted batch position to a shorter replacement transcript", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    appendFileSync(
      s.transcript,
      Array.from({ length: 201 }, (_, i) => promptLine({ uuid: "p" + i, text: "old" })).join("")
    );
    vi.mocked(client.appendSession)
      .mockResolvedValueOnce({ supported: true, thoughts: [] })
      .mockRejectedValueOnce(new Error("down"));
    await expect(syncSession(baseSyncArgs(s, client))).rejects.toThrow("down");
    writeFileSync(s.transcript, promptLine({ uuid: "replacement", text: "new" }));
    await syncSession(baseSyncArgs(s, client));
    expect(appends[0].messages.map((m) => m.id)).toEqual(["replacement:0"]);
  });

  it("does not move past lines a failed append did not deliver", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const failing: SessionClient = {
      appendSession: vi.fn(async () => Promise.reject(new Error("down"))),
    };
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "Fix it." }));
    await expect(syncSession(baseSyncArgs(s, failing))).rejects.toThrow("down");
    await syncSession(baseSyncArgs(s, client));
    expect(appends[0].messages.map((m) => m.id)).toEqual(["u1:0"]);
  });

  it.each([false, true])(
    "reuses an unconfirmed prompt id when its transcript arrives (committed: %s)",
    async (committed) => {
      const s = createSessionFixture();
      const { client } = createMockServer();
      const args = baseSyncArgs(s, client);
      const text = "Only this request";
      const stored = new Map<string, string>();
      let dropped = false;
      vi.mocked(client.appendSession).mockImplementation(async (_id, body) => {
        if (dropped || committed) {
          for (const m of body.messages) stored.set(m.id, m.content!);
        }
        if (!dropped) {
          dropped = true;
          throw new Error("lost response");
        }
        return { supported: true, thoughts: [] };
      });
      await expect(syncSession({ ...args, prompt: { text } })).rejects.toThrow("lost response");
      const firstId = vi.mocked(client.appendSession).mock.calls[0][1].messages[0].id;
      expect(firstId).toMatch(/^prompt:/);
      const disk = () => readFileSync(join(s.dir, "session.json"), "utf8");
      expect(disk()).not.toContain(text);
      expect(JSON.parse(disk())).toMatchObject({ offset: 0, prompts: [], opened: false });
      appendFileSync(s.transcript, promptLine({ uuid: "copy", text: text + "\n" }));
      await syncSession(args);
      expect([...stored.entries()]).toEqual([[firstId, text]]);
      expect(JSON.parse(disk())).not.toHaveProperty("pendingPrompts");
      appendFileSync(s.transcript, promptLine({ uuid: "new", text }));
      await syncSession(args);
      expect([...stored.keys()]).toEqual([firstId, "new:0"]);
    }
  );

  it("keeps confirmed batches when staging a prompt and never claims an earlier identical line", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const history = Array.from({ length: 201 }, (_, i) =>
      promptLine({ uuid: "p" + i, text: "again" })
    );
    appendFileSync(s.transcript, history.join(""));
    vi.mocked(client.appendSession)
      .mockResolvedValueOnce({ supported: true, thoughts: [] })
      .mockRejectedValueOnce(new Error("lost final batch"));
    const args = baseSyncArgs(s, client);
    await expect(syncSession({ ...args, prompt: { text: "again" } })).rejects.toThrow(
      "lost final batch"
    );
    const initial = vi.mocked(client.appendSession).mock.calls[1][1].messages;
    expect(initial).toHaveLength(2);
    appendFileSync(s.transcript, promptLine({ uuid: "copy", text: "again" }));
    await syncSession(args);
    expect(appends[0].messages.map((m) => m.id)).toEqual(["p200:0", initial[1].id]);
  });

  it("distinguishes repeated prompt hooks from retries before the transcript advances", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const syncEvent = (input: { eventId: string }) =>
      syncSession({ ...baseSyncArgs(s, client), prompt: { text: "Again", eventId: input.eventId } });
    vi.mocked(client.appendSession).mockRejectedValueOnce(new Error("lost"));
    await expect(syncEvent({ eventId: "first" })).rejects.toThrow("lost");
    await syncEvent({ eventId: "first" });
    await syncEvent({ eventId: "second" });
    const original = vi.mocked(client.appendSession).mock.calls[0][1].messages[0].id;
    expect(appends[0].messages[0].id).toBe(original);
    expect(appends[1].messages[0].id).not.toBe(original);
    appendFileSync(
      s.transcript,
      promptLine({ uuid: "one", text: "Again" }) + promptLine({ uuid: "two", text: "Again" })
    );
    await syncSession(baseSyncArgs(s, client));
    expect(appends[2].messages).toEqual([]);
  });

  it("keeps identical replies in different turns even after an interrupted first append", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const args = { ...baseSyncArgs(s, client), turnEnd: true, reply: "Done." };
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "First" }));
    vi.mocked(client.appendSession).mockRejectedValueOnce(new Error("lost"));
    await expect(syncSession(args)).rejects.toThrow("lost");
    appendFileSync(
      s.transcript,
      replyLine({ uuid: "a1", text: "Done." }) + promptLine({ uuid: "u2", text: "Second" })
    );
    await syncSession(args);
    const answers = appends.flatMap((a) => a.messages).filter((m) => m.role === "assistant");
    expect(answers.map((m) => m.content)).toEqual(["Done.", "Done."]);
    expect(new Set(answers.map((m) => m.id)).size).toBe(2);
  });

  it("distinguishes a new prompt after an intervening reply from a lost hook response", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const args = { ...baseSyncArgs(s, client), prompt: { text: "Continue" } };
    vi.mocked(client.appendSession).mockRejectedValueOnce(new Error("lost"));
    await expect(syncSession(args)).rejects.toThrow("lost");
    const firstId = vi.mocked(client.appendSession).mock.calls[0][1].messages[0].id;
    appendFileSync(
      s.transcript,
      promptLine({ uuid: "copy", text: "Continue" }) + replyLine({ uuid: "a1", text: "Part 1" })
    );
    await syncSession(args);
    const prompts = appends[0].messages.filter((m) => m.role === "user");
    expect(prompts).toHaveLength(2);
    expect(prompts[0].id).toBe(firstId);
    expect(prompts[1].id).not.toBe(firstId);
  });

  it.each([false, true])(
    "reuses the same id when a hook repeats at the same offset after a lost response without merging a later identical prompt or reply (committed: %s)",
    async (committed) => {
      const s = createSessionFixture();
      const { client } = createMockServer();
      const args = { ...baseSyncArgs(s, client), bankId: "one", endpoint: "https://first.invalid" };
      const text = "Repeat this";
      const stored: [string, string][] = [];
      const tracking: SessionClient = {
        appendSession: vi.fn(async (_id, body) => {
          for (const m of body.messages) stored.push([m.id, m.content ?? ""]);
          return { supported: true, thoughts: [] };
        }),
      };
      const lost: SessionClient = {
        appendSession: async (...params) => {
          if (committed) await tracking.appendSession(...params);
          throw new Error("lost");
        },
      };
      await expect(syncSession({ ...args, prompt: { text }, client: lost })).rejects.toThrow(
        "lost"
      );
      await syncSession({ ...args, prompt: { text }, client: tracking });
      appendFileSync(
        s.transcript,
        promptLine({ uuid: "copy", text }) + replyLine({ uuid: "a1", text: "Same reply" })
      );
      await syncSession({ ...args, client: tracking });
      const uniqueIds = new Set(stored.filter(([, c]) => c === text).map(([id]) => id));
      expect(uniqueIds.size).toBe(1);
      appendFileSync(
        s.transcript,
        promptLine({ uuid: "next", text }) + replyLine({ uuid: "a2", text: "Same reply" })
      );
      await syncSession({ ...args, client: tracking });
      expect(
        stored
          .filter(([, c]) => c === text)
          .map(([id]) => id)
          .at(-1)
      ).toBe("next:0");
      expect(stored.filter(([, c]) => c === "Same reply").map(([id]) => id)).toEqual([
        "a1:0",
        "a2:0",
      ]);
    }
  );

  it("does not double-count a confirmed prompt event when replayed before the transcript arrives", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const args = { ...baseSyncArgs(s, client), prompt: { text: "Repeat this", eventId: "evt-1" } };
    await syncSession(args);
    await syncSession(args);
    appendFileSync(s.transcript, promptLine({ uuid: "copy", text: "Repeat this" }));
    await syncSession(baseSyncArgs(s, client));
    appendFileSync(s.transcript, promptLine({ uuid: "new", text: "Repeat this" }));
    await syncSession(baseSyncArgs(s, client));
    const ids = appends.flatMap((a) => a.messages.map((m) => m.id));
    expect(ids).toEqual(["prompt:" + ids[0].split(":")[1] + ":evt-1", "new:0"]);
  });
});
