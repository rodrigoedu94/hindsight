// Updated 2026-12-28 15:55 UTC by Codex Astra (LIN-656).
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { sessionsUnsupported, syncSession } from "./session-sync";
import {
  baseSyncArgs,
  createMockServer,
  createSessionFixture,
  promptLine,
  replyLine,
} from "./session-sync-test-helpers";

describe("syncSession", () => {
  it("stops when access is revoked between batches and resumes after the last confirmation", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const args = baseSyncArgs(s, client);
    const ids = Array.from({ length: 201 }, (_, i) => `u${i}`);
    writeFileSync(s.transcript, ids.map((uuid) => promptLine({ uuid, text: uuid })).join(""));
    const canSend = vi.fn(() => false).mockReturnValueOnce(true);

    await syncSession({ ...args, canSend });
    expect(appends).toHaveLength(1);
    expect(appends[0].messages).toHaveLength(200);
    await syncSession({ ...args, canSend: () => true });
    expect(appends[1].session).toBeUndefined();
    expect(appends.flatMap((a) => a.messages.map((m) => m.id))).toEqual(ids.map((id) => `${id}:0`));
  });

  it.each(["bankId", "endpoint"] as const)(
    "does not replay an unconfirmed prompt into a different %s",
    async (key) => {
      const s = createSessionFixture();
      const { client, appends } = createMockServer();
      const args = { ...baseSyncArgs(s, client), bankId: "one", endpoint: "first" };
      vi.mocked(client.appendSession).mockRejectedValueOnce(new Error("lost"));
      await expect(syncSession({ ...args, prompt: { text: "Same" } })).rejects.toThrow("lost");
      appendFileSync(s.transcript, promptLine({ uuid: "fresh", text: "Same" }));
      await syncSession({ ...args, [key]: "other" });
      expect(appends[0].messages.map((m) => m.id)).toEqual(["fresh:0"]);
    }
  );

  it("isolates colliding normalized session ids and accounts in a shared state dir while preserving retries", async () => {
    const s = createSessionFixture();
    const { client } = createMockServer();
    const first = {
      ...baseSyncArgs(s, client),
      sessionId: "collision.b",
      bankId: "one",
      endpoint: "https://first.invalid",
      account: "secret-account-alpha",
    };
    const text = "Repeat this";
    const calls: { session: string; id: string }[] = [];
    vi.mocked(client.appendSession).mockImplementation(async (sessionId, body) => {
      for (const m of body.messages) calls.push({ session: sessionId, id: m.id });
      if (calls.length === 1) throw new Error("lost");
      return { supported: true, thoughts: [] };
    });
    await expect(syncSession({ ...first, prompt: { text } })).rejects.toThrow("lost");
    const stateJson = readFileSync(join(s.dir, "session.json"), "utf8");
    expect(stateJson).not.toContain("secret-account-alpha");
    expect(stateJson).not.toContain("collision.b");
    expect(stateJson).not.toContain(text);

    const otherTranscript = join(s.dir, "other.jsonl");
    writeFileSync(otherTranscript, promptLine({ uuid: "new-session", text }));
    await syncSession({ ...first, sessionId: "collision:b", transcriptPath: otherTranscript });

    const accountTranscript = join(s.dir, "account.jsonl");
    writeFileSync(accountTranscript, promptLine({ uuid: "new-account", text }));
    await syncSession({
      ...first,
      account: "secret-account-beta",
      transcriptPath: accountTranscript,
    });

    appendFileSync(s.transcript, promptLine({ uuid: "orig-copy", text }));
    await syncSession(first);

    expect(calls[1]).toEqual({ session: "collision:b", id: "new-session:0" });
    expect(calls[2]).toEqual({ session: "collision.b", id: "new-account:0" });
    expect(calls[3]).toEqual({ session: "collision.b", id: calls[0].id });
  });

  it("isolates unconfirmed Stop replies across accounts and colliding session ids", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const stopArgs = {
      ...baseSyncArgs(s, client),
      sessionId: "stop.b",
      bankId: "one",
      endpoint: "https://first.invalid",
      account: "acct-a",
      turnEnd: true,
      reply: "Done.",
      stopId: "stop-1",
    };
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "First" }));
    vi.mocked(client.appendSession)
      .mockResolvedValueOnce({ supported: true, thoughts: [] })
      .mockRejectedValueOnce(new Error("lost stop"));
    await expect(syncSession(stopArgs)).rejects.toThrow("lost stop");
    const otherTranscript = join(s.dir, "other-stop.jsonl");
    writeFileSync(
      otherTranscript,
      promptLine({ uuid: "u2", text: "Other" }) + replyLine({ uuid: "a2", text: "Done." })
    );
    await syncSession({ ...stopArgs, sessionId: "stop:b", transcriptPath: otherTranscript });
    await syncSession({ ...stopArgs, account: "acct-b", transcriptPath: otherTranscript });
    const otherIds = appends.flatMap((a) => a.messages.map((m) => m.id));
    expect(otherIds).toEqual(["u2:0", "a2:0", "u2:0", "a2:0"]);
    expect(JSON.parse(readFileSync(join(s.dir, "session.json"), "utf8"))).toHaveProperty(
      "pendingStop"
    );
  });

  it.each(["bankId", "endpoint"] as const)(
    "does not replay or block on an unconfirmed pendingStop across %s",
    async (key) => {
      const s = createSessionFixture();
      const { client, appends } = createMockServer();
      const stopArgs = {
        ...baseSyncArgs(s, client),
        sessionId: "stop-scope",
        bankId: "bank-a",
        endpoint: "https://first.invalid",
        account: "acct-a",
        turnEnd: true,
        reply: "Done.",
      };
      appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "First" }));
      vi.mocked(client.appendSession)
        .mockResolvedValueOnce({ supported: true, thoughts: [] })
        .mockRejectedValueOnce(new Error("lost stop"));
      await expect(syncSession(stopArgs)).rejects.toThrow("lost stop");

      appendFileSync(s.transcript, promptLine({ uuid: "u2", text: "Second" }));
      await syncSession({ ...stopArgs, [key]: "other-target", reply: "Other reply." });
      const contents = appends.flatMap((a) => a.messages.map((m) => m.content));
      expect(contents).not.toContain("Done.");
      expect(contents).toEqual(["Second", "Other reply."]);
    }
  );

  it.each([
    { label: "colliding session id", patch: { sessionId: "unsup:b" } },
    { label: "account", patch: { account: "acct-b" } },
    { label: "bank", patch: { bankId: "bank-b" } },
    { label: "endpoint", patch: { endpoint: "https://second.invalid" } },
  ])("isolates unsupported state across $label", async ({ patch }) => {
    const s = createSessionFixture();
    const unsupportedClient = createMockServer([{ supported: false }]).client;
    const baseScope = {
      sessionId: "unsup.b",
      bankId: "bank-a",
      endpoint: "https://first.invalid",
      account: "acct-a",
    };
    appendFileSync(s.transcript, promptLine({ uuid: "u1", text: "First" }));
    const first = await syncSession({
      ...baseSyncArgs(s, unsupportedClient),
      ...baseScope,
    });
    expect(first.unsupported).toBe(true);
    expect(sessionsUnsupported(s.dir, baseScope)).toBe(true);

    const otherScope = { ...baseScope, ...patch };
    expect(sessionsUnsupported(s.dir, otherScope)).toBe(false);

    const supported = createMockServer();
    const otherTranscript = join(s.dir, "other.jsonl");
    writeFileSync(otherTranscript, promptLine({ uuid: "u2", text: "Second" }));
    const second = await syncSession({
      ...baseSyncArgs(s, supported.client),
      ...otherScope,
      transcriptPath: otherTranscript,
    });
    expect(second.unsupported).toBe(false);
    expect(supported.appends.flatMap((a) => a.messages.map((m) => m.id))).toEqual(["u2:0"]);
  });

  it("preserves legacy spool progress without replaying unscoped pending prompts", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const text = "Old prompt";
    const existing = promptLine({ uuid: "old", text });
    writeFileSync(s.transcript, existing);
    mkdirSync(s.dir, { recursive: true });
    writeFileSync(
      join(s.dir, "session.json"),
      JSON.stringify({
        offset: Buffer.byteLength(existing),
        ack: 4,
        filesHash: "fh",
        opened: true,
        bank: "one",
        unsupported: false,
        prompts: [],
        replies: [],
        stops: ["s-old"],
        pendingPrompts: [{ id: "prompt:legacy:1", promptHash: "ignored", offset: 0 }],
      })
    );
    appendFileSync(s.transcript, promptLine({ uuid: "fresh", text }));
    await syncSession({
      ...baseSyncArgs(s, client),
      bankId: "one",
      endpoint: "https://first.invalid",
    });
    expect(appends[0].acked_thought).toBe(4);
    expect(appends[0].session).toBeUndefined();
    expect(appends[0].messages.map((m) => m.id)).toEqual(["fresh:0"]);
  });

  it("clears pending prompt ids when the endpoint changes", async () => {
    const s = createSessionFixture();
    const { client, appends } = createMockServer();
    const args = { ...baseSyncArgs(s, client), bankId: "one", endpoint: "https://first.invalid" };
    await syncSession({ ...args, prompt: { text: "Again" } });
    await syncSession({
      ...args,
      endpoint: "https://other.invalid",
      prompt: { text: "Again" },
    });
    expect(appends[1].messages.map((m) => m.content)).toEqual(["Again"]);
    expect(appends[1].messages[0].id).toBe(appends[0].messages[0].id);
  });
});
