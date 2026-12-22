import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resolveConfig, type RawConfig } from "./config";
import { HindsightClient } from "./hindsight";
import { sessionScope, sessionStateDir, syncHarnessSession } from "./live-entry";
import { sessionsUnsupported } from "./session-sync";

let root: string;

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "hs-live-isolation-"));
});

afterEach(() => {
  vi.restoreAllMocks();
  rmSync(root, { recursive: true, force: true });
});

interface IsolationCase {
  name: string;
  a: RawConfig;
  b: RawConfig;
  sameHeaderCase: boolean;
  secret: string;
}

const ACCOUNT_CASES: IsolationCase[] = [
  {
    name: "apiToken",
    a: { apiToken: "tok-secret-a" },
    b: { apiToken: "tok-secret-b" },
    sameHeaderCase: false,
    secret: "tok-secret-a",
  },
  {
    name: "apiHeaders",
    a: { apiHeaders: { "X-Test-Account": "acct-a" } },
    b: { apiHeaders: { "X-Test-Account": "acct-b" } },
    sameHeaderCase: false,
    secret: "acct-a",
  },
  {
    name: "apiHeadersCommand",
    a: { apiHeadersCommand: { "CF-Access-Token": "echo token-a" } },
    b: { apiHeadersCommand: { "CF-Access-Token": "echo token-b" } },
    sameHeaderCase: false,
    secret: "echo token-a",
  },
  {
    name: "sameHeaderCase",
    a: { apiHeaders: { "X-Test-Account": "acct-same" } },
    b: { apiHeaders: { "x-test-account": "acct-same" } },
    sameHeaderCase: true,
    secret: "acct-same",
  },
];

const userLine = (spec: { uuid: string; text: string }) =>
  `${JSON.stringify({ type: "user", uuid: spec.uuid, message: { role: "user", content: spec.text } })}\n`;

async function runAccountIsolationCase(c: IsolationCase) {
  const sessionId = `hs-iso-${c.name}-${Math.random().toString(36).slice(2)}`;
  const transcriptA = join(root, `${c.name}-a.jsonl`);
  const transcriptB = join(root, `${c.name}-b.jsonl`);
  writeFileSync(transcriptA, "");
  writeFileSync(transcriptB, userLine({ uuid: "new", text: "Same" }));
  const ids: string[] = [];
  vi.spyOn(HindsightClient.prototype, "appendSession").mockImplementation(async (_id, body) => {
    ids.push(body.messages[0].id);
    if (ids.length === 1) throw new Error("lost");
    return { supported: true, thoughts: [] };
  });
  try {
    await expect(
      syncHarnessSession(
        "claude-code",
        { session_id: sessionId, transcript_path: transcriptA, cwd: root, prompt: "Same" },
        { cfg: resolveConfig({ apiUrl: "https://first.invalid", ...c.a }), bankId: "one" }
      )
    ).rejects.toThrow("lost");
    await syncHarnessSession(
      "claude-code",
      { session_id: sessionId, transcript_path: transcriptB, cwd: root },
      { cfg: resolveConfig({ apiUrl: "https://first.invalid", ...c.b }), bankId: "one" }
    );
    expect(ids[0] === ids[1], c.name).toBe(c.sameHeaderCase);
    const stateText = readFileSync(join(sessionStateDir(sessionId), "session.json"), "utf8");
    expect(stateText, c.name).not.toContain(c.secret);
    expect(stateText, c.name).not.toContain("Same");
  } finally {
    vi.restoreAllMocks();
    rmSync(sessionStateDir(sessionId), { recursive: true, force: true });
  }
}

describe("syncHarnessSession: prompt identity and account/session isolation", () => {
  it("isolates pending prompts across apiToken, apiHeaders, apiHeadersCommand, and colliding session ids", async () => {
    for (const c of ACCOUNT_CASES) {
      await runAccountIsolationCase(c);
    }
  });

  it.each([
    { label: "colliding session id", patch: { sessionId: "hs-unsup:b" } },
    { label: "account", patch: { raw: { apiToken: "tok-secret-b" } as RawConfig } },
    { label: "bank", patch: { bankId: "bank-b" } },
    { label: "endpoint", patch: { raw: { apiUrl: "https://second.invalid" } as RawConfig } },
  ])("isolates sessionsUnsupported across $label", async ({ patch }) => {
    const sidA = `hs-unsup-${Math.random().toString(36).slice(2)}.b`;
    const sidB = patch.sessionId ? sidA.replace(".", ":") : sidA;
    const txA = join(root, "a.jsonl");
    const txB = join(root, "b.jsonl");
    writeFileSync(txA, userLine({ uuid: "u1", text: "First" }));
    writeFileSync(txB, userLine({ uuid: "u2", text: "Second" }));
    const spy = vi
      .spyOn(HindsightClient.prototype, "appendSession")
      .mockResolvedValueOnce({ supported: false })
      .mockResolvedValueOnce({ supported: true, thoughts: [] });
    const resolvedA = {
      cfg: resolveConfig({ apiUrl: "https://first.invalid", apiToken: "tok-secret-a" }),
      bankId: "bank-a",
    };
    const resolvedB = {
      cfg: resolveConfig({
        apiUrl: "https://first.invalid",
        apiToken: "tok-secret-a",
        ...patch.raw,
      }),
      bankId: patch.bankId ?? "bank-a",
    };
    try {
      expect(
        await syncHarnessSession(
          "claude-code",
          { session_id: sidA, transcript_path: txA, cwd: root },
          resolvedA
        )
      ).toBeNull();
      expect(sessionsUnsupported(sessionStateDir(sidA), sessionScope(sidA, resolvedA))).toBe(true);
      expect(sessionsUnsupported(sessionStateDir(sidB), sessionScope(sidB, resolvedB))).toBe(false);
      expect(
        await syncHarnessSession(
          "claude-code",
          { session_id: sidB, transcript_path: txB, cwd: root },
          resolvedB
        )
      ).toEqual({ notes: [], unsupported: false, checking: false });
      expect(spy).toHaveBeenCalledTimes(2);
    } finally {
      rmSync(sessionStateDir(sidA), { recursive: true, force: true });
    }
  });
});
