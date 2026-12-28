import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resolveConfig, resolveSessionBank, type RawConfig } from "./config";
import { HindsightClient } from "./hindsight";
import { sessionScope, sessionStateDir, syncHarnessSession } from "./live-entry";
import { sessionsUnsupported } from "./session-sync";
import { hookLocation } from "./session-destination";
import { HOOK_HARNESSES } from "../harness/hook-lifecycle";

let root: string;

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "hs-live-isolation-"));
});

afterEach(() => {
  vi.unstubAllEnvs();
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
  it.each([
    { name: "unapproved start", firstAllowed: false, override: {} },
    { name: "other bank", firstAllowed: true, override: {} },
    {
      name: "other originator filter",
      firstAllowed: true,
      override: { skipOriginators: ["agent"] },
    },
    { name: "same bank, different key", firstAllowed: true, override: { apiToken: "second" } },
    {
      name: "same bank, different server",
      firstAllowed: true,
      override: { apiUrl: "https://other.invalid" },
    },
  ])("never replays a shared transcript after cd ($name)", async ({ firstAllowed, override }) => {
    vi.stubEnv("TMPDIR", root);
    const harness = "claude-code";
    const first = join(root, "first");
    const second = join(root, "second");
    for (const dir of [first, second]) execFileSync("git", ["init", "-q", dir]);
    const cfg = resolveConfig({
      apiUrl: "https://first.invalid",
      apiToken: "first",
      ...(Object.keys(override).length ? { bankId: "shared" } : {}),
      optInOnly: true,
      optInPaths: firstAllowed ? [first, second] : [second],
      paths: { [second]: override },
    });
    const transcript = join(root, "session.jsonl");
    const at = (cwd: string) =>
      resolveSessionBank(cfg, { harness, sessionId: "same", cwd, transcriptPath: transcript })!;
    const send = vi
      .spyOn(HindsightClient.prototype, "appendSession")
      .mockResolvedValue({ supported: true, thoughts: [] });
    const start = at(first);
    expect(start.cfg.disabled).toBe(!firstAllowed);
    writeFileSync(
      transcript,
      userLine({ uuid: "a", text: "only-A" }) + userLine({ uuid: "b", text: "only-B" })
    );
    const event = { session_id: "same", transcript_path: transcript };
    const moved = at(second);
    if (!moved.cfg.disabled) {
      await syncHarnessSession(harness, { ...event, cwd: second }, moved);
    }
    if (!start.cfg.disabled) {
      await syncHarnessSession(harness, { ...event, cwd: first }, start);
    }
    expect(send).not.toHaveBeenCalled();
    expect(at(first).cfg.disabled).toBe(true);
  });

  it.each([true, false])(
    "preserves recall without replay after a retainSessions change (initial %s)",
    async (retainSessions) => {
      vi.stubEnv("TMPDIR", root);
      const harness = "claude-code";
      const second = join(root, "second");
      execFileSync("git", ["init", "-q", root]);
      mkdirSync(second);
      const cfg = resolveConfig({
        apiUrl: "https://first.invalid",
        bankId: "shared",
        optInOnly: true,
        optInPaths: [root],
        retainSessions,
        paths: { [second]: { retainSessions: !retainSessions } },
      });
      const transcript = join(root, "session.jsonl");
      const at = (cwd: string) =>
        resolveSessionBank(cfg, { harness, sessionId: "same", cwd, transcriptPath: transcript })!;
      const send = vi
        .spyOn(HindsightClient.prototype, "appendSession")
        .mockResolvedValue({ supported: true, thoughts: [] });
      const start = at(root);
      expect(start.cfg.retainSessions).toBe(retainSessions);
      writeFileSync(transcript, userLine({ uuid: "private", text: "local only" }));
      const moved = at(second);
      const back = at(root);
      for (const target of [moved, back]) {
        expect(target.cfg.disabled).toBe(false);
        expect(target.cfg.retainSessions).toBe(false);
        expect(target.bankId).toBe(start.bankId);
      }
      for (const target of [start, moved, back]) {
        await syncHarnessSession(
          harness,
          { session_id: "same", transcript_path: transcript, cwd: root },
          target
        );
      }
      expect(send).not.toHaveBeenCalled();
    }
  );

  it.each(["antigravity-cli", "copilot-cli"] as const)(
    "shares the prompt and Stop transcript identity on %s",
    (harness) => {
      vi.stubEnv("TMPDIR", root);
      const spec = HOOK_HARNESSES[harness];
      const ev = {
        sessionId: "same",
        conversationId: "same",
        cwd: root,
        workspacePaths: [root],
        transcriptPath: join(root, "first.jsonl"),
      };
      const location = hookLocation(harness, ev, spec.prompt.parse(ev));
      const stop = spec.retain.parse(ev);
      expect(location.transcriptPath).toBe(stop.transcriptPath);
      const cfg = resolveConfig({ bankId: "shared", apiToken: "one" });
      expect(resolveSessionBank(cfg, location)?.cfg.disabled).toBe(false);
      const other = { ...ev, transcriptPath: join(root, "second.jsonl") };
      const next = hookLocation(harness, other, spec.prompt.parse(other));
      const changed = { ...cfg, apiToken: "two" };
      expect(resolveSessionBank(changed, next)?.cfg.disabled).toBe(false);
      expect(
        resolveSessionBank(changed, { ...location, transcriptPath: stop.transcriptPath })?.cfg
          .disabled
      ).toBe(true);
    }
  );

  it.each(ACCOUNT_CASES)("pins the first account across config reloads ($name)", (c) => {
    vi.stubEnv("TMPDIR", root);
    const location = { harness: "claude-code", sessionId: "reload", cwd: root };
    const resolve = (raw: RawConfig) =>
      resolveSessionBank(
        resolveConfig({
          apiUrl: "https://first.invalid",
          bankId: "shared",
          ...raw,
        }),
        location
      );
    expect(resolve(c.a)?.cfg.disabled).toBe(false);
    const dir = join(tmpdir(), "hindsight-claude-code");
    const files = readdirSync(dir).filter((f) => f.endsWith(".destination"));
    expect(files).toHaveLength(1);
    expect(readFileSync(join(dir, files[0]), "utf8")).toMatch(/^[a-f0-9]{64}$/);
    expect(resolve(c.b)?.cfg.disabled).toBe(!c.sameHeaderCase);
    expect(resolve(c.a)?.cfg.disabled).toBe(!c.sameHeaderCase);
  });

  it("rechecks a queued append when permissions change while waiting for the session lock", async () => {
    vi.stubEnv("TMPDIR", root);
    const harness = "claude-code";
    const location = { harness, sessionId: "queued", cwd: root };
    const cfg = resolveConfig({ bankId: "shared", apiUrl: "https://first.invalid" });
    const allowed = resolveSessionBank(cfg, location)!;
    const transcript = join(root, "pending.jsonl");
    writeFileSync(transcript, userLine({ uuid: "one", text: "private" }));
    const send = vi
      .spyOn(HindsightClient.prototype, "appendSession")
      .mockResolvedValue({ supported: true, thoughts: [] });
    const queued = syncHarnessSession(
      harness,
      { cwd: root, session_id: location.sessionId, transcript_path: transcript },
      allowed
    );
    resolveSessionBank({ ...cfg, disabled: true }, location);
    await queued;
    expect(send).not.toHaveBeenCalled();
  });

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
