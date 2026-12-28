import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { HOOK_HARNESSES } from "../harness/hook-lifecycle";
import * as config from "./config";
import * as diag from "./diag";
import { runHook } from "./hook";
import { runRetainHook } from "./retain-hook";
import {
  readSessionRoot,
  readSessionCache,
  sessionCacheFile,
  writeSessionCache,
} from "./session-cache";
import { runSessionStartHook } from "./session-start";
import { hookStorage } from "./tool-context";

const grok = HOOK_HARNESSES["grok-build"];
const sessionId = "same-session";
let sandbox: string;
let root: string;
let other: string;

beforeEach(() => {
  sandbox = mkdtempSync(join(tmpdir(), "hook-destination-"));
  for (const key of ["TMPDIR", "TMP", "TEMP", "GROK_HOME"]) vi.stubEnv(key, sandbox);
  root = join(sandbox, "repo-a");
  other = join(sandbox, "repo-b");
  for (const cwd of [root, other]) execFileSync("git", ["init", "-q", cwd]);
  vi.spyOn(config, "loadConfig").mockImplementation(() =>
    config.resolveConfig({
      apiToken: "test-key",
      optInOnly: true,
      optInPaths: [root],
      autoUpdate: false,
      autoSeed: false,
      sessionsApi: false,
      sessionContext: ["page:one"],
    })
  );
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  if (sandbox) rmSync(sandbox, { recursive: true, force: true });
});

function event(cwd: string, hook_event_name: string, source = "new") {
  vi.spyOn(diag, "readHookEvent").mockReturnValue({
    cwd,
    workspaceRoot: cwd,
    sessionId,
    hook_event_name,
    source,
  });
}

it("keeps a tool consumer from pinning or blocking a later producer's Stop", async () => {
  const write = vi.spyOn(process.stdout, "write").mockReturnValue(true);
  const tool = async (cwd: string) => {
    event(cwd, "PostToolUse");
    write.mockClear();
    await runHook(grok.prompt, vi.fn());
    return write.mock.calls.map(([out]) => String(out)).join("");
  };
  expect(await tool(other)).toBe("");
  expect(readSessionRoot("grok-build", sessionId)).toBeUndefined();
  event(root, "SessionStart");
  await runSessionStartHook(grok.sessionStart, () => ({
    listPages: async () => ({ items: [] }),
    getPage: async () => ({ body: "CONTEXT_A" }),
    getMentalModel: async () => null,
    listDocumentIds: async () => new Set<string>(),
  }));
  expect(await tool(other)).toBe("");
  expect(await tool(root)).toContain("CONTEXT_A");
  expect(await tool(root)).toBe("");
  const dir = join(tmpdir(), "sessions", encodeURIComponent(root), sessionId);
  mkdirSync(dir, { recursive: true });
  writeFileSync(
    join(dir, "chat_history.jsonl"),
    JSON.stringify({ type: "user", prompt_index: 1, content: "LOCAL_QUESTION" })
  );
  event(root, "Stop");
  const sent: [string, string][] = [];
  await runRetainHook(grok.retain, ({ bank }) => ({
    bank,
    async retain(content: string) {
      sent.push([bank, content]);
    },
    supportsAppendRetain: async () => false,
  }));
  expect(sent).toEqual([
    ["coding-agent::" + basename(root), expect.stringContaining("LOCAL_QUESTION")],
  ]);
});

it("does not reset another Grok cache when compaction comes from an unapproved directory", async () => {
  const file = sessionCacheFile("grok-build", sessionId);
  writeSessionCache(file, { turns: 2, reflectAnswer: "PREVIOUS" });
  event(other, "SessionStart", "compact");
  const makeClient = vi.fn();
  await runSessionStartHook(grok.sessionStart, makeClient);
  expect(makeClient).not.toHaveBeenCalled();
  expect(readSessionCache(file).reflectAnswer).toBe("PREVIOUS");
});

it("resets only the authorized checkout on a Grok compaction", async () => {
  const harness = "grok-build";
  const cfg = config.loadConfig({ harness });
  const location = { cfg, cwd: root, sessionId };
  const source = { harness, defer: true, sessionStart: true };
  const storage = await hookStorage(source, { workspaceRoot: root }, location);
  const file = storage!.cacheFile;
  writeSessionCache(file, { turns: 2, reflectAnswer: "old" });
  const compact = { workspaceRoot: root, source: "compact" };
  await hookStorage(source, { ...compact, workspaceRoot: other }, { ...location, cwd: other });
  expect(readSessionCache(file).reflectAnswer).toBe("old");
  event(root, "SessionStart", "compact");
  vi.spyOn(process.stdout, "write").mockReturnValue(true);
  await runSessionStartHook(grok.sessionStart, () => ({
    listPages: async () => ({ items: [] }),
    listDocumentIds: async () => new Set<string>(),
  }));
  expect(readSessionCache(file).reflectAnswer).toBeUndefined();
});

it("keeps ordinary hooks bound to the transcript when an unapproved prompt intervenes", async () => {
  const cfg = config.loadConfig({ harness: "codex" });
  const source = { harness: "codex", defer: false };
  const ev = { transcript_path: join(root, "conversation.jsonl") };
  const storage = (cwd: string, id = sessionId) =>
    hookStorage(source, ev, { cfg, cwd, sessionId: id });
  expect(await storage(root)).toBeDefined();
  expect(await storage(other)).toBeUndefined();
  expect(await storage(root)).toBeUndefined();
  expect(await storage(root, "fresh")).toBeDefined();
});
