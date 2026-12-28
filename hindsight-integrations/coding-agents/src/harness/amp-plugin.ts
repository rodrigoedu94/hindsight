// Updated 2026-12-27 14:58 UTC by Codex Astra (LIN-656).
/**
 * Adapter for Amp's plugin API (`amp`, npm `@sourcegraph/amp`; types in `@ampcode/plugin`).
 *
 * Amp runs each plugin file in `~/.config/amp/plugins/` as a long-lived Bun process and calls its
 * default export with the plugin API. That process serves every thread of ONE workspace — Amp
 * reloads plugins when the workspace changes — so one RuntimeCore per process, resolved from the
 * workspace root, is the whole bank story. The process's own cwd says nothing about the repository.
 *
 *  - `agent.start` → recall, and the injection returned as a hidden message on the user's turn.
 *  - `agent.end` (status `done`) → the WHOLE thread, read from Amp, written back. The event holds
 *    only the latest turn, and the write-back replaces the session's document with what it is
 *    given (#4963), so writing the event's messages alone would drop every earlier turn.
 *  - `registerTool` → the shared `hindsight_*` tools; `registerSkill` → the companion skills.
 *
 * Amp owns the plugin's stdout, so nothing here writes to it: diagnostics go through `diag`, and
 * user-facing notices through Amp's own notice line.
 */
import { isAbsolute, join } from "node:path";
import { z } from "zod";
import { diag } from "../core/diag";
import { resolveHostMemory } from "../core/host-client";
import type { ToolSpec } from "../core/page-tools";
import { RuntimeCore } from "../core/runtime";
import { readPackagedSkills, replaceSkillDir } from "../core/skill-sync";
import { type AmpMessage, readAmpMessages } from "../core/transcript-amp";

// ── Structural subset of the Amp plugin API ─────────────────────────────────────────────────────
// Declared locally so this package takes no dependency on Amp's nightly-versioned SDK; the real
// host passes a compatible object at load time.

interface AmpMessagesOptions {
  full?: boolean;
  from?: "start" | "end";
  offset?: number;
  limit?: number;
}

export interface AmpThread {
  id: string;
  messages(options?: AmpMessagesOptions): Promise<AmpMessage[]>;
}

interface AmpEventContext {
  thread: AmpThread;
}

interface AmpToolContext {
  thread: AmpThread;
  signal?: AbortSignal;
}

interface AmpToolDefinition {
  name: string;
  description: string;
  defer?: boolean;
  inputSchema: { type: "object"; [key: string]: unknown };
  execute(input: Record<string, unknown>, ctx: AmpToolContext): Promise<string>;
}

interface AgentStartEvent {
  thread: { id: string };
  message: string;
}

interface AgentEndEvent {
  thread: { id: string };
  status: "done" | "error" | "cancelled";
}

export interface AmpPluginAPI {
  logger: { log(...args: unknown[]): void };
  system: { workspaceRoot: unknown; cacheDirectory: string };
  helpers: { filePathFromURI(uri: unknown): string };
  ui?: { notify(message: string): Promise<void> };
  on(
    event: "agent.start",
    handler: (
      event: AgentStartEvent,
      ctx: AmpEventContext
    ) => Promise<{ message?: { content: string; display?: boolean } } | void>
  ): unknown;
  on(
    event: "agent.end",
    handler: (event: AgentEndEvent, ctx: AmpEventContext) => Promise<void>
  ): unknown;
  registerTool(definition: AmpToolDefinition): unknown;
  registerSkill?(definition: { path: string }): Promise<unknown>;
  threads?: { get(threadId: string): AmpThread };
  onDispose?(callback: () => Promise<void> | void): unknown;
}

type AmpCore = Pick<RuntimeCore, "onPrompt" | "onTranscript" | "flush">;
type AmpTurns = ReturnType<typeof readAmpMessages>;
type PackagedSkill = ReturnType<typeof readPackagedSkills>[number];

/** How long the first prompt waits for the plugin-load seed before recalling without it. */
export const SEED_WAIT_MS = 2_000;

/** Amp clamps one read to 20 messages. */
const PAGE = 20;
/** A bound on the pages one read takes, so a host that ignores `offset` cannot loop forever:
 *  10,000 messages is far past any thread worth retaining whole. */
const MAX_PAGES = 500;

function errorName(error: unknown): string {
  return error instanceof Error ? error.name : "unknown";
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function toolResultText(content?: Array<{ text: string }>): string {
  if (!content) return "";
  return content.map((c) => c.text).join("\n");
}

async function executeAmpTool(
  spec: ToolSpec,
  input: Record<string, unknown>,
  ctx?: AmpToolContext
): Promise<string> {
  if (ctx?.signal?.aborted) throw new Error("cancelled");
  const result = await spec.handler(input);
  const text = toolResultText(result.content);
  if (result.isError) throw new Error(text || `${spec.name} failed`);
  return text;
}

/**
 * Every message of the thread, compacted-away ones included, oldest first. Amp serves them 20 at a
 * time from the start of the thread.
 */
export async function readAmpThread(thread: AmpThread): Promise<AmpMessage[]> {
  const all: AmpMessage[] = [];
  for (let page = 0; page < MAX_PAGES; page++) {
    const batch = await thread.messages({
      full: true,
      from: "start",
      offset: page * PAGE,
      limit: PAGE,
    });
    all.push(...batch);
    if (batch.length < PAGE) return all;
  }
  return all;
}

/**
 * A shared ToolSpec as an Amp tool. The spec's Zod shape becomes the JSON Schema Amp sends the
 * model. Amp reports a THROWN error as a failed call and has no error flag on a returned result,
 * so a spec result marked `isError` is thrown, or the model would read the failure as an answer.
 * Not deferred: the injected preamble names these tools, and a deferred tool is only reachable
 * through Amp's tool search, which the model has no reason to run for a name it was just given.
 */
export function toAmpTool(spec: ToolSpec): AmpToolDefinition {
  const { $schema: _drop, ...inputSchema } = z.toJSONSchema(z.object(spec.inputSchema)) as Record<
    string,
    unknown
  >;
  return {
    name: spec.name,
    description: spec.description,
    defer: false,
    inputSchema: { ...inputSchema, type: "object" },
    execute: (input, ctx) => executeAmpTool(spec, input, ctx),
  };
}

// Wait briefly for plugin-load seed so a brand-new bank skips stale turn-1 recall without blocking Amp.
async function waitForSeed(sessionStart?: Promise<void>): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  await Promise.race([
    sessionStart,
    new Promise<void>((resolve) => {
      timer = setTimeout(resolve, SEED_WAIT_MS);
    }),
  ]);
  clearTimeout(timer);
}

function normalizePrompt(message: unknown): string {
  return typeof message === "string" ? message.trim() : "";
}

async function readTurnsSafely(thread: AmpThread, harness: string): Promise<AmpTurns | undefined> {
  try {
    return readAmpMessages(await readAmpThread(thread));
  } catch (e) {
    // Never fall back to the event's messages: they are one turn, and writing them would
    // replace the whole session with it. The next finished turn retries.
    diag(harness, "transcript_read_failed", { session: thread.id, error: errorName(e) });
    return undefined;
  }
}

async function retainThread(core: AmpCore, thread: AmpThread, harness: string): Promise<void> {
  const turns = await readTurnsSafely(thread, harness);
  if (turns?.length) await core.onTranscript(thread.id, turns, true);
}

function enqueueWriteback(
  chains: Map<string, Promise<void>>,
  threadId: string,
  run: () => Promise<void>
): Promise<void> {
  const previous = chains.get(threadId) ?? Promise.resolve();
  const next = previous.then(run, run);
  const tail = next.catch(() => {});
  chains.set(threadId, tail);
  void tail.then(() => {
    if (chains.get(threadId) === tail) chains.delete(threadId);
  });
  return next;
}

function hiddenMessage(content: string): { message: { content: string; display: false } } {
  // Hidden message on the user's turn keeps the system prompt prefix cache intact (#5914).
  return { message: { content, display: false } };
}

/**
 * The lifecycle half, testable without Amp. Each thread's write-backs run one after another, so a
 * slow read of turn N can never land after turn N+1's and shrink the stored session.
 */
export function createAmpHooks(core: AmpCore, harness: string, sessionStart?: Promise<void>) {
  const chains = new Map<string, Promise<void>>();
  return {
    async agentStart(event: AgentStartEvent) {
      await waitForSeed(sessionStart);
      const threadId = event.thread.id;
      const injection = await core.onPrompt(threadId, normalizePrompt(event.message));
      if (!injection) {
        diag(harness, "inject_empty", { session: threadId });
        return undefined;
      }
      diag(harness, "inject_ok", { session: threadId, chars: injection.length });
      return hiddenMessage(injection);
    },
    agentEnd(event: AgentEndEvent, thread: AmpThread): Promise<void> {
      // Skip errored/cancelled turns; the next `done` turn reads the whole thread again.
      if (event.status !== "done") return Promise.resolve();
      return enqueueWriteback(chains, thread.id, () => retainThread(core, thread, harness));
    },
    /** Amp is stopping the plugin: give in-flight write-backs their bounded window. */
    dispose: () => core.flush(),
  };
}

/** The workspace's absolute path, or undefined when Amp runs without a file workspace. */
function workspaceDir(amp: AmpPluginAPI): string | undefined {
  try {
    const root = amp.system.workspaceRoot;
    const dir = root ? amp.helpers.filePathFromURI(root) : undefined;
    return dir && isAbsolute(dir) ? dir : undefined;
  } catch {
    return undefined;
  }
}

async function registerOneSkill(
  amp: AmpPluginAPI,
  harness: string,
  skill: PackagedSkill
): Promise<void> {
  try {
    const dst = join(amp.system.cacheDirectory, "skills", skill.name);
    replaceSkillDir(skill.location, dst);
    await amp.registerSkill?.({ path: dst });
    diag(harness, "skill_registered", { id: skill.name });
  } catch (e) {
    diag(harness, "skill_register_failed", { id: skill.name, error: errorMessage(e) });
  }
}

/**
 * Amp only registers a plugin skill from the plugin's directory or its cache directory, and this
 * plugin is a single file, so the packaged skills are copied into the cache and registered from
 * there — on every load, so an `npm update -g` upgrades them too. Fail-open: an Amp build without
 * skills support loses the skill, never the memory.
 */
async function registerSkills(amp: AmpPluginAPI, harness: string): Promise<void> {
  if (typeof amp.registerSkill !== "function") return;
  for (const skill of readPackagedSkills()) {
    await registerOneSkill(amp, harness, skill);
  }
}

function wirePastSessionSource(core: RuntimeCore, threads?: AmpPluginAPI["threads"]): void {
  if (!threads) return;
  // Re-read failed write-backs by thread id on a later load (#6559).
  core.setPastSessionSource(async (id) => readAmpMessages(await readAmpThread(threads.get(id))));
}

function attachAmpHandlers(
  amp: AmpPluginAPI,
  core: RuntimeCore,
  hooks: ReturnType<typeof createAmpHooks>
): void {
  for (const spec of core.toolSpecs()) amp.registerTool(toAmpTool(spec));
  amp.on("agent.start", (event) => hooks.agentStart(event));
  amp.on("agent.end", (event, ctx) => hooks.agentEnd(event, ctx.thread));
  amp.onDispose?.(() => hooks.dispose());
}

function createRuntime(harness: string, repoPath: string): RuntimeCore | undefined {
  const { cfg, bankId, client } = resolveHostMemory(harness, repoPath);
  if (cfg.disabled) return undefined; // global switch, per-bank opt-out or optInOnly
  return new RuntimeCore(client, bankId, cfg, harness, repoPath);
}

/**
 * Build the plugin's default export. `harness` is the name the host is known by ("amp"): it selects
 * the `harnesses.amp` config section, feeds `{harness}` bank templating and is stamped on every
 * retained document.
 */
export function createAmpPlugin(
  harness: string,
  makeRuntime: (harness: string, repoPath: string) => RuntimeCore | undefined = createRuntime
): (amp: AmpPluginAPI) => Promise<void> {
  return async (amp) => {
    const dir = workspaceDir(amp);
    if (!dir) {
      amp.logger.log("Hindsight memory is off: Amp has no workspace folder open.");
      return;
    }
    const core = makeRuntime(harness, dir);
    if (!core) return;
    core.setNotifier((title, message) => {
      amp.ui?.notify(`${title}: ${message}`).catch(() => {});
    });
    wirePastSessionSource(core, amp.threads);
    const sessionStart = new Promise((resolve) => setTimeout(resolve, 0)).then(() =>
      core.seedIfCold(dir)
    );
    attachAmpHandlers(amp, core, createAmpHooks(core, harness, sessionStart));
    void registerSkills(amp, harness);
  };
}
