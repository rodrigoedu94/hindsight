/**
 * Shared runtime for HOOK-based harnesses (Claude Code, Codex, Cursor CLI, ...).
 *
 * The ONE runtime path (see docs/superpowers/specs/2026-07-27-reflect-pages-runtime.md):
 *   - AUTO-INJECT on the first prompt (and every `autoInjectEveryTurns` turns, for recall and
 *     pages), from the source `cfg.autoInject` names:
 *     "reflect" (default) is an agentic synthesis over the bank returning the root-cause decision
 *     with exact values; "pages" is a page search and "recall" a raw memory recall, both
 *     retrieval-only and far cheaper; "none" injects nothing and leaves it to the tools. Cached
 *     per session, injected on the turn it ran. A failed or empty attempt is retried on a later
 *     prompt within a small budget (see `resolveInjection`).
 *   - PAGES every turn: the page set is fetched on a cadence and matched LOCALLY against
 *     the prompt (section-level lexical scoring — no server/LLM call); the top sections are
 *     injected with provenance. Fast like recall, organized like reflect.
 *   - The tool-guide/page-roster block re-injects on the same cadence: the full guide once, then a
 *     one-line reminder.
 *
 * Every outcome is recorded in the diagnostics file — a memory-less session can't masquerade as a
 * memory session. A failure never breaks the agent.
 *
 * A harness plugs in with a HookSpec: its name, how to read (prompt, cwd, sessionId) from its
 * stdin event, and how to wrap injected context in its native output schema. The pure logic lives
 * in `buildHookOutput` (client + cache file in, injection string out) so it's unit-testable
 * without stdin/stdout; `runHook` is thin plumbing around it, with a `makeClient` seam for tests.
 */
import { existsSync } from "node:fs";
import { deriveBankIdOrSkip } from "./bank";
import type { Config } from "./config";
import { applyBankConfig, loadConfig, isLive } from "./config";
import { diag, diagFilePath, readHookEvent } from "./diag";
import { describeError, log, setLogLevel } from "./log";
import { startBackgroundSeed } from "./seed";
import { promptQuery, stripInjectedMemory } from "./transcript-util";
import type { ClientOpts } from "./hindsight";
import { HindsightClient, ReflectError } from "./hindsight";
import { brandWord } from "./brand";
import {
  buildReflectQuery,
  buildSystemInjection,
  formatPageFallback,
  formatRecallFallback,
  PAGE_INJECT_LEAD,
  RECALL_INJECT_LEAD,
} from "./inject";
import type { PageRef } from "./page-injection";
import { buildRosterRefresh, parsePageList, toolGuideOpts } from "./page-injection";
import {
  readSessionCache,
  sessionRootDir,
  takePendingContext,
  writeSessionCache,
  type SessionCache,
} from "./session-cache";
import { appendJournalTurn, journalPath } from "./turn-journal";
import { resolveRecallTags } from "./retain-stamp";
import { hookStorage, takeToolContext, type HookStorage } from "./tool-context";
import { notesKey, startSync } from "./live-entry";
import { commandHeaders } from "./header-command";

export interface HookEventFields {
  prompt?: string;
  cwd?: string;
  sessionId?: string;
}

export interface HookSpec {
  /** Harness name — config `harnesses.<name>` section, {harness} template field, diag records. */
  harness: string;
  /** Read the fields out of the harness's stdin event (shapes differ per harness). */
  parse(event: Record<string, unknown>): HookEventFields;
  /** Optional event gate, evaluated before config loading: false makes the hook a silent no-op. */
  accept?(event: Record<string, unknown>): boolean;
  /** Some hosts execute hook commands from their global config directory. Those hosts must provide
   * a workspace path in the event; falling back to process.cwd() would create a bank for config. */
  requireCwd?: boolean;
  /** Record this prompt in the session's own turn journal (core/turn-journal.ts). Set ONLY by the
   *  harnesses whose host keeps no durable transcript, because for them the journal IS the
   *  transcript their Stop hook retains — see the ZCode and TraeCode entries in
   *  harness/hook-lifecycle.ts. */
  journalPrompt?: boolean;
  /** Wrap injected context (and an optional user-facing notice) in the harness's native
   *  hook-output schema. Harnesses whose schema has no user-visible channel ignore `notice`. */
  emit(context: string, notice?: string, event?: Record<string, unknown>): unknown;
  /** The host paints terminal color codes in `notice` (Claude Code does). Left unset, the notice
   *  is plain text: a host that does not paint them shows the raw codes as text (#6502). */
  color?: boolean;
  /** The host hands the SessionStart hook's context to the model, and nothing resets the turn count
   *  without a fresh SessionStart (a host that reports a compaction re-runs it with `source:
   *  "compact"`). That context already carries the full tool guide, so when this session's
   *  SessionStart delivered it (SessionCache.preambleDelivered), the turn-1 roster refresh would
   *  send it a second time (#7222) — and on Claude Code push the turn-1 block past its inline
   *  limit, so the memories never reached the model. Unset (Grok, Kimi, Antigravity, Cursor): turn
   *  1's refresh is the model's only copy of the guide, so it stays. */
  sessionStartReachesModel?: boolean;
  /** For a host that only hands a TOOL hook's context to the model (Grok Build, #5467): the
   *  turn's context is stashed for the session instead of emitted, and the next event this
   *  accepts (a tool hook routed to the same entry) delivers it once through `emit`. */
  toolHook?: {
    accept(event: Record<string, unknown>): boolean;
    emit(context: string): unknown;
  };
}

/** Minimal client shape `buildHookOutput` needs — `HindsightClient` satisfies it structurally. */
interface HookClient {
  reflect(query: string, opts: { budget?: string; timeoutMs: number }): Promise<string>;
  listPages(opts?: { timeoutMs?: number }): Promise<unknown>;
  searchPages(
    query: string,
    opts?: { limit?: number; timeoutMs?: number }
  ): Promise<{ id: string; name: string; snippet: string }[]>;
  recallObservations(query: string, opts: { timeoutMs: number }): Promise<string[]>;
  pagesSupported?: boolean;
  /** Recorded on reflect failures so the diag trail says which bank to look at server-side. */
  readonly bank?: string;
}

/** How many turns auto-inject may FAIL on before a session gives up on memory. The budget is
 *  turns, not time: each retry costs another full attempt (up to `reflectTimeoutMs` on the
 *  reflect path), so a dead server spends this many turns before every later turn is free. */
const HOOK_INJECT_ATTEMPTS = 2;

/** How many turns a pages/recall source may come back EMPTY on before the session stops asking.
 *  Larger than the failure budget: an empty retrieval is cheap (no LLM), and its query is the
 *  current prompt, so an opener like "hi" matching nothing says nothing about the real question. */
const HOOK_INJECT_EMPTY_ATTEMPTS = 5;

/**
 * What to cache for a once-per-session auto-injection, given what the source returned.
 *
 * `null` (ran, nothing matched THIS prompt) and `undefined` (failed) both stay unresolved so a
 * later turn can try again, each until its own attempt budget is spent. Caching either as an
 * answer cost the whole session its memory: a first-prompt timeout (#4607), or a first prompt
 * that simply matched nothing (#5082).
 */
function resolveInjection(got: string | null | undefined, attempts: number): string | undefined {
  if (got != null) return got;
  const budget = got === null ? HOOK_INJECT_EMPTY_ATTEMPTS : HOOK_INJECT_ATTEMPTS;
  return attempts >= budget ? "" : undefined;
}

/** Servers older than the query truncation reject a recall query over 500 tokens with HTTP 400,
 *  which cost the turn its memory on long or non-Latin prompts (#5476). A byte-level BPE token
 *  never covers less than one UTF-8 byte, so non-ASCII is costed at its byte length (a true
 *  ceiling) and ASCII at half a token, which still leaves English and code ~1000 characters. */
const RECALL_QUERY_MAX_TOKENS = 500;

function boundRecallQuery(prompt: string): string {
  let cost = 0;
  let end = 0;
  for (const ch of prompt) {
    const cp = ch.codePointAt(0)!;
    cost += cp < 0x80 ? 0.5 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    if (cost > RECALL_QUERY_MAX_TOKENS) break;
    end += ch.length;
  }
  return prompt.slice(0, end);
}

/** Page search for the prompt, formatted for injection. `null` = it ran and nothing
 *  matched (an answer); `undefined` = it FAILED (recorded as `${event}_failed`) and is worth
 *  retrying. The two used to be one value, which cached a transient failure as "this session has
 *  no memory" for every remaining turn (#4607). Never throws. */
async function injectPages(
  harness: string,
  prompt: string,
  client: HookClient,
  timeoutMs: number,
  event: string,
  lead?: string
): Promise<string | null | undefined> {
  const t0 = Date.now();
  try {
    // The search query rides in a GET query string; the goal's opening carries its keywords.
    // How MANY pages come back is the client's `pageSearchLimit`, shared with the MCP tool.
    const hits = await client.searchPages(prompt.slice(0, 500), { timeoutMs });
    diag(harness, event, { ms: Date.now() - t0, count: hits.length });
    return hits.length ? formatPageFallback(hits, lead) : null;
  } catch (e) {
    diag(harness, `${event}_failed`, { ms: Date.now() - t0, error: describeError(e) });
    return undefined;
  }
}

/** Raw recall over the bank (what it asks for is the client's `recallOptions`), formatted for
 *  injection; same contract as `injectPages`. */
async function injectRecall(
  harness: string,
  prompt: string,
  client: HookClient,
  timeoutMs: number,
  event: string,
  lead?: string
): Promise<string | null | undefined> {
  const t0 = Date.now();
  try {
    // What is asked for — types, token budget, everything — is the client's `recallOptions`.
    const observations = await client.recallObservations(boundRecallQuery(prompt), { timeoutMs });
    diag(harness, event, { ms: Date.now() - t0, count: observations.length });
    return observations.length ? formatRecallFallback(observations, lead) : null;
  } catch (e) {
    diag(harness, `${event}_failed`, { ms: Date.now() - t0, error: describeError(e) });
    return undefined;
  }
}

/**
 * Reflect timed out or 5xx'd: the synthesis path broke, but retrieval may still answer. Try the
 * curated pages first (search), and only when none match fall back to a raw recall
 * over the bank's memories. Returns the memory body to inject, or a nullish value when both came
 * back empty or failed — the caller only asks whether there IS a body, so the sources' tri-state
 * is passed through rather than flattened. Never throws.
 */
async function reflectFallback(
  harness: string,
  prompt: string,
  client: HookClient,
  timeoutMs: number
): Promise<string | null | undefined> {
  // Page search and recall share ONE retrieval budget after reflect fails, rather than each
  // spending a full injectTimeoutMs and doubling the time added to the host's hook window.
  const deadline = Date.now() + timeoutMs;
  const remaining = () => Math.max(deadline - Date.now(), 1);
  return (
    (await injectPages(harness, prompt, client, remaining(), "reflect_fallback_pages")) ??
    // Event name predates the `injectRecall` rename and is kept: it is a logged contract that
    // other tools read, so renaming it would silently break them.
    (await injectRecall(harness, prompt, client, remaining(), "reflect_fallback_observations"))
  );
}

export interface HookOutput {
  /** The model-facing injection block, or undefined when there's nothing to inject. */
  context?: string;
  /** User-facing line(s) — set only on the reflect turn (its goal + result preview). */
  notice?: string;
  /** This session's page roster, from the shared per-session cache. The SINGLE source
   *  of truth for every page-derived block in a turn: the persistent-plugin runtime rebuilds its
   *  SessionStart preamble from this too, so a turn can no longer be told both "no pages yet" and
   *  a list of pages in the same context (#4607). Empty also signals a bank the engine never built. */
  pages: PageRef[];
  /** This session's turn number, from the session cache (1 on its first prompt, and again after a
   *  compaction resets the cache). Plugin hosts gate their once-per-session preamble on it: an
   *  in-process counter restarted at 1 with the host and re-sent the preamble into a resumed
   *  session (#7039). */
  turns: number;
}

function rosterCache(
  cached: SessionCache,
  pages: PageRef[],
  turn: number,
  refresh: boolean,
  live: boolean
): SessionCache["pages"] {
  if (live) return cached.pages;
  return { atTurn: refresh ? turn : (cached.pages?.atTurn ?? turn), list: pages };
}

function needsSeed(cfg: Config, harness: string, client: HookClient, pages: PageRef[]): boolean {
  if (isLive(cfg, harness) || cfg.autoSeed === false) return false;
  return client.pagesSupported !== false && pages.length === 0;
}

interface BuildHookArgs {
  harness: string;
  prompt: string;
  cfg: Config;
  client: HookClient;
  cacheFile: string;
  preambleOnFirstTurn?: boolean;
  sessionStartReachesModel?: boolean;
  color?: boolean;
}

interface RosterOutcome {
  list?: PageRef[];
  error?: unknown;
  ms: number;
}

interface InjectState {
  answer?: string;
  attempts: number;
  ranThisTurn: boolean;
  failed: boolean;
  fallback?: string | null;
  refreshing: boolean;
}

interface HookContext {
  spec: HookSpec;
  cfg: Config;
  ev: Record<string, unknown>;
  cwd: string;
  prompt: string;
  sessionId?: string;
  sessionRoot: string;
  bankId: string;
  storage: HookStorage;
}

function truncateQuery(prompt: string, max?: number): string {
  return max === undefined ? prompt : Array.from(prompt).slice(0, max).join("");
}

function hasPreambleOnFirstTurn(args: BuildHookArgs, cached: SessionCache): boolean {
  if (args.preambleOnFirstTurn === true) return true;
  return args.sessionStartReachesModel === true && cached.preambleDelivered === true;
}

function shouldRefreshRoster(
  live: boolean,
  cached: SessionCache,
  turns: number,
  cadence: number
): boolean {
  if (live) return false;
  if (!cached.pages) return true;
  return cadence > 0 && turns - cached.pages.atTurn >= cadence;
}

function startRosterFetch(
  client: HookClient,
  timeoutMs: number,
  stale: boolean
): Promise<RosterOutcome> | undefined {
  if (!stale) return undefined;
  const startedAt = Date.now();
  return client
    .listPages({ timeoutMs })
    .then((raw) => ({ list: parsePageList(raw), ms: Date.now() - startedAt }))
    .catch((error: unknown) => ({ error, ms: Date.now() - startedAt }));
}

function isRefreshDue(
  cfg: Config,
  cached: SessionCache,
  turns: number,
  answer?: string
): boolean {
  const every = cfg.autoInject === "reflect" ? 0 : cfg.autoInjectEveryTurns;
  if (every <= 0) return false;
  if (answer === undefined || cached.injectedAtTurn === undefined) return false;
  return turns - cached.injectedAtTurn >= every;
}

function initInjectState(cfg: Config, cached: SessionCache, turns: number): InjectState {
  const refreshing = isRefreshDue(cfg, cached, turns, cached.reflectAnswer);
  return {
    answer: refreshing ? undefined : cached.reflectAnswer,
    attempts: refreshing ? 0 : (cached.reflectAttempts ?? 0),
    ranThisTurn: false,
    failed: false,
    refreshing,
  };
}

async function runRetrievalInject(
  source: "pages" | "recall",
  args: { harness: string; query: string; client: HookClient; timeoutMs: number },
  attempts: number
): Promise<Partial<InjectState>> {
  const got =
    source === "pages"
      ? await injectPages(
          args.harness,
          args.query,
          args.client,
          args.timeoutMs,
          "inject_pages",
          PAGE_INJECT_LEAD
        )
      : await injectRecall(
          args.harness,
          args.query,
          args.client,
          args.timeoutMs,
          "inject_recall",
          RECALL_INJECT_LEAD
        );
  return {
    ranThisTurn: true,
    attempts,
    failed: got === undefined,
    answer: resolveInjection(got, attempts),
  };
}

async function handleReflectFailure(
  error: unknown,
  args: { harness: string; prompt: string; query: string; cfg: Config; client: HookClient },
  meta: { attempts: number; elapsedMs: number; timeoutMs: number }
): Promise<Partial<InjectState>> {
  const permanent = error instanceof ReflectError && error.permanent;
  let answer = permanent ? "" : resolveInjection(undefined, meta.attempts);
  log.warn(args.harness, "reflect failed — session runs without memory", {
    error: describeError(error),
  });
  diag(args.harness, "reflect_failed", {
    ms: meta.elapsedMs,
    bank: args.client.bank,
    timeoutMs: meta.timeoutMs,
    error: describeError(error, 1500),
    query: args.prompt.slice(0, 80),
  });
  let fallback: string | null | undefined;
  if (error instanceof ReflectError && error.fallbackEligible) {
    fallback = await reflectFallback(args.harness, args.query, args.client, args.cfg.injectTimeoutMs);
    if (fallback) answer = fallback;
  }
  return { ranThisTurn: true, attempts: meta.attempts, failed: true, answer, fallback };
}

async function runReflectInject(
  args: { harness: string; prompt: string; query: string; cfg: Config; client: HookClient },
  attempts: number
): Promise<Partial<InjectState>> {
  const startedAt = Date.now();
  const timeoutMs = args.cfg.reflectTimeoutMs;
  try {
    const answer = await args.client.reflect(buildReflectQuery(args.prompt), {
      budget: "low",
      timeoutMs,
    });
    diag(args.harness, answer ? "reflect_ok" : "reflect_empty", {
      ms: Date.now() - startedAt,
      chars: answer.length,
      query: args.prompt.slice(0, 80),
      answer: answer.slice(0, 8000),
    });
    return { ranThisTurn: true, attempts, answer };
  } catch (error) {
    const elapsedMs = Date.now() - startedAt;
    return handleReflectFailure(error, args, { attempts, elapsedMs, timeoutMs });
  }
}

async function runAutoInject(
  args: { harness: string; prompt: string; query: string; cfg: Config; client: HookClient },
  cached: SessionCache,
  turns: number
): Promise<InjectState> {
  const state = initInjectState(args.cfg, cached, turns);
  if (cached.deferInitialReflect === true) {
    diag(args.harness, "reflect_deferred_new_bank", { query: args.prompt.slice(0, 80) });
    return state;
  }
  if (state.answer !== undefined) return state;
  const attempts = state.attempts + 1;
  const mode = args.cfg.autoInject;
  if (mode === "pages" || mode === "recall") {
    const patch = await runRetrievalInject(
      mode,
      { harness: args.harness, query: args.query, client: args.client, timeoutMs: args.cfg.injectTimeoutMs },
      attempts
    );
    return { ...state, ...patch };
  }
  if (mode === "reflect") {
    return { ...state, ...(await runReflectInject(args, attempts)) };
  }
  return state;
}

async function resolveRoster(
  cached: SessionCache,
  roster: Promise<RosterOutcome> | undefined,
  harness: string,
  client: HookClient
): Promise<PageRef[]> {
  const fallback = cached.pages?.list ?? [];
  if (!roster) return fallback;
  const got = await roster;
  if (got.list) {
    diag(harness, "pages_ok", { ms: got.ms, count: got.list.length });
    return got.list;
  }
  const event = client.pagesSupported === false ? "pages_unavailable" : "pages_failed";
  diag(harness, event, { ms: got.ms, error: describeError(got.error) });
  return fallback;
}

function shouldEmitRosterRefresh(opts: {
  live: boolean;
  cadence: number;
  turns: number;
  preambleOnFirstTurn: boolean;
}): boolean {
  if (opts.live || opts.cadence <= 0) return false;
  if (opts.turns % opts.cadence !== 0) return false;
  return !(opts.turns === 1 && opts.preambleOnFirstTurn);
}

function buildContextBlocks(
  opts: { cfg: Config; pages: PageRef[]; live: boolean; turns: number; preambleOnFirstTurn: boolean },
  inject: InjectState
): string | undefined {
  const blocks: string[] = [];
  if (inject.answer && inject.ranThisTurn) {
    blocks.push(buildSystemInjection(inject.answer, { writeTools: opts.cfg.writeTools }));
  }
  const cadence = opts.cfg.pageRefreshEveryTurns;
  if (shouldEmitRosterRefresh({ live: opts.live, cadence, turns: opts.turns, preambleOnFirstTurn: opts.preambleOnFirstTurn })) {
    const short = opts.preambleOnFirstTurn || opts.turns > cadence;
    blocks.push(buildRosterRefresh(opts.pages, { ...toolGuideOpts(opts.cfg), short }));
  }
  const kept = blocks.filter(Boolean);
  return kept.length ? kept.join("\n\n") : undefined;
}

function shouldShowSuccessNotice(cfg: Config, inject: InjectState): boolean {
  if (!cfg.showHookNotices || inject.refreshing) return false;
  return inject.ranThisTurn && Boolean(inject.answer);
}

function formatSuccessNotice(prompt: string, cfg: Config, answer: string, color: boolean): string {
  const q = prompt.replace(/\s+/g, " ").trim();
  const excerpt = q.length > 48 ? `${q.slice(0, 48)}…` : q;
  const body = cfg.autoInject === "reflect" ? answer : answer.split("\n").slice(1).join("\n");
  const preview = body.replace(/\s+/g, " ").trim();
  const tail = preview.length > 140 ? `${preview.slice(0, 140)}…` : preview;
  return `${brandWord(color)} · goal: recall this repo's past decisions about “${excerpt}”\n↳ ${tail}`;
}

function formatHookNotice(
  args: { prompt: string; cfg: Config; color: boolean },
  inject: InjectState
): string | undefined {
  if (inject.fallback) return undefined;
  if (shouldShowSuccessNotice(args.cfg, inject) && inject.answer) {
    return formatSuccessNotice(args.prompt, args.cfg, inject.answer, args.color);
  }
  if (inject.failed) {
    return `${brandWord(args.color)} · no memory this turn — see ${diagFilePath()}`;
  }
  return undefined;
}

/**
 * Pure hook logic: auto-inject on the first prompt (cached; again every autoInjectEveryTurns for
 * recall/pages); the roster refresh on its cadence. Returns the injection plus a per-turn user-facing notice.
 */
export async function buildHookOutput(args: BuildHookArgs): Promise<HookOutput> {
  const { harness, prompt, cfg, client, cacheFile } = args;
  const query = truncateQuery(prompt, cfg.injectQueryMaxChars);
  const cached = readSessionCache(cacheFile);
  const turns = (cached.turns ?? 0) + 1;
  const preambleOnFirstTurn = hasPreambleOnFirstTurn(args, cached);
  const live = isLive(cfg, harness);
  const cadence = cfg.pageRefreshEveryTurns;
  const stale = shouldRefreshRoster(live, cached, turns, cadence);
  const roster = startRosterFetch(client, cfg.injectTimeoutMs, stale);
  const inject = await runAutoInject({ harness, prompt, query, cfg, client }, cached, turns);
  const pages = await resolveRoster(cached, roster, harness, client);

  writeSessionCache(cacheFile, {
    turns,
    reflectAnswer: inject.answer,
    reflectAttempts: inject.attempts,
    injectedAtTurn: inject.ranThisTurn ? turns : cached.injectedAtTurn,
    pages: rosterCache(cached, pages, turns, stale, live),
  } satisfies SessionCache);

  const context = buildContextBlocks({ cfg, pages, live, turns, preambleOnFirstTurn }, inject);
  const notice = formatHookNotice({ prompt, cfg, color: args.color === true }, inject);
  return { context, notice, pages, turns };
}

function pendingToolOutput(spec: HookSpec, ev: Record<string, unknown>, fields: HookEventFields) {
  const { sessionId, cwd } = fields;
  if (!sessionId || typeof cwd !== "string") return;
  const cfg = readEnabledConfig(spec);
  if (!cfg) return;
  const bank = resolveBankForHook(cfg, spec, { cwd, sessionId });
  if (bank) return takeToolContext(spec.harness, ev, { ...bank, cwd, sessionId });
}

function handleToolHook(
  spec: HookSpec,
  ev: Record<string, unknown>,
  fields: HookEventFields
): boolean {
  if (!spec.toolHook?.accept(ev)) return false;
  const pending = pendingToolOutput(spec, ev, fields);
  if (pending) process.stdout.write(JSON.stringify(spec.toolHook.emit(pending)));
  return true;
}

function readPromptFields(
  spec: HookSpec,
  ev: Record<string, unknown>
): { prompt: string; cwd: string; sessionId?: string } | undefined {
  const fields = spec.parse(ev);
  if (handleToolHook(spec, ev, fields)) return undefined;
  const { prompt: rawPrompt, cwd: rawCwd, sessionId } = fields;
  if (spec.requireCwd && !rawCwd) return undefined;
  const prompt = stripInjectedMemory(rawPrompt || "").trim();
  if (!prompt) return undefined;
  return { prompt, cwd: rawCwd || process.cwd(), sessionId };
}

function resolveBankForHook(
  cfg: Config,
  spec: HookSpec,
  fields: { cwd: string; sessionId?: string }
): { cfg: Config; bankId: string; sessionRoot: string } | undefined {
  const sessionRoot = sessionRootDir(spec.harness, fields.sessionId, fields.cwd);
  const derived = deriveBankIdOrSkip(cfg, fields.cwd, spec.harness, sessionRoot);
  if (derived === null) return undefined;
  const resolved = applyBankConfig(cfg, derived, fields.cwd);
  if (resolved.cfg.disabled) {
    log.debug(
      spec.harness,
      "hook skipped: memory off for this directory (disabled, optInOnly, requireGitRepo or a banks override)",
      { bank: resolved.bankId }
    );
    return undefined;
  }
  return { cfg: resolved.cfg, bankId: resolved.bankId, sessionRoot };
}

function readEnabledConfig(spec: HookSpec): Config | undefined {
  const cfg = loadConfig({ harness: spec.harness });
  setLogLevel(cfg.logLevel);
  if (!cfg.disabled) return cfg;
  log.debug(spec.harness, "hook skipped: disabled");
  return undefined;
}

function maybeJournalPrompt(
  spec: HookSpec,
  fields: { prompt: string; sessionId?: string }
): void {
  if (!spec.journalPrompt) return;
  appendJournalTurn(journalPath(spec.harness, fields.sessionId), {
    role: "user",
    content: fields.prompt,
  });
}

function readAcceptedEvent(spec: HookSpec): Record<string, unknown> | undefined {
  if (process.env.HINDSIGHT_DISABLE_HOOKS) return undefined;
  const ev = readHookEvent(spec.harness);
  if (!ev) return undefined;
  if (spec.accept && !spec.accept(ev)) return undefined;
  return ev;
}

function resolveHookContext(spec: HookSpec): HookContext | undefined {
  const ev = readAcceptedEvent(spec);
  if (!ev) return undefined;
  const fields = readPromptFields(spec, ev);
  if (!fields) return undefined;
  const cfg = readEnabledConfig(spec);
  if (!cfg) return undefined;
  maybeJournalPrompt(spec, fields);
  const bank = resolveBankForHook(cfg, spec, fields);
  if (!bank) return undefined;
  const ctx = { spec, ev, ...fields, ...bank };
  const storage = hookStorage({ harness: spec.harness, defer: !!spec.toolHook }, ev, ctx);
  if (storage) return { ...ctx, storage };
}

function shouldStartLiveSync(ctx: HookContext): boolean {
  if (!ctx.sessionId || ctx.ev.source === "poll_event") return false;
  return isLive(ctx.cfg, ctx.spec.harness);
}

function maybeStartLiveSync(ctx: HookContext): string | undefined {
  if (!shouldStartLiveSync(ctx) || !ctx.sessionId) return undefined;
  const transcriptPath = (ctx.ev as { transcript_path?: unknown }).transcript_path;
  startSync(ctx.spec.harness, {
    session_id: ctx.sessionId,
    transcript_path: typeof transcriptPath === "string" ? transcriptPath : undefined,
    cwd: ctx.cwd,
    prompt: ctx.prompt,
  });
  return takePendingContext(notesKey(ctx.spec.harness), ctx.sessionId);
}

function createHookClient(
  ctx: HookContext,
  makeClient: (opts: ClientOpts) => HookClient
): HookClient {
  const { cfg, spec, bankId, cwd, sessionRoot, sessionId } = ctx;
  return makeClient({
    apiUrl: cfg.apiUrl,
    apiToken: cfg.apiToken,
    headers: cfg.apiHeaders,
    headersProvider: commandHeaders(cfg.apiHeadersCommand),
    bank: bankId,
    maxParallelRetains: cfg.maxParallelRetains,
    observationScopes: cfg.observationScopes,
    pageSearchLimit: cfg.pageSearchLimit,
    pageSearchMinScores: cfg.pageSearchMinScores,
    recallOptions: cfg.recallOptions,
    recallTags: resolveRecallTags(
      cfg.recallTags,
      {
        directory: cwd,
        sessionRoot,
        harness: spec.harness,
        bankId,
        sessionId,
      },
      cfg.recallTagGroups,
      cfg.recallTagsMatch
    ),
    recallTagsMatch: cfg.recallTagsMatch,
  });
}

function maybeSeedHookBank(ctx: HookContext, cacheFile: string): void {
  if (ctx.cfg.autoSeed !== false && !existsSync(cacheFile)) {
    startBackgroundSeed(ctx.cwd, { limit: ctx.cfg.seedLimit, harness: ctx.spec.harness });
  }
}

function deliverHookOutput(
  ctx: HookContext,
  liveNotes: string | undefined,
  output: HookOutput
): void {
  const joined = [liveNotes, output.context].filter(Boolean).join("\n\n") || undefined;
  const context = ctx.storage.deliver(joined);
  if (context || output.notice) {
    process.stdout.write(JSON.stringify(ctx.spec.emit(context ?? "", output.notice, ctx.ev)));
  }
}

/** Run one hook invocation: stdin event in, (maybe) an injection object on stdout. */
export async function runHook(
  spec: HookSpec,
  makeClient: (opts: ClientOpts) => HookClient = (o) => new HindsightClient(o)
): Promise<void> {
  const ctx = resolveHookContext(spec);
  if (!ctx) return;
  const liveNotes = maybeStartLiveSync(ctx);
  const client = createHookClient(ctx, makeClient);
  const { cacheFile } = ctx.storage;
  maybeSeedHookBank(ctx, cacheFile);

  const output = await buildHookOutput({
    harness: spec.harness,
    prompt: promptQuery(ctx.prompt, ctx.cfg.injectQueryStrip),
    cfg: ctx.cfg,
    client,
    cacheFile,
    color: spec.color,
    sessionStartReachesModel: spec.sessionStartReachesModel,
  });
  if (needsSeed(ctx.cfg, spec.harness, client, output.pages)) {
    startBackgroundSeed(ctx.cwd, { limit: ctx.cfg.seedLimit, harness: spec.harness });
  }
  deliverHookOutput(ctx, liveNotes, output);
}
