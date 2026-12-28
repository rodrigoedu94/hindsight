/**
 * Shared runtime for the Claude Code `Stop` hook: when a session ends, read its transcript,
 * normalize it, and write it back into the bank so the session compounds into memory. The retain
 * half of the plugin (the `UserPromptSubmit` hook in core/hook.ts is the recall half).
 *
 * Write-back is ON by default, and `retainSessions: false` turns it off for the scope it is set on
 * (global, `harnesses.<name>`, or the resolved bank's `banks.<id>` section) — the same flag the
 * opencode persistent-plugin honors for its mid-session cadence (see core/runtime.ts). It gates
 * ONLY the transcript write-back: recall, git ingest, seeding and the memory tools keep working,
 * which is what separates it from the `disabled` kill switch.
 *
 * The pure logic lives in `buildRetain` (path + client in, void out) so it's unit-testable
 * without stdin; `runRetainHook` is thin plumbing around it, mirroring `runHook`/`buildHookOutput`
 * in core/hook.ts.
 */
import { existsSync } from "node:fs";
import { REQUEST_BUDGET_MS, retainLiveSession } from "./chat";
import {
  applyBankConfig,
  loadConfig,
  resolveBankAt,
  resolveSessionBank,
  usesSessionsApi,
} from "./config";
import { DAEMON_WAIT_RETAIN_MS, ensureDaemon } from "./daemon";
import { diag, readHookEvent } from "./diag";
import { commandHeaders } from "./header-command";
import { describeError, log, setLogLevel } from "./log";
import type { Config } from "./config";
import type { ClientOpts } from "./hindsight";
import { HindsightClient } from "./hindsight";
import type { RetainCursor, RetainCursorStore } from "./retain-cursor";
import { buildRetainStamp, type RetainStamp } from "./retain-stamp";
import {
  fileCursorStore,
  fileUsageCursorStore,
  orphanedCursors,
  readSessionRoot,
  stashPendingContext,
  takePendingContext,
  type OrphanedCursor,
} from "./session-cache";
import { canResumeTranscript, compatibleCapture, isSegmented } from "./session-destination";
import { SESSION_HARNESSES, type SessionOptions } from "./session-events";
import { sessionsUnsupported, type SyncResult } from "./session-sync";
import { turnSessionOptions } from "./session-turns";
import {
  notesKey,
  sessionScope,
  sessionStateDir,
  startSync,
  syncHarnessSession,
} from "./live-entry";
import { notesForUser } from "./live";
import { readClaudeTranscript } from "./transcript";
import { appendJournalTurn, journalPath, readJournalTranscript } from "./turn-journal";
import { stripInjectedMemory } from "./transcript-util";
import { recordUsage, type UsageCursorStore } from "./usage";

/** How long a Stop whose sync failed keeps retrying it in the background. */
const STOP_RETRY_MS = 15 * 60_000;

/** Headroom left before the host's kill: the response still has to come back after the last wait. */
const HOST_DEADLINE_MARGIN_MS = 2000;

import type { TransportTurn } from "./chat";

export interface RetainHookEventFields {
  sessionId?: string;
  transcriptPath?: string;
  cwd?: string;
  /** Dcode's materialized transcript may lag the just-finished assistant response. */
  lastAssistantMessage?: string;
  /** The final reply for the live session only (autoInject "thoughts"); the write-back never reads it. */
  reply?: string;
}

/** Read a harness's transcript file into normalized turns. Claude and Codex use different JSONL
 *  schemas, so each harness supplies its own reader (default: Claude). */
export type TranscriptReader = (path: string) => TransportTurn[];

/** Normalize a harness's `lastAssistantMessage` into the same text its transcript reader would
 *  produce for that message. Harness-specific because the field is not always prose: Dcode sends
 *  `str(content)`, a Python repr, whenever the provider returns content blocks. Defaults to
 *  identity for harnesses that send the reply verbatim. */
export type LastMessageReader = (raw: string) => string;

export interface RetainHookSpec {
  /** Harness name — config `harnesses.<name>` section, {harness} template field, diag records. */
  harness: string;
  /** Seconds the HOST allows this hook before killing it — the same number the installer writes
   *  into its hook registration. It varies (60s for Claude Code and Codex, 30s for Cursor and
   *  Antigravity), and it is the only honest basis for deciding how long a rate-limited write-back
   *  may wait: past it the process is killed mid-write, which is worse than deferring. */
  hostTimeoutSec: number;
  /** Read the fields out of the harness's stdin event (shapes differ per harness). */
  parse(event: Record<string, unknown>): RetainHookEventFields;
  /** Optional event gate for one entry point registered on multiple host events. Evaluated before
   *  config loading or daemon startup, so irrelevant notifications stay cheap no-ops. */
  accept?(event: Record<string, unknown>): boolean;
  /** Harness-specific transcript parser. Defaults to the Claude JSONL reader. */
  readTranscript?: TranscriptReader;
  /** Harness-specific decoder for `lastAssistantMessage`. Defaults to identity. */
  readLastMessage?: LastMessageReader;
  /** Decoder for `reply`, the live session's copy of the final reply. Defaults to identity. */
  readReply?: LastMessageReader;
  /** Which client started the session, read from the transcript — gates `skipOriginators`. Only
   *  Codex records one (core/transcript-codex.ts). */
  originator?(transcriptPath: string): string | undefined;
  /**
   * Hosts that expose no durable transcript retain from the plugin's OWN per-session journal
   * (core/turn-journal.ts) instead of a host file: the prompt hook has already appended the user
   * turn, and this closes the turn with the reply read out of the Stop event.
   *
   * Declaring it here rather than in `parse` is what keeps `parse` pure — resolving the reply is a
   * read of the ephemeral transcript the host is about to delete, and closing the turn is a write.
   */
  /**
   * Whether this Stop hook can show the user a message (Claude Code's `systemMessage`). A late
   * session thought always waits for the next prompt to reach the agent; where the host can, the
   * user also sees it now. It used to keep the agent going with `decision: "block"`, which Claude
   * Code shows as "Stop hook error": the user read memory at work as a failure.
   */
  stopShowsNotes?: boolean;
  journal?: {
    /** The assistant reply for this turn, from the Stop event. "" when the host sent none. */
    assistantText(event: Record<string, unknown>): string;
  };
}

/** Minimal client shape `buildRetain` needs — `HindsightClient` satisfies it structurally. The
 *  capability probe is part of the contract: appending to a document is only safe against a server
 *  that can deduplicate a resubmitted write (see core/retain-cursor.ts), into a bank that keeps
 *  document text to append to (#4613). */
interface RetainClient {
  retain: HindsightClient["retain"];
  supportsAppendRetain: HindsightClient["supportsAppendRetain"];
}

// Stop can arrive before the final reply is flushed. Only an assistant turn
// can be the same reply, even when the user sent exactly the same text.
function includeStopReply(turns: TransportTurn[], raw?: string, decode?: LastMessageReader) {
  if (!raw) return;
  const content = stripInjectedMemory(decode?.(raw) ?? raw).trim();
  if (!content) return;
  const last = turns.at(-1);
  if (last?.role === "assistant" && last.content === content) return;
  turns.push({ role: "assistant", content, timestamp: new Date().toISOString() });
}

/**
 * Pure retain logic: read the transcript, and if it has any usable turns, upsert the full
 * conversation under `conversation:<sessionId>`. A transcript with no usable turns (e.g. only
 * tool calls / meta lines) is a no-op — nothing worth remembering. Fail-open: never throws.
 */
export async function buildRetain(args: {
  harness: string;
  sessionId: string;
  transcriptPath: string;
  /** Absent when write-back is off: usage is still recorded, nothing is retained (#5391). */
  client?: RetainClient;
  readTranscript?: TranscriptReader;
  lastAssistantMessage?: string;
  readLastMessage?: LastMessageReader;
  /** Configured retainTags/retainMetadata, already resolved for this session (core/retain-stamp.ts). */
  stamp?: RetainStamp;
  /** Injectable for tests; defaults to the per-session temp file (a Stop hook has no memory). */
  cursors?: RetainCursorStore;
  /** Absolute time the host will kill this process; bounds any rate-limit retry. */
  retryUntil?: number;
  cwd?: string;
  /** Resolved bank, recorded on the usage line. */
  bankId?: string;
  /** Injectable for tests; defaults to the per-session temp file. */
  usageCursors?: UsageCursorStore;
  /** The session to send the turns to instead of writing them back (core/session-turns.ts). */
  session?: SessionOptions;
}): Promise<void> {
  const { harness, sessionId, transcriptPath, client } = args;
  const readTranscript = args.readTranscript ?? readClaudeTranscript;

  const turns = readTranscript(transcriptPath);
  includeStopReply(turns, args.lastAssistantMessage, args.readLastMessage);
  const segmented = isSegmented({ harness, sessionId });
  // Stop fires once the reply is finished, so every turn in the transcript is complete.
  recordUsage({
    harness,
    sessionId,
    bankId: args.bankId ?? "",
    turns,
    cursors: args.usageCursors ?? fileUsageCursorStore(harness),
    lastTurnComplete: true,
    // The host has usually not flushed this turn's final reply yet — and that is
    // the message carrying the credit line. Re-emit the previous turn so the next
    // Stop, reading a complete transcript, corrects it. See recordUsage.
    reviseLastTurn: true,
  });

  if (!client) return;
  const startTs = turns[0]?.timestamp ?? new Date().toISOString();
  const t0 = Date.now();
  try {
    const outcome = await retainLiveSession(
      client as HindsightClient,
      sessionId,
      turns,
      startTs,
      harness,
      {
        cursors: args.cursors ?? fileCursorStore(harness),
        segmented,
        stamp: args.stamp,
        directory: args.cwd,
        retryUntil: args.retryUntil,
        transcriptPath,
        session: args.session,
        turnEnd: true,
      }
    );
    if (outcome === "skipped") return;
    diag(harness, "retain_ok", { ms: Date.now() - t0, turns: turns.length, session: sessionId });
  } catch (e) {
    log.warn(harness, "session write-back failed", {
      error: describeError(e),
    });
    diag(harness, "retain_failed", {
      ms: Date.now() - t0,
      error: describeError(e),
      session: sessionId,
    });
  }
}

/** A session must be this quiet before another one replays its write-back: a session that is
 *  still running retries on its own next Stop, and two processes writing one document race. */
const ORPHAN_IDLE_MS = 30 * 60 * 1000;
/** Past this a failed session is given up on: its transcript is likely gone. */
const ORPHAN_MAX_AGE_MS = 3 * 24 * 60 * 60 * 1000;

function replayWithoutRoot(cfg: Config, bank: string, transcriptPath?: string) {
  const needsLocation = cfg.optInOnly || cfg.requireGitRepo || Object.keys(cfg.paths).length > 0;
  if (transcriptPath && needsLocation) return;
  return applyBankConfig(cfg, bank);
}

function replayFromRoot(
  base: Config,
  { bank, projectDir, directory }: RetainCursor,
  harness: string,
  first: string
) {
  const root = { directory: first, projectDir };
  const target = resolveBankAt(base, harness, directory ?? first, root);
  if (target?.bankId !== bank) return;
  if (!directory || directory === first) return target;
  const start = resolveBankAt(base, harness, first, root);
  if (start?.cfg.retainSessions && compatibleCapture(target.cfg, start.cfg)) return target;
}

function replayDestination(base: Config, cursor: RetainCursor, ref: ReplayRef) {
  const first = readSessionRoot(ref.harness, ref.sessionId);
  if (cursor.directory && !first) return;
  // A retry can check an existing binding, never establish one for an old cursor.
  const target = first
    ? replayFromRoot(base, cursor, ref.harness, first)
    : replayWithoutRoot(base, cursor.bank, ref.transcriptPath);
  if (!target?.cfg.retainSessions) return;
  if (canResumeTranscript(ref, target, { requireBinding: Boolean(first) })) return target;
}

interface ReplayOptions {
  harness: string;
  /** The session this Stop is for: its own write-back already ran. */
  currentSessionId: string;
  /** Config before any bank override: each orphan is resolved against its OWN bank. */
  cfg: Config;
  /** Defaults to a plain client: each orphan's bank is only known here. */
  makeClient?: (opts: ClientOpts) => RetainClient;
  readTranscript?: TranscriptReader;
  /** Reads back from the HOST an orphan whose cursor names no transcript file: the persistent-plugin
   *  runtime holds its turns in memory (core/runtime.ts). Absent, such an orphan is skipped. */
  fetchTurns?: (sessionId: string) => Promise<TransportTurn[]>;
  /** The harness's originator reader: an orphan from a `skipOriginators` client stays unwritten. */
  originator?: RetainHookSpec["originator"];
  deadline: number;
  /** Injectable for tests. */
  orphans?: OrphanedCursor[];
  cursors?: RetainCursorStore;
}

interface ReplayRef {
  harness: string;
  sessionId: string;
  transcriptPath?: string;
}

async function readOrphan(args: ReplayOptions, ref: ReplayRef, cfg: Config) {
  const { harness, sessionId, transcriptPath } = ref;
  if (transcriptPath && cfg.skipOriginators.length) {
    const originator = args.originator?.(transcriptPath);
    if (originator && cfg.skipOriginators.includes(originator)) return;
  }
  try {
    if (!transcriptPath) return await args.fetchTurns?.(sessionId);
    return (args.readTranscript ?? readClaudeTranscript)(transcriptPath);
  } catch (e) {
    // A missing host session or a damaged file leaves this cursor owed but cannot stop the others.
    diag(harness, transcriptPath ? "retain_replay_failed" : "retain_replay_unavailable", {
      error: describeError(e),
      session: sessionId,
    });
  }
}

/**
 * Re-send the write-backs of this harness's OTHER sessions whose last one failed (#6097).
 *
 * The cursor of a failed session says so (`dirty` or `pending`), but only that session's own next
 * Stop reads it — a session that ended on a failure kept its last turns out of the bank forever.
 * Any later Stop of the same harness now picks it up: the transcript is re-read with this harness's
 * own reader and written exactly as that session's next Stop would have, through the same cursor,
 * so a write that did land collapses into its original operation server-side. The persistent-plugin
 * runtime (core/runtime.ts) also runs it after each of its own successful saves, reading an orphan's
 * turns back from the host through `fetchTurns`, since those sessions have no transcript file (#6559).
 *
 * ponytail: the idle window is the only guard against replaying a session that is still running in
 * another process; a session resumed at the very moment of a replay can race it. A per-session
 * lock file would close that if it is ever seen.
 */
export async function replayOrphanedSessions(args: ReplayOptions): Promise<void> {
  const { harness } = args;
  const orphans =
    args.orphans ??
    orphanedCursors(harness, { idleMs: ORPHAN_IDLE_MS, maxAgeMs: ORPHAN_MAX_AGE_MS });
  const cursors = args.cursors ?? fileCursorStore(harness);
  for (const { sessionId, cursor } of orphans) {
    if (sessionId === args.currentSessionId) continue;
    // Never start one that cannot finish before the host kills this process.
    if (Date.now() + REQUEST_BUDGET_MS > args.deadline) return;
    // A cursor with no file is a persistent-plugin session: only its host can give its turns back.
    const transcriptPath = cursor.paths?.at(-1);
    if (transcriptPath ? !existsSync(transcriptPath) : !args.fetchTurns) continue;
    const ref = { harness, sessionId, transcriptPath };
    const target = replayDestination(args.cfg, cursor, ref);
    if (!target) continue;
    const { cfg, bankId } = target;
    const transcript = await readOrphan(args, ref, cfg);
    if (!transcript || !canResumeTranscript(ref, target)) continue;
    const segmented = isSegmented(ref) || Boolean(cursor.segments?.length);
    // Only the original session's next Stop can assign a new suffix to a bank.
    // retainLiveSession verifies the saved prefix before replaying the failed write.
    const turns = segmented ? transcript.slice(0, cursor.turns) : transcript;
    const client = (args.makeClient ?? ((o) => new HindsightClient(o)))({
      apiUrl: cfg.apiUrl,
      apiToken: cfg.apiToken,
      headers: cfg.apiHeaders,
      headersProvider: commandHeaders(cfg.apiHeadersCommand),
      bank: bankId,
      maxParallelRetains: cfg.maxParallelRetains,
      observationScopes: cfg.observationScopes,
    });
    const t0 = Date.now();
    try {
      const outcome = await retainLiveSession(
        client as HindsightClient,
        sessionId,
        turns,
        turns[0]?.timestamp ?? new Date().toISOString(),
        harness,
        {
          cursors,
          replayCursor: cursor,
          stamp: cursor.stamp,
          segmented,
          retryUntil: args.deadline,
          transcriptPath,
          // A session that went through the sessions API finishes there: written back here as
          // well, its turns would land in the document twice.
          ...(cursor.session
            ? { session: turnSessionOptions(cfg, sessionId, harness, cursor.stamp), turnEnd: true }
            : {}),
        }
      );
      if (outcome === "skipped") continue;
      diag(harness, "retain_replayed", { ms: Date.now() - t0, session: sessionId });
    } catch (e) {
      // Still owed: the cursor keeps saying so, and the next Stop tries again. The others would
      // most likely fail the same way, and each try can cost this hook a request's full timeout.
      diag(harness, "retain_replay_failed", { error: describeError(e), session: sessionId });
      return;
    }
  }
}

function canStreamStop(
  spec: RetainHookSpec,
  target: { cfg: Config; bankId: string },
  { sessionId, transcriptPath }: { sessionId: string; transcriptPath: string }
): boolean {
  if (!SESSION_HARNESSES[spec.harness] || !usesSessionsApi(target.cfg, spec.harness)) return false;
  if (isSegmented({ harness: spec.harness, sessionId })) return false;
  if (target.cfg.skipOriginators.includes(spec.originator?.(transcriptPath) ?? "")) return false;
  return !sessionsUnsupported(sessionStateDir(sessionId), sessionScope(sessionId, target));
}

/** Run one Stop-hook invocation: stdin event in, no stdout output (a Stop hook injects nothing). */
export async function runRetainHook(
  spec: RetainHookSpec,
  makeClient: (opts: ClientOpts) => RetainClient = (o) => new HindsightClient(o)
): Promise<void> {
  // Anti-recursion: the codebase survey's own headless claude session (core/survey.ts) sets this
  // so its hooks are a no-op — it must not retain its own survey session's transcript.
  if (process.env.HINDSIGHT_DISABLE_HOOKS) return;
  // The host started counting when it spawned us, which is near enough to now: everything above
  // is synchronous. A margin keeps the kill from landing between our last wait and its response.
  const hostDeadline = Date.now() + spec.hostTimeoutSec * 1000 - HOST_DEADLINE_MARGIN_MS;

  const ev = readHookEvent(spec.harness);
  if (!ev) return;
  if (spec.accept && !spec.accept(ev)) return;
  const parsed = spec.parse(ev);
  const { sessionId, cwd: rawCwd, lastAssistantMessage, reply } = parsed;
  const cwd = rawCwd || process.cwd();
  let transcriptPath = parsed.transcriptPath;
  let readTranscript = spec.readTranscript;

  let cfg = loadConfig({ harness: spec.harness });
  setLogLevel(cfg.logLevel);
  if (cfg.disabled) return;

  // A journal harness closes the turn HERE, at the first point past the kill switch: the host's
  // copy of the reply is ephemeral (ZCode deletes its Stop transcript the moment this hook
  // returns), so it has to be read before anything that can block or fail. Reading the journal
  // back as the transcript is what makes the rest of this function identical to every other
  // harness's — the same full conversation, planned against the same retain cursor.
  if (spec.journal) {
    transcriptPath = journalPath(spec.harness, sessionId);
    readTranscript = readJournalTranscript;
    appendJournalTurn(transcriptPath, {
      role: "assistant",
      content: spec.journal.assistantText(ev),
    });
  }

  if (!transcriptPath) return;

  const baseCfg = cfg;
  const location = { harness: spec.harness, sessionId, cwd, transcriptPath };
  const resolved = resolveSessionBank(cfg, location);
  if (!resolved) return;
  const { sessionRoot } = resolved;
  cfg = resolved.cfg;
  const bankId = resolved.bankId;
  if (cfg.disabled) return; // per-bank opt-out (banks.<id> override)

  // With `sessionsApi` (default) or autoInject "thoughts", a harness whose transcript the plugin reads streams the
  // conversation into a Hindsight session (a server with sessions, core/session-sync.ts; one that answers 404
  // is marked unsupported and written back per turn): the end of the turn goes to the session, and
  // the session saves the turn into this same `conversation:<session>` document — so nothing is
  // written back from here, and only usage is recorded (`retainSessions: false` reaches the session
  // as `document: false`, see sessionOptions; with no live session either there is nothing to stream).
  // Once a session is in use the plugin never also writes back itself, even when this sync fails:
  // the document would get the turn twice when the session saves it later. With the memory
  // watcher, a note written after the agent's last tool call is handed over now as a reason to go
  // on, where the harness allows it, instead of waiting a turn.
  if (sessionId && canStreamStop(spec, resolved, { sessionId, transcriptPath })) {
    await ensureDaemon(cfg, spec.harness, { waitMs: DAEMON_WAIT_RETAIN_MS });
    const stopReply = reply ? { reply: spec.readReply?.(reply) ?? reply } : {};
    let synced: SyncResult | null = null;
    let failed = false;
    try {
      synced = await syncHarnessSession(
        spec.harness,
        {
          session_id: sessionId,
          transcript_path: transcriptPath,
          cwd,
          ...stopReply,
        },
        { cfg, bankId },
        true
      );
    } catch (e) {
      failed = true;
      diag(spec.harness, "session_sync_failed", { error: describeError(e) });
      // Nothing after a Stop sends this turn again: hand it to a background sync that retries while
      // the server comes back. The messages are safe to resend (they carry their ids).
      startSync(spec.harness, {
        session_id: sessionId,
        transcript_path: transcriptPath,
        cwd,
        ...stopReply,
        turn_end: true,
        retry_until: Date.now() + STOP_RETRY_MS,
      });
    }
    // A late note waits for the next prompt, headless runs included (`claude -p`, a scheduled job).
    // Those used to be held open: the hook waited up to 25 s for a running check and handed its note
    // back as `decision: "block"`, then asked once more for any thought lines the agent owed. On
    // sde-bench (2026-12-14, 408 tasks) that reopened half the runs after the agent had finished, at
    // 1.5 extra model calls a task: of 256 reopenings 37 were credited and 94 called wrong, since a
    // thought judged against work the agent has since finished is mostly stale.
    // A server that answered 404 (sessions off, or older than them) took nothing: fall through and
    // write this turn back like any other. Returning here lost the turn it was found on.
    if ((synced && !synced.unsupported) || failed) {
      const notes = [
        takePendingContext(notesKey(spec.harness), sessionId),
        ...(synced?.notes ?? []),
      ]
        .filter(Boolean)
        .join("\n\n");
      if (notes) {
        stashPendingContext(notesKey(spec.harness), sessionId, notes); // the next prompt hands it over
        if (spec.stopShowsNotes)
          process.stdout.write(JSON.stringify({ systemMessage: notesForUser(notes) }));
      }
      await buildRetain({
        harness: spec.harness,
        sessionId,
        transcriptPath,
        readTranscript,
        lastAssistantMessage,
        readLastMessage: spec.readLastMessage,
        retryUntil: hostDeadline,
        bankId,
      });
      return;
    }
  }
  // Checked only HERE, after the bank is resolved, so a `banks.<id>` section can turn write-back
  // back on for one repo under a global `retainSessions: false` (and vice versa). Before the
  // daemon start below: a session that writes nothing has no reason to bring a server up. It still
  // reads the transcript, because usage is recorded either way — it is a local file (#5391).
  let client: RetainClient | undefined;
  const originator =
    cfg.retainSessions && cfg.skipOriginators.length
      ? spec.originator?.(transcriptPath)
      : undefined;
  if (!cfg.retainSessions) {
    diag(spec.harness, "retain_disabled", { bank: bankId, session: sessionId });
  } else if (originator && cfg.skipOriginators.includes(originator)) {
    diag(spec.harness, "retain_skipped_originator", {
      bank: bankId,
      session: sessionId,
      originator,
    });
  } else {
    // Last chance to get the daemon up: this is the write path, and a session whose daemon never
    // started would otherwise lose its whole conversation. The Stop hook has the longest budget of
    // any hook and nothing is waiting on its result, so it can afford the longer wait.
    // Deliberately NOT gated on the result — retain proceeds either way, so an unreachable daemon
    // produces the same `retain_failed` diagnostic as an unreachable Cloud/self-hosted server.
    await ensureDaemon(cfg, spec.harness, { waitMs: DAEMON_WAIT_RETAIN_MS });
    client = makeClient({
      apiUrl: cfg.apiUrl,
      apiToken: cfg.apiToken,
      headers: cfg.apiHeaders,
      headersProvider: commandHeaders(cfg.apiHeadersCommand),
      bank: bankId,
      maxParallelRetains: cfg.maxParallelRetains,
      observationScopes: cfg.observationScopes,
    });
  }

  if (client && !canResumeTranscript(location, resolved)) return;
  const stamp = buildRetainStamp(cfg, {
    directory: cwd,
    sessionRoot,
    harness: spec.harness,
    bankId,
    sessionId: sessionId || "no-session",
  });
  await buildRetain({
    ...location,
    sessionId: sessionId || "no-session",
    client,
    readTranscript,
    lastAssistantMessage,
    readLastMessage: spec.readLastMessage,
    retryUntil: hostDeadline,
    bankId,
    stamp,
    // Claude Code and Codex reach this only when their own stream found no sessions on the server.
    ...(sessionId && !SESSION_HARNESSES[spec.harness] && usesSessionsApi(cfg, spec.harness)
      ? { session: turnSessionOptions(cfg, sessionId, spec.harness, stamp) }
      : {}),
  });

  // No client means this Stop saves nothing (write-back off, or a skipped originator), so it
  // deliberately starts no daemon just to retry other sessions' failed saves: the user's own next
  // Stop, which does save, runs that retry.
  if (client)
    await replayOrphanedSessions({
      harness: spec.harness,
      currentSessionId: sessionId || "no-session",
      cfg: baseCfg,
      makeClient,
      readTranscript,
      originator: spec.originator,
      deadline: hostDeadline,
    });
}
