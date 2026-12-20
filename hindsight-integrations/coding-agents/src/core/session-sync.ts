/**
 * The conversation as a Hindsight session (servers with `POST .../sessions/{id}`): the
 * plugin only streams the conversation and hands notes over. Saving the conversation into memory
 * and, with `autoInject: "thoughts"`, the live session (what a moment is, what the agent was already
 * told, the reflect question) all happen on the server.
 *
 * One sync reads the transcript's new complete lines, sends them as session messages (plus the
 * files the work changed, when a tool that can change them just ran and they moved), and returns the notes the server has
 * not handed out yet. Save progress after every confirmed batch: a server that drops saved turns
 * only keeps enough message ids to deduplicate the latest request.
 *
 * On a server without sessions the first sync answers `unsupported`: the Stop hook then writes the
 * conversation back itself (core/retain-hook.ts), and there is no live session.
 */
import { createHash } from "node:crypto";
import { closeSync, mkdirSync, openSync, readFileSync, rmSync, statSync } from "node:fs";
import { join } from "node:path";
import { messageParts } from "./session-boundaries";
import { writeFileAtomic } from "./session-cache";
import { conversationDocument } from "./chat";
import { isLive, type Config } from "./config";
import { resolveRetainScopes, type HindsightClient } from "./hindsight";
import { buildRetainStamp } from "./retain-stamp";
import type {
  EventsOf,
  FileChange,
  SessionMessage,
  SessionThought,
  SessionOptions,
} from "./session-events";
import {
  addCodexToolMessages,
  applyCommandFailures,
  distinctResults,
  codexDelivery,
  type PendingCodexCommands,
} from "./session-codex-tools";
import {
  addClaudeToolMessages,
  claudeNoteIds,
  type PendingClaudeTools,
} from "./session-claude-tools";
import { ownSessionLines, stripInjectedMemory } from "./transcript-util";
import { diag } from "./diag";
import { jsonlLines } from "./jsonl";
import { describeError } from "./log";
import { sleep } from "./util";
import { renderNote, sourceFiles } from "./live";

/** A crashed or killed holder leaves its lock behind; past this age anyone may take it. */
const STALE_LOCK_MS = 60_000;
/** How long a sync waits for another one to finish: the prompt and turn end it carries
 *  exist only in this process, so it waits rather than drop them. */
const LOCK_WAIT_MS = 5_000;
const APPEND_TIMEOUT_MS = 10_000;
/** Messages per append: a long transcript read for the first time goes in a few requests. */
const BATCH = 200;
/** What memory must mind in a coding session, added to the server's own question at every check
 *  (`state.thought_query`, kept by the server until changed). The server's question serves any agent;
 *  these are the code-specific rules the published start reflect asks for (`buildReflectQuery`), plus
 *  the two lines the server's question carried until 2026-12-17. */
export const THOUGHT_QUERY =
  "This is coding work in a software repository. Report recorded DECISIONS and their rationale, never the " +
  "current implementation: what the code does (a commit's diff, how a function works now) is a state, never " +
  "a decision, and does not supersede a recorded decision however recent; say it departs from the decision. " +
  "When a decided rule bears on my work, reproduce it COMPLETELY and VERBATIM: every condition, value, " +
  "carve-out and exception. Memory saw the code as it was then, not as it is now: never say what a file " +
  "holds now.";

export type SessionClient = Pick<HindsightClient, "appendSession">;

/** A single JSONL record can span several requests. */
interface BatchPosition {
  at: number;
  end: number;
  index: number;
}

/** What the plugin keeps per session between hooks. */
export interface SessionSyncState {
  /** Bytes of the transcript already sent. */
  offset: number;
  /** Last confirmed message within a read that still has batches outstanding. */
  through?: BatchPosition;
  /** The last note handed to the hooks to deliver; sent back as `acked_thought`. */
  ack: number;
  /** The changed files last sent, by hash. */
  filesHash: string;
  /** Whether the session's options were sent (the first append creates the session). */
  opened: boolean;
  /** The bank the session was opened in. A session that moves into another repo continues in that
   *  repo's bank, where it is a new session: its options go again, or it starts there with live off
   *  and no harness (seen in beta: sessions that cd'd between repos had 0 checks in the second). */
  bank?: string;
  /** The server has no sessions: no live session, and the plugin writes the conversation back itself. */
  unsupported: boolean;
  /** Prompts the prompt hook already sent, by hash, so the transcript's copy is not sent again. */
  prompts: string[];
  /** Final replies the Stop hook already sent, by hash, likewise. */
  replies: string[];
  claudeTools?: PendingClaudeTools;
  codexCommands?: PendingCodexCommands;
  codexFailed?: string[];
  /** A rollout can report the same item twice, on either side of a hook read. */
  codexResults?: ReturnType<typeof distinctResults>;
  codexMirror?: { response: boolean; key: string };
}

export const emptySyncState = (): SessionSyncState => ({
  offset: 0,
  ack: 0,
  filesHash: "",
  opened: false,
  unsupported: false,
  prompts: [],
  replies: [],
});

const hash = (s: string): string => createHash("sha1").update(s).digest("hex");
/** A prompt or reply as both its hook and the transcript see it: a hook gets it trimmed, the
 *  transcript keeps its newline. */
const textHash = (s: string): string => hash(s.trim());

function loadState(file: string): SessionSyncState {
  try {
    return {
      ...emptySyncState(),
      ...(JSON.parse(readFileSync(file, "utf8")) as Partial<SessionSyncState>),
    };
  } catch {
    return emptySyncState();
  }
}

/** Whether this session already found the server without sessions (read without the lock). */
export function sessionsUnsupported(dir: string): boolean {
  return loadState(join(dir, "session.json")).unsupported;
}

async function lock(path: string, waitMs: number): Promise<boolean> {
  const deadline = Date.now() + waitMs;
  for (;;) {
    try {
      closeSync(openSync(path, "wx"));
      return true;
    } catch {
      try {
        if (Date.now() - statSync(path).mtimeMs > STALE_LOCK_MS) {
          rmSync(path, { force: true });
          continue;
        }
      } catch {
        continue; // released between our two calls: try again at once
      }
      if (Date.now() >= deadline) return false;
      await sleep(50);
    }
  }
}

interface TranscriptEvents {
  at: number;
  end: number;
  sessionId?: unknown;
  requestSessionId?: unknown;
  forkedFrom?: unknown;
  response: boolean;
  delivery?: ReturnType<typeof codexDelivery>;
  noteIds?: Set<string>;
  events: SessionMessage[];
}

function mirrorKey(message: SessionMessage): string {
  const call = message.tool_calls?.[0];
  return call ? `call:${call.id}` : `${message.role}:${textHash(message.content ?? "")}`;
}

/** Completed items are authoritative for user prompts and the tools inside a code-mode exec. */
function codexSources(lines: TranscriptEvents[]) {
  const completed = lines.filter((line) => !line.response);
  return {
    users: completed.some((line) => line.events[0]?.role === "user"),
    actions: completed.some((line) => line.events[0]?.tool_calls),
  };
}

function fallbackCovered(
  line: TranscriptEvents,
  sources: ReturnType<typeof codexSources>
): boolean {
  if (!line.response) return false;
  const message = line.events[0];
  if (message.role === "user") return sources.users;
  return sources.actions && message.tool_calls?.[0]?.function.name === "exec";
}

function isMirror(state: SessionSyncState, line: TranscriptEvents): boolean {
  const previous = state.codexMirror;
  const key = mirrorKey(line.events[0]);
  if (previous?.key === key && previous.response !== line.response) {
    delete state.codexMirror;
    return true;
  }
  state.codexMirror = { response: line.response, key };
  return false;
}

interface TranscriptSource {
  harness: string;
  sessionId: string;
  transcriptPath?: string;
  turnEnd?: boolean;
  eventsOf: EventsOf;
  /** Tests only: a smaller line cap than jsonl's 64MB. */
  maxLineBytes?: number;
}

function sessionLines(
  lines: TranscriptEvents[],
  state: SessionSyncState,
  source: TranscriptSource
) {
  if (source.harness === "codex") return codexSessionLines(lines, state, source);
  // A fork's or a continuation's copied history is already in its parent's session: skip it, by the
  // same rule as the Stop hook's write-back (#7605). It sits at the top of the file, so in the first read.
  // The session's own id is the hook's, not the file's last one as in the write-back: a first read
  // may hold only a continuation's copied lines, all under the old id. Claude Code names its
  // transcript lines with the same session_id it hands the hook (checked on 2.1.351, forks included).
  const own = ownSessionLines(lines, source.sessionId);
  if (source.harness === "claude-code" && source.transcriptPath) {
    state.claudeTools = addClaudeToolMessages(own, source.transcriptPath, state.claudeTools);
  }
  return own;
}

function ensureFinalLine(lines: TranscriptEvents[], state: SessionSyncState) {
  if (lines.length || !state.codexCommands) return;
  lines.push({ at: state.offset, end: state.offset, response: false, events: [] });
}

function codexSessionLines(
  lines: TranscriptEvents[],
  state: SessionSyncState,
  source: TranscriptSource
) {
  const sources = codexSources(lines);
  for (const line of lines) {
    if (!line.events.length || line.events[0].role === "tool") continue;
    // Keep the tool result even when the call was already sent with the response.
    if (fallbackCovered(line, sources) || isMirror(state, line)) line.events.shift();
  }
  // Stop can arrive after the last line was read. Give any outstanding reply a batch position.
  if (source.turnEnd) ensureFinalLine(lines, state);
  state.codexFailed = applyCommandFailures(lines, state.codexFailed);
  state.codexCommands = addCodexToolMessages(lines, source, state.codexCommands);
  state.codexResults = distinctResults(lines, state.codexResults);
  return lines;
}

function transcriptStart(path: string, state: SessionSyncState): number | undefined {
  try {
    if (statSync(path).size >= (state.through?.end ?? state.offset)) return state.offset;
  } catch {
    return undefined;
  }
  // A shorter file replaced the previous transcript. Its calls cannot answer the old ones.
  state.offset = 0;
  delete state.through;
  delete state.codexCommands;
  delete state.codexFailed;
  delete state.claudeTools;
  delete state.codexMirror;
  delete state.codexResults;
  return 0;
}

function parseRecord(text: string): Record<string, unknown> | undefined {
  try {
    const line: unknown = JSON.parse(text);
    if (line && typeof line === "object") return line as Record<string, unknown>;
  } catch {
    // Ignore malformed records and keep the complete lines that follow.
  }
}

/**
 * The transcript's new complete lines as messages; a half-written last line waits for next time.
 *
 * Read and decoded one line at a time (jsonlLines). It used to read the whole delta into one buffer
 * and decode it as one string: a turn that wrote more than ~512MB threw ERR_STRING_TOO_LONG, the
 * offset never moved, and every later sync of that session failed the same way (#7658). A line over
 * the cap, or one the harness's reader throws on, is skipped with a diag line and the offset moves
 * past it, so one bad record can not block the session either.
 */
function readNew(
  source: TranscriptSource,
  state: SessionSyncState
): { lines: TranscriptEvents[]; offset: number } {
  const { transcriptPath: transcript, eventsOf, harness, maxLineBytes } = source;
  if (!transcript) return { lines: [], offset: state.offset };
  const from = transcriptStart(transcript, state);
  if (from === undefined) return { lines: [], offset: state.offset };
  let offset = from;
  // Per line, only what the fork rule below reads and the line's messages: keeping the parsed lines
  // would keep every huge tool output in memory until the read ends.
  const lines: TranscriptEvents[] = [];
  try {
    for (const { text, at, end } of jsonlLines(transcript, { from, maxLineBytes })) {
      offset = end;
      if (text === undefined) {
        diag(harness, "session_line_skipped", { offset: at, bytes: end - at - 1 });
        continue;
      }
      const l = parseRecord(text);
      if (!l) continue;
      let events: SessionMessage[];
      try {
        events = eventsOf(l, at);
      } catch (e) {
        diag(harness, "session_line_unreadable", { offset: at, error: describeError(e) });
        continue;
      }
      lines.push({
        at,
        end,
        response: l.type === "response_item",
        delivery: codexDelivery(source, l, at),
        noteIds: claudeNoteIds(harness, l),
        sessionId: l.sessionId,
        requestSessionId: l.requestSessionId,
        forkedFrom: l.forkedFrom,
        events,
      });
    }
  } catch (e) {
    // What was read so far stands: the offset is the end of its last full line.
    diag(harness, "session_read_failed", { offset, error: describeError(e) });
  }
  return { lines, offset };
}

function sentByHook(message: SessionMessage, state: SessionSyncState): boolean {
  if (message.content === undefined) return false;
  const seen =
    message.role === "user" ? state.prompts : message.role === "assistant" ? state.replies : null;
  if (!seen) return false;
  const index = seen.indexOf(textHash(message.content));
  if (index < 0) return false;
  seen.splice(index, 1);
  return true;
}

function* pendingMessages(lines: TranscriptEvents[], through?: BatchPosition) {
  for (const { at, end, events } of lines) {
    if (through && at < through.at) continue;
    const start = at === through?.at ? through.index + 1 : 0;
    const parts = events.flatMap(messageParts);
    for (let index = start; index < parts.length; index++) {
      yield { message: parts[index], position: { at, end, index } };
    }
  }
}

function* appendBatches(
  lines: TranscriptEvents[],
  hooks: SessionMessage[],
  through?: BatchPosition,
  sendTools = true
) {
  let batch: SessionMessage[] = [];
  let position: BatchPosition | undefined;
  for (const item of pendingMessages(lines, through)) {
    const { message } = item;
    const tool = message.role === "tool" || message.tool_calls?.length;
    if (!sendTools && tool) continue;
    if (batch.length === BATCH) {
      yield { messages: batch, through: position };
      batch = [];
    }
    batch.push(message);
    position = item.position;
  }
  // Hook-only messages have no line to resume from. Keep them together with the turn end.
  if (batch.length + hooks.length > BATCH) {
    yield { messages: batch, through: position };
    batch = [];
  }
  yield { messages: batch.concat(hooks), through: undefined };
}

export interface SyncResult {
  /** Rendered notes to deliver, oldest first. */
  notes: string[];
  /** The server has no sessions. */
  unsupported: boolean;
  /** The server is still checking the latest moment: a note may follow. */
  checking?: boolean;
}

/**
 * Send the session what happened since the last sync, and take the notes it has for the agent.
 * The prompt being submitted and the turn's end are what this hook knows and the transcript may
 * not have yet (the prompt is also recorded so its transcript copy is skipped).
 */
export async function syncSession(
  args: TranscriptSource & {
    cwd: string;
    dir: string;
    /** The bank this append goes to (the client's); a change reopens the session there. */
    bankId?: string;
    client: SessionClient;
    /** How the session is set up; built only for the append that opens it. */
    options: () => SessionOptions;
    prompt?: { text: string };
    /** The turn's final reply, from the Stop hook: the transcript may not hold it yet when the turn
     *  ends (Claude Code writes it after Stop runs), and it is the message that credits memory. */
    reply?: string;
    files?: (cwd: string) => FileChange[];
    /** false = tool calls and their output are not sent (`retainActions`, #7588): the server would
     *  save each call as an action line. The files they changed still go as `state`. */
    sendTools?: boolean;
  }
): Promise<SyncResult> {
  const none: SyncResult = { notes: [], unsupported: false };
  mkdirSync(args.dir, { recursive: true });
  const lockFile = join(args.dir, "session.lock");
  const stateFile = join(args.dir, "session.json");
  if (!(await lock(lockFile, LOCK_WAIT_MS))) {
    // Only Stop may carry the final reply. Its caller retries failures in the background.
    if (args.turnEnd) throw new Error("Session lock timed out at turn end");
    return none;
  }
  try {
    const state = loadState(stateFile);
    if (state.unsupported) return { ...none, unsupported: true };
    if (args.bankId && state.bank !== args.bankId) {
      // Only what happens from here on goes to the new bank: the offset stays, so the transcript
      // already sent is not sent (and saved, and paid for) a second time.
      if (state.bank) {
        state.opened = false;
        state.ack = 0;
        state.filesHash = "";
        delete state.codexMirror;
        delete state.codexResults;
        delete state.codexCommands;
        delete state.codexFailed;
        delete state.claudeTools;
      }
      state.bank = args.bankId;
    }
    // Replaying the read reconstructs pending tools, mirrored events and prompt hashes.
    // Until its last batch, only the confirmed position and the session opening are durable.
    const read = readNew(args, state);
    const checkpoint = structuredClone(state);
    const own = sessionLines(read.lines, state, args);
    for (const line of own) line.events = line.events.filter((m) => !sentByHook(m, state));
    const messages = own.flatMap((line) => line.events);
    const hooks: SessionMessage[] = [];
    // Stripped like the transcript's copy (claudeEventsOf): the host's own wrappers in a prompt
    // are not the user's words (#7262), and the hash must match that copy for it to be skipped.
    const said = stripInjectedMemory(args.prompt?.text ?? "");
    if (said.trim()) {
      const h = textHash(said);
      state.prompts = [...state.prompts, h].slice(-20);
      hooks.push({
        id: `prompt:${h.slice(0, 16)}:${read.offset}`,
        role: "user",
        content: said,
      });
    }
    // The files changed so far ride along whenever any tool just ran and they moved: the server reads
    // them with the agent's work. Any tool, not the ones whose names say edit or shell (until
    // 2026-12-08): a harness names its tools as it likes, and the hash keeps an unchanged list unsent.
    let filesState: { files: FileChange[] } | undefined;
    if (messages.some((m) => m.tool_calls?.length)) {
      const files = (args.files ?? sourceFiles)(args.cwd);
      const h = hash(JSON.stringify(files));
      if (h !== state.filesHash) {
        filesState = { files };
        state.filesHash = h;
      }
    }
    const reply = args.turnEnd ? args.reply?.trim() : undefined;
    if (reply) {
      const h = textHash(reply);
      const inTranscript = messages.some(
        (m) => m.role === "assistant" && m.content !== undefined && textHash(m.content) === h
      );
      if (!inTranscript) {
        state.replies = [...state.replies, h].slice(-20);
        hooks.push({
          id: `reply:${h.slice(0, 16)}:${read.offset}`,
          role: "assistant",
          content: reply,
        });
      }
    }

    const notes: SessionThought[] = [];
    let checking = false;
    // At least one append, even with nothing new: it is also how notes written since are fetched.
    // The files and the turn end go with the last one, after every message they follow.
    const hookParts = hooks.flatMap(messageParts);
    for (const batch of appendBatches(own, hookParts, state.through, args.sendTools)) {
      const last = !batch.through;
      const r = await args.client.appendSession(
        args.sessionId,
        {
          messages: batch.messages,
          // The thought query goes with the session's first append; the server keeps it from then on.
          ...((last && filesState) || !state.opened
            ? {
                state: {
                  ...(last ? filesState : {}),
                  ...(state.opened ? {} : { thought_query: THOUGHT_QUERY }),
                },
              }
            : {}),
          ...(last && args.turnEnd ? { turn_end: true } : {}),
          acked_thought: state.ack,
          ...(state.opened ? {} : { session: args.options() }),
        },
        APPEND_TIMEOUT_MS
      );
      if (!r.supported) {
        state.unsupported = true;
        writeFileAtomic(stateFile, JSON.stringify(state));
        return { ...none, unsupported: true };
      }
      state.opened = true;
      if (batch.through) {
        writeFileAtomic(
          stateFile,
          JSON.stringify({ ...checkpoint, opened: true, through: batch.through })
        );
      }
      checking = r.checking === true;
      for (const n of r.thoughts)
        if (n.seq > state.ack && !notes.some((x) => x.seq === n.seq)) notes.push(n);
    }
    // Sent: the transcript is read up to here. Handed over: the notes are this hook's to deliver.
    if (read.offset >= (state.through?.end ?? 0)) delete state.through;
    state.offset = read.offset;
    notes.sort((a, b) => a.seq - b.seq);
    if (notes.length) state.ack = notes[notes.length - 1].seq;
    writeFileAtomic(stateFile, JSON.stringify(state));
    return { notes: notes.map((n) => renderNote(n, args.cwd)), unsupported: false, checking };
  } finally {
    rmSync(lockFile, { force: true });
  }
}

/**
 * The session as this plugin sets it up: the live session on with `autoInject: "thoughts"`, and the
 * conversation saved at the end of each turn into the document the plugin has always written
 * (`conversation:<session>`), filed exactly as the plugin's own write-back files it — so a bank
 * reads the same whether the plugin or the session wrote it. `retainSessions: false` turns the
 * saving off.
 */
export function sessionOptions(args: {
  cfg: Config;
  harness: string;
  sessionId: string;
  bankId: string;
  cwd: string;
  sessionRoot?: string;
}): SessionOptions {
  const { cfg, harness, sessionId, bankId } = args;
  const doc = conversationDocument(
    sessionId,
    harness,
    buildRetainStamp(cfg, {
      directory: args.cwd,
      sessionRoot: args.sessionRoot,
      harness,
      bankId,
      sessionId,
    })
  );
  return {
    document_id: doc.documentId,
    thoughts: isLive(cfg, harness),
    document: cfg.retainSessions !== false,
    tags: doc.tags,
    metadata: doc.metadata,
    context: doc.context,
    strategy: "conversation",
    observation_scopes: resolveRetainScopes(doc.tags, cfg.observationScopes),
  };
}
