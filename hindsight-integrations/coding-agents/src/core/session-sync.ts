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
import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { messageParts } from "./session-boundaries";
import { writeFileAtomic } from "./session-cache";
import { conversationDocument } from "./chat";
import { isLive, type Config } from "./config";
import { resolveRetainScopes, type HindsightClient } from "./hindsight";
import { buildRetainStamp } from "./retain-stamp";
import type {
  AppendResult,
  EventsOf,
  FileChange,
  SessionAppend,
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
import { sessionLock } from "./session-lock";
import { renderNote, sourceFiles } from "./live";

/** How long a sync waits for another one to finish: the prompt and turn end it carries
 *  exist only in this process, so it waits rather than drop them. */
const LOCK_WAIT_MS = 5_000;
const APPEND_TIMEOUT_MS = 10_000;
/** The detached Stop retries for 15 min; wait that long for a missing transcript reply. */
const STOP_RECOVERY_MS = 15 * 60_000;
/** Messages per append: a long transcript read for the first time goes in a few requests. */
const BATCH = 200;
/** What memory must mind in a coding session, added to the server's own question at every check
 *  (`state.thought_query`, kept by the server until changed). The server's question serves any agent;
 *  these are the code-specific rules the published start reflect asks for (`buildReflectQuery`), plus
 *  the two lines the server's question carried until 2026-12-17. The agent's own reflect calls
 *  (`hindsight_reflect`) send the same rules (`withCodingRules`). */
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
  /** Hashed session id, endpoint and account owning this state file (collision and auth isolation). */
  session?: string;
  endpoint?: string;
  account?: string;
  /** The server has no sessions: no live session, and the plugin writes the conversation back itself. */
  unsupported: boolean;
  /** Prompts the prompt hook already sent, by hash, so the transcript's copy is not sent again. */
  prompts: string[];
  /** Recent prompt event ids already confirmed, so a replayed hook does not resend or double-count. */
  promptIds?: string[];
  /** Final replies the Stop hook already sent, by hash, likewise. */
  replies: string[];
  /** Recent acknowledged Stop events, independent of a moving transcript cursor. */
  stops?: string[];
  /** Distinct user turns observed so far, distinguishing identical replies with or without transcript growth. */
  turn?: number;
  /** Last assistant reply already sent from the transcript in the current turn. */
  lastReply?: { turn: number; replyHash: string };
  /** One unconfirmed append containing a reply that the transcript did not yet have. */
  pendingStop?: PendingStop;
  /** No prompt text on disk. A later transcript copy reuses the id sent by the hook. */
  pendingPrompts?: PendingPrompt[];
  claudeTools?: PendingClaudeTools;
  codexCommands?: PendingCodexCommands;
  codexFailed?: string[];
  /** A rollout can report the same item twice, on either side of a hook read. */
  codexResults?: ReturnType<typeof distinctResults>;
  codexMirror?: { response: boolean; key: string };
}

export interface SessionScopeInput {
  sessionId: string;
  bankId?: string;
  endpoint?: string;
  account?: string;
}

interface SessionScope {
  session: string;
  bank?: string;
  endpoint?: string;
  account?: string;
}

interface PendingPrompt extends Partial<SessionScope> {
  id: string;
  promptHash: string;
  offset: number;
  eventId?: string;
}

interface PendingStop extends Partial<SessionScope> {
  id: string;
  replyHash: string;
  eventId?: string;
  stagedAt: number;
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
const secretHash = (s: string): string => createHash("sha256").update(s).digest("hex");
/** A prompt or reply as both its hook and the transcript see it: a hook gets it trimmed, the
 *  transcript keeps its newline. */
const textHash = (s: string): string => hash(s.trim());

const buildScope = (input: SessionScopeInput): SessionScope => ({
  session: secretHash(input.sessionId),
  bank: input.bankId,
  endpoint: input.endpoint === undefined ? undefined : secretHash(input.endpoint),
  account: input.account === undefined ? undefined : secretHash(input.account),
});

const sameScope = (a: Partial<SessionScope>, b: SessionScope): boolean =>
  a.session === b.session &&
  a.bank === b.bank &&
  a.endpoint === b.endpoint &&
  a.account === b.account;

function isLegacyScope(state: SessionSyncState): boolean {
  if (state.session !== undefined) return false;
  if (state.account !== undefined) return false;
  return state.endpoint === undefined;
}

function isScopeUnsupported(state: SessionSyncState, scope: SessionScope): boolean {
  if (!state.unsupported) return false;
  if (isLegacyScope(state)) return state.bank === undefined || state.bank === scope.bank;
  return sameScope(state, scope);
}

function rememberPromptId(state: SessionSyncState, id: string): void {
  const ids = state.promptIds ?? [];
  if (!ids.includes(id)) state.promptIds = [...ids, id].slice(-20);
}

const syntheticStopId = (replyHash: string, turn: number): string =>
  `reply:${replyHash.slice(0, 16)}:${turn}`;

function rememberStop(state: SessionSyncState, key: string): void {
  const stops = state.stops ?? [];
  if (!stops.includes(key)) state.stops = [...stops, key].slice(-20);
}

function resolveStateFile(
  dir: string,
  scope: SessionScope
): { stateFile: string; state: SessionSyncState } {
  const legacyFile = join(dir, "session.json");
  if (!existsSync(legacyFile)) return { stateFile: legacyFile, state: emptySyncState() };
  const legacy = loadState(legacyFile);
  const matchesLegacy =
    (legacy.session === undefined && legacy.account === undefined) ||
    (legacy.session === scope.session && legacy.account === scope.account);
  if (matchesLegacy) return { stateFile: legacyFile, state: legacy };
  const scopeId = secretHash(JSON.stringify([scope.session, scope.account ?? null]));
  const scopedFile = join(dir, "scopes", `${scopeId}.json`);
  return { stateFile: scopedFile, state: loadState(scopedFile) };
}

function saveState(file: string, state: SessionSyncState): void {
  writeFileAtomic(file, JSON.stringify(state));
}

function confirmedRead(state: SessionSyncState, offset: number): SessionSyncState {
  const confirmed = { ...state, offset };
  if (offset >= (confirmed.through?.end ?? 0)) delete confirmed.through;
  delete confirmed.pendingStop;
  return confirmed;
}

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
export function sessionsUnsupported(dir: string, scope?: SessionScopeInput): boolean {
  if (!scope) return loadState(join(dir, "session.json")).unsupported;
  const target = buildScope(scope);
  return isScopeUnsupported(resolveStateFile(dir, target).state, target);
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
  delete state.pendingPrompts;
  delete state.promptIds;
  delete state.pendingStop;
  delete state.lastReply;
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

function stopAppend(
  pending: PendingStop,
  reply: string,
  state: SessionSyncState,
  options: () => SessionOptions
): SessionAppend {
  return {
    messages: messageParts({ id: pending.id, role: "assistant", content: reply }),
    turn_end: true,
    acked_thought: state.ack,
    ...(state.opened ? {} : { state: { thought_query: THOUGHT_QUERY }, session: options() }),
  };
}

function confirmStop(state: SessionSyncState, pending: PendingStop): void {
  state.opened = true;
  state.replies = [...state.replies, pending.replyHash].slice(-20);
  rememberStop(state, pending.eventId ?? pending.id);
  delete state.pendingStop;
}

function matchesPendingReply(
  pending: PendingStop,
  stop: { reply?: string; eventId?: string }
): boolean {
  if (!stop.reply) return false;
  if (pending.eventId !== stop.eventId) return false;
  return textHash(stop.reply) === pending.replyHash;
}

function matchingAssistantContent(
  messages: SessionMessage[],
  replyHash: string
): string | undefined {
  for (const message of messages) {
    if (message.role !== "assistant" || message.content === undefined) continue;
    if (textHash(message.content) === replyHash) return message.content.trim();
  }
  return undefined;
}

function pendingStopText(args: {
  source: TranscriptSource;
  state: SessionSyncState;
  pending: PendingStop;
  reply?: string;
  eventId?: string;
}): string | undefined {
  if (args.reply && matchesPendingReply(args.pending, args)) return args.reply;
  // The content is already in the transcript or still with the detached Stop. Never persist a
  // second copy of the conversation solely to handle a lost response.
  const read = readNew(args.source, structuredClone(args.state));
  const own = ownSessionLines(read.lines, args.source.sessionId);
  return matchingAssistantContent(
    own.flatMap((line) => line.events),
    args.pending.replyHash
  );
}

function resetTransportState(state: SessionSyncState): void {
  state.opened = false;
  state.ack = 0;
  state.filesHash = "";
  state.prompts = [];
  state.replies = [];
  delete state.pendingPrompts;
  delete state.promptIds;
  delete state.stops;
  delete state.pendingStop;
  delete state.lastReply;
}

function applyScopeTransition(state: SessionSyncState, scope: SessionScope): void {
  if (scope.bank && state.bank !== scope.bank) {
    // Only what happens from here on goes to the new bank: the offset stays, so the transcript
    // already sent is not sent (and saved, and paid for) a second time.
    if (state.bank) {
      resetTransportState(state);
      delete state.codexMirror;
      delete state.codexResults;
      delete state.codexCommands;
      delete state.codexFailed;
      delete state.claudeTools;
    }
    state.bank = scope.bank;
  }
  if (state.endpoint !== undefined && state.endpoint !== scope.endpoint) {
    resetTransportState(state);
  }
  state.session = scope.session;
  state.endpoint = scope.endpoint;
  state.account = scope.account;
}

function isReplayedStop(args: {
  stopKey?: string;
  stops?: string[];
  replayedReply?: string;
  replyHash?: string;
  hasNewTurn: boolean;
}): boolean {
  if (args.stopKey && args.stops?.includes(args.stopKey)) return true;
  if (args.hasNewTurn || !args.replyHash) return false;
  return args.replayedReply === args.replyHash;
}

function replyAlreadyInTranscript(args: {
  turn: TranscriptTurn;
  state: SessionSyncState;
  replyHash?: string;
  stopId?: string;
}): boolean {
  if (args.turn.hasReply) return true;
  if (args.stopId || !args.replyHash) return false;
  const last = args.state.lastReply;
  return last?.turn === (args.state.turn ?? 0) && last.replyHash === args.replyHash;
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

function claimPrompt(
  state: SessionSyncState,
  scope: SessionScope,
  at: number,
  message: SessionMessage
) {
  if (!state.pendingPrompts?.length || message.content === undefined) return;
  const promptHash = textHash(message.content);
  const index = state.pendingPrompts.findIndex(
    (p) => sameScope(p, scope) && p.offset <= at && p.promptHash === promptHash
  );
  if (index < 0) return;
  const [pending] = state.pendingPrompts.splice(index, 1);
  if (!state.pendingPrompts.length) delete state.pendingPrompts;
  message.id = pending.id;
  message.content = message.content.trim();
  rememberPromptId(state, pending.id);
  return pending;
}

interface TranscriptTurn {
  scope: SessionScope;
  hasUser: boolean;
  hasReply: boolean;
  lastPrompt?: PendingPrompt;
  replyHash?: string;
}

function recordAssistantReply(
  turn: TranscriptTurn,
  state: SessionSyncState,
  message: SessionMessage
): void {
  const contentHash = textHash(message.content ?? "");
  turn.hasReply ||= turn.replyHash !== undefined && contentHash === turn.replyHash;
  if (message.tool_calls?.length) delete state.lastReply;
  else state.lastReply = { turn: state.turn ?? 0, replyHash: contentHash };
  delete turn.lastPrompt;
}

function keepTranscriptMessage(
  turn: TranscriptTurn,
  state: SessionSyncState,
  at: number,
  message: SessionMessage
): boolean {
  if (message.content === undefined) {
    if (message.tool_calls?.length) delete state.lastReply;
    return true;
  }
  // Even a prompt already sent by the hook starts a new turn. A matching
  // answer in the preceding turn cannot acknowledge this turn's Stop.
  const user = message.role === "user";
  if (user) {
    turn.hasUser = true;
    turn.hasReply = false;
    delete turn.lastPrompt;
  }
  if (sentByHook(message, state)) return false;
  if (user) {
    state.turn = (state.turn ?? 0) + 1;
    delete state.lastReply;
    turn.lastPrompt = claimPrompt(state, turn.scope, at, message);
  }
  if (message.role === "assistant") recordAssistantReply(turn, state, message);
  return true;
}

function reconcileTranscript(
  lines: TranscriptEvents[],
  state: SessionSyncState,
  scope: SessionScope,
  replyHash?: string
) {
  const turn: TranscriptTurn = { scope, hasUser: false, hasReply: false, replyHash };
  for (const line of lines) {
    line.events = line.events.filter((m) => keepTranscriptMessage(turn, state, line.at, m));
  }
  return turn;
}

type PromptSource = SessionScope & { offset: number; eventId?: string };

const matchesClaimedPrompt = (p: PendingPrompt, source: PromptSource, promptHash: string) =>
  sameScope(p, source) && p.promptHash === promptHash && p.eventId === source.eventId;

function takePendingPrompt(
  state: SessionSyncState,
  source: PromptSource,
  promptHash: string
): PendingPrompt | undefined {
  const pending = state.pendingPrompts ?? [];
  const previous = pending.find(
    (p) =>
      matchesClaimedPrompt(p, source, promptHash) &&
      (source.eventId !== undefined || p.offset === source.offset)
  );
  if (!previous) return;
  state.pendingPrompts = pending.filter((p) => p !== previous);
  if (!state.pendingPrompts.length) delete state.pendingPrompts;
  return previous;
}

const promptId = (promptHash: string, key: string | number) =>
  `prompt:${promptHash.slice(0, 16)}:${key}`;

// Only an unclaimed Codex tail can mirror this hook. An offset alone
// cannot distinguish a retry from another submission of the same text.
function hookPrompt(
  state: SessionSyncState,
  prompt?: { text: string; eventId?: string },
  tail?: SessionMessage
): string {
  if (!prompt) return "";
  const text = stripInjectedMemory(prompt.text);
  if (!text || tail?.role !== "user") return text;
  if (tail.content?.trim() !== text.trim()) return text;
  if (prompt.eventId !== undefined) rememberPromptId(state, promptId(textHash(text), prompt.eventId));
  return "";
}

function preparePrompt(
  state: SessionSyncState,
  content: string,
  source: PromptSource,
  lastPrompt?: PendingPrompt
): PendingPrompt | undefined {
  if (!content.trim()) return;
  const promptHash = textHash(content);
  if (lastPrompt && matchesClaimedPrompt(lastPrompt, source, promptHash)) return;
  const id = promptId(promptHash, source.eventId ?? source.offset);
  if (state.promptIds?.includes(id)) return;
  state.prompts = [...state.prompts, promptHash].slice(-20);
  const prompt = takePendingPrompt(state, source, promptHash) ?? { ...source, id, promptHash };
  rememberPromptId(state, prompt.id);
  return prompt;
}

function reconcilePrompt(
  state: SessionSyncState,
  args: { harness: string; prompt?: { text: string; eventId?: string } },
  read: { turn: TranscriptTurn; tail?: SessionMessage; offset: number; replayedExplicitStop: boolean }
) {
  const { turn, offset } = read;
  const mirror = args.harness === "codex" && !turn.lastPrompt ? read.tail : undefined;
  const said = read.replayedExplicitStop ? "" : hookPrompt(state, args.prompt, mirror);
  const prompt = preparePrompt(
    state,
    said,
    { ...turn.scope, offset, eventId: args.prompt?.eventId },
    turn.lastPrompt
  );
  if (prompt) {
    state.turn = (state.turn ?? 0) + 1;
    delete state.lastReply;
  }
  return { said, prompt };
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
    /** The transport target, used to scope unconfirmed appends when the config changes. */
    endpoint?: string;
    /** Opaque account/credential scope on the endpoint; hashed before persisting. */
    account?: string;
    client: SessionClient;
    /** How the session is set up; built only for the append that opens it. */
    options: () => SessionOptions;
    prompt?: { text: string; eventId?: string };
    /** The turn's final reply, from the Stop hook: the transcript may not hold it yet when the turn
     *  ends (Claude Code writes it after Stop runs), and it is the message that credits memory. */
    reply?: string;
    stopId?: string;
    files?: (cwd: string) => FileChange[];
    /** false = tool calls and their output are not sent (`retainActions`, #7588): the server would
     *  save each call as an action line. The files they changed still go as `state`. */
    sendTools?: boolean;
  }
): Promise<SyncResult> {
  const none: SyncResult = { notes: [], unsupported: false };
  mkdirSync(args.dir, { recursive: true });
  const lockFile = join(args.dir, "session.lock");
  const lock = await sessionLock(lockFile, LOCK_WAIT_MS);
  if (!lock) {
    // Only Stop may carry the final reply. Its caller retries failures in the background.
    if (args.turnEnd) throw new Error("Session lock timed out at turn end");
    return none;
  }
  try {
    const scope = buildScope(args);
    const resolved = resolveStateFile(args.dir, scope);
    const stateFile = resolved.stateFile;
    let state = resolved.state;
    if (isScopeUnsupported(state, scope)) return { ...none, unsupported: true };
    if (state.unsupported) state.unsupported = false;
    const notes: SessionThought[] = [];
    let checking = false;
    const receive = (result: Extract<AppendResult, { supported: true }>) => {
      checking = result.checking === true;
      for (const note of result.thoughts)
        if (note.seq > state.ack && !notes.some((n) => n.seq === note.seq)) notes.push(note);
    };
    const unsupported = (): SyncResult => {
      state.session = scope.session;
      state.bank = scope.bank;
      state.endpoint = scope.endpoint;
      state.account = scope.account;
      state.unsupported = true;
      delete state.pendingPrompts;
      delete state.promptIds;
      delete state.pendingStop;
      saveState(stateFile, state);
      return { ...none, unsupported: true };
    };

    // A server that saved and dropped a turn keeps only a bounded set of recent ids.
    // Reconcile the unconfirmed reply before sending new transcript messages that could evict it.
    let replayedReply: string | undefined;
    const reply = args.turnEnd ? args.reply?.trim() : undefined;
    const pending = state.pendingStop;
    if (pending && sameScope(pending, scope)) {
      const content = pendingStopText({
        source: args,
        state,
        pending,
        reply,
        eventId: args.stopId,
      });
      if (content) {
        lock.check();
        const result = await args.client.appendSession(
          args.sessionId,
          stopAppend(pending, content, state, args.options),
          APPEND_TIMEOUT_MS
        );
        lock.check();
        if (!result.supported) return unsupported();
        confirmStop(state, pending);
        replayedReply = pending.replyHash;
        saveState(stateFile, state);
        receive(result);
      } else if (Date.now() - pending.stagedAt < STOP_RECOVERY_MS) {
        if (args.turnEnd) throw new Error("Previous Stop reply is still awaiting its transcript");
        return none;
      } else {
        diag(args.harness, "session_stop_replay_unavailable", { offset: state.offset });
      }
    }
    if (state.pendingStop) {
      delete state.pendingStop;
      saveState(stateFile, state);
    }
    applyScopeTransition(state, scope);
    // Replaying the read reconstructs pending tools, mirrored events and prompt hashes.
    // Until its last batch, only the confirmed position and the session opening are durable.
    if (state.pendingPrompts?.length) {
      const scoped = state.pendingPrompts.filter((p) => sameScope(p, scope));
      if (scoped.length) state.pendingPrompts = scoped;
      else delete state.pendingPrompts;
    }
    const read = readNew(args, state);
    const checkpoint = structuredClone(state);
    const own = sessionLines(read.lines, state, args);
    const replyHash = reply ? textHash(reply) : undefined;
    const turn = reconcileTranscript(own, state, scope, replyHash);
    const messages = own.flatMap((line) => line.events);
    const replayedExplicitStop = Boolean(args.stopId && state.stops?.includes(args.stopId));
    const { said, prompt } = reconcilePrompt(state, args, {
      turn,
      tail: messages.at(-1),
      offset: read.offset,
      replayedExplicitStop,
    });
    const stopKey = args.stopId ?? (replyHash ? syntheticStopId(replyHash, state.turn ?? 0) : undefined);
    const replayedStop =
      replayedExplicitStop ||
      isReplayedStop({
        stopKey,
        stops: state.stops,
        replayedReply,
        replyHash,
        hasNewTurn: turn.hasUser || Boolean(prompt),
      });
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
    const alreadyInTranscript = replyAlreadyInTranscript({
      turn,
      state,
      replyHash,
      stopId: args.stopId,
    });
    const hookReplyHash =
      reply && replyHash && !alreadyInTranscript && !replayedStop ? replyHash : undefined;

    // A synthetic Stop reply gets its own idempotent append, after transcript progress is confirmed.
    // The files and a normal turn end still go with the last transcript append.
    const hookParts = prompt ? messageParts({ id: prompt.id, role: "user", content: said }) : [];
    for (const batch of appendBatches(own, hookParts, state.through, args.sendTools)) {
      lock.check();
      const last = !batch.through;
      if (last && hookReplyHash && !filesState && !batch.messages.length) break;
      const append: SessionAppend = {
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
        ...(last && args.turnEnd && !replayedStop && !hookReplyHash ? { turn_end: true } : {}),
        acked_thought: state.ack,
        ...(state.opened ? {} : { session: args.options() }),
      };
      if (last && prompt) {
        const other = (checkpoint.pendingPrompts ?? []).filter((p) => p.id !== prompt.id);
        saveState(stateFile, { ...checkpoint, pendingPrompts: [...other, prompt].slice(-20) });
      }
      const result = await args.client.appendSession(args.sessionId, append, APPEND_TIMEOUT_MS);
      lock.check();
      if (!result.supported) return unsupported();
      state.opened = true;
      if (batch.through) {
        checkpoint.opened = true;
        checkpoint.through = batch.through;
        saveState(stateFile, checkpoint);
      }
      receive(result);
    }
    // Sent: the transcript is read up to here. Handed over: the notes are this hook's to deliver.
    state = confirmedRead(state, read.offset);
    if (args.turnEnd && !replayedStop && !hookReplyHash && stopKey) {
      rememberStop(state, stopKey);
    }
    if (reply && hookReplyHash) {
      const stop: PendingStop = {
        id: args.stopId
          ? `reply:${hookReplyHash.slice(0, 16)}:${args.stopId}`
          : syntheticStopId(hookReplyHash, state.turn ?? 0),
        eventId: args.stopId,
        replyHash: hookReplyHash,
        ...scope,
        stagedAt: Date.now(),
      };
      state.pendingStop = stop;
      saveState(stateFile, state);
      lock.check();
      const result = await args.client.appendSession(
        args.sessionId,
        stopAppend(stop, reply, state, args.options),
        APPEND_TIMEOUT_MS
      );
      lock.check();
      if (!result.supported) return unsupported();
      receive(result);
      confirmStop(state, stop);
    }
    notes.sort((a, b) => a.seq - b.seq);
    if (notes.length) state.ack = notes[notes.length - 1].seq;
    saveState(stateFile, state);
    return { notes: notes.map((n) => renderNote(n, args.cwd)), unsupported: false, checking };
  } finally {
    lock.release();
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
