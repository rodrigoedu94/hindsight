// Updated 2026-12-28 15:56 UTC by Codex Astra (LIN-788).
/**
 * Harness-agnostic chat memory: the JSON user/assistant transcript schema shared by BOTH the
 * backfill (ingest past sessions) and the live runtime write-back. A leading `system` turn carries
 * the REF-ID tracer; every turn gets an ABSOLUTE timestamp.
 */
import { isDeepStrictEqual } from "node:util";
import { projectHint } from "./bank";
import { diag } from "./diag";
import { RateLimitedError, type HindsightClient } from "./hindsight";
import { log } from "./log";
import {
  advancePaths,
  advanceSegments,
  bankTurns,
  fingerprintTurns,
  MAX_CURSOR_OPS,
  planRetain,
  transcriptBoundary,
  type RetainCursor,
  type RetainCursorStore,
} from "./retain-cursor";
import type { RetainStamp } from "./retain-stamp";
import { blockAmbiguousTranscript, isTranscriptBlocked } from "./session-destination";
import type { SessionOptions } from "./session-events";
import { syncTurnSession } from "./session-turns";
import { sendable } from "./transcript-util";
import type { ChatSession } from "./types";
import { uuidV5 } from "./uuid";
import { pool, sleep } from "./util";

export interface TransportTurn {
  role: string;
  content: string;
  timestamp?: string;
}

/** Prepend the REF-ID system turn to a set of already-normalized turns. */
export function withRefId(refId: string, turns: TransportTurn[], baseTs: string): TransportTurn[] {
  return [{ role: "system", content: `REF-ID: ${refId}`, timestamp: baseTs }, ...turns];
}

/**
 * Render normalized turns as a JSONL transcript (ONE turn per line) — the same shape everywhere:
 * live write-back and backfilled chats alike. JSONL beats a JSON array on both ends: appending a
 * turn never rewrites the document, and the server's structured chunker treats each line as an
 * atomic unit (`retain_structured_chunk_size`), so a turn is never split mid-thought. The REF-ID
 * system turn leads; tool activity is already compacted into `role:"action"` turns.
 */
export function renderSessionJsonl(refId: string, turns: TransportTurn[], baseTs: string): string {
  return withRefId(refId, turns, baseTs)
    .map((t) => JSON.stringify(t))
    .join("\n");
}

/** Backfill: ingest past sessions RAW as JSON transcripts under the `conversation` strategy. */
export async function ingestChats(
  client: HindsightClient,
  sessions: ChatSession[],
  opts: {
    concurrency?: number;
    log?: (m: string) => void;
    stampFor?: (sessionId: string) => RetainStamp;
  } = {}
): Promise<number> {
  const log = opts.log ?? (() => {});
  if (!sessions.length) {
    log("[chat] no sessions; skipping");
    return 0;
  }
  log(`[chat] ingesting ${sessions.length} chats (RAW, JSONL transcript — one turn per line) …`);
  const NOW = Date.now(); // anchor synthesized times to a real, ABSOLUTE clock (not a fabricated epoch)
  let failures = 0;
  await pool(
    sessions,
    opts.concurrency ?? 8,
    async (s, i) => {
      const id = s.id || `s${i}`;
      const stamp = opts.stampFor?.(id);
      // List order is CHRONOLOGICAL (a later chat can amend an earlier one), so the LAST session is
      // the newest — the previous `NOW - i*1h` inverted recency and made an amendment rank older than
      // the decision it superseded. This synthetic stagger is therefore only a FALLBACK, for a
      // transcript that carries no clocks of its own.
      const sessBase = NOW - (sessions.length - 1 - i) * 3600000;
      // A backfilled session keeps the clock it actually happened on: when any turn carries a source
      // timestamp, the first one dates the document (verbatim, offset included) and anchors the
      // turns that have none. Dating it to the import made an old session surface as recent even
      // though every turn inside it was dated correctly.
      const sourceTs = (s.turns || [])
        .map((t) => t.timestamp)
        .find((v): v is string => typeof v === "string" && !Number.isNaN(Date.parse(v)));
      const anchorMs = sourceTs ? Date.parse(sourceTs) : sessBase;
      const baseIso = sourceTs ?? new Date(sessBase).toISOString();
      const turns = withRefId(
        `chat:${id}`,
        sendable(s.turns || []).map((t, j) => ({
          role: t.role,
          content: t.text,
          timestamp: t.timestamp || new Date(anchorMs + (j + 1) * 60000).toISOString(),
        })),
        baseIso
      );
      await client.retain(
        turns.map((x) => JSON.stringify(x)).join("\n"),
        "developer chat",
        `chat:${id}`,
        [...new Set([...(stamp?.tags ?? []), "source:chat"])],
        "conversation",
        {
          timestamp: baseIso,
          metadata: {
            ...stamp?.metadata,
            source: "chat",
            chat: id,
            ref_id: `chat:${id}`,
          },
        }
      );
    },
    (i, e) => {
      failures++;
      log(`  ! chat ${i} failed to enqueue: ${(e as Error).message?.slice(0, 120)}`);
    }
  );
  log(`[chat] done: ${sessions.length} chats ingested (JSONL) under strategy 'chat'`);
  return failures;
}

/** Capability probe for the append path. A failed server-version probe answers "no": appending
 *  without `operation_id` dedupe can double-write, so doubt falls back to a full replace. A failed
 *  bank-config probe answers "yes" (see HindsightClient.supportsAppendRetain): banks store document
 *  text by default, and only an explicit `store_document_text: false` rules append out (#4613). */
async function supportsAppend(client: HindsightClient): Promise<boolean> {
  try {
    return await client.supportsAppendRetain();
  } catch {
    return false;
  }
}

/** Short: this runs on every write-back that follows an accepted one, inside a hook's budget. */
const OP_CHECK_TIMEOUT_MS = 5_000;
const LOST_OP_STATUSES = new Set(["failed", "cancelled", "error"]);

/**
 * Settle the cursor's accepted-but-unconfirmed operations (#5251). Returns the cursor to plan from —
 * marked `dirty` when one of them failed, so the plan replaces and re-sends the turns it carried —
 * and the ids still worth checking next time. Fail-open: an op whose status cannot be read stays
 * tracked, never counts as failed.
 */
async function settleOps(
  client: HindsightClient,
  cursor: RetainCursor
): Promise<{ cursor: RetainCursor; ops: string[] }> {
  const ops = cursor.ops ?? [];
  const statuses = await Promise.all(
    ops.map(async (id) => {
      try {
        const r = await client.req(
          "GET",
          client.bankUrl(`/operations/${encodeURIComponent(id)}`),
          undefined,
          [],
          OP_CHECK_TIMEOUT_MS
        );
        if (r.status === 404) return "not_found"; // pruned: nothing left to learn
        return String(((await r.json()) as { status?: unknown }).status ?? "").toLowerCase();
      } catch {
        return "";
      }
    })
  );
  const lost = statuses.some((s) => LOST_OP_STATUSES.has(s));
  const open = ops.filter((_, i) => !["completed", "not_found"].includes(statuses[i]));
  return { cursor: lost ? { ...cursor, dirty: true } : cursor, ops: lost ? [] : open };
}

/** Retry window for a caller that did not supply one — a long-lived host with no external clock. */
const DEFAULT_RETRY_WINDOW_MS = 60_000;

/** Attempts a rate-limited write-back may make before giving up. */
const RETAIN_RETRY_ATTEMPTS = 2;

/** What a retry must still leave room for: `req` aborts a request at 15s. Waiting past the point
 *  where the retry itself could not finish buys nothing. */
export const REQUEST_BUDGET_MS = 15_000;

/** Wait before retrying a failure that is not a rate limit, which carries no Retry-After. Long
 *  enough for a local daemon that is restarting to start listening again. */
const TRANSIENT_RETRY_MS = 2000;

/** A "not now" failure worth retrying: the server was down (refused, reset), too slow (our 15s
 *  abort) or broken for the moment (5xx). A 4xx is the request's own fault and will not change. */
function isTransientError(e: unknown): boolean {
  if (!(e instanceof Error)) return false;
  if (e.name === "TimeoutError" || e.name === "AbortError") return true;
  // fetch() reports a network failure as `TypeError: fetch failed`, the reason in `cause.code`.
  const code = (e.cause as { code?: string } | undefined)?.code ?? "";
  if (/^(ECONNREFUSED|ECONNRESET|ETIMEDOUT|EPIPE|UND_ERR_)/.test(code)) return true;
  // HindsightClient.req throws `<METHOD> <url> -> <status> <body>` for a non-OK answer.
  return / -> 5\d\d /.test(e.message);
}

/**
 * Submit a write-back, retrying while the API is rate-limiting us or is briefly unreachable (see
 * isTransientError) AND our write is still the newest one for this session. Retrying only a rate
 * limit left a daemon restart or one slow answer to lose the session's last turns (#6097).
 *
 * Retrying is safe rather than duplicative because the payload carries a deterministic
 * `operation_id`: an identical resubmission is collapsed into the original operation server-side.
 *
 * The staleness check is the important half. If another write-back has claimed the cursor since
 * ours — a newer turn, another process — then ours is superseded, and the newer one carries
 * everything we were sending: it replays our buffered payload ahead of its own, or replaces the
 * document outright. Retrying then would spend a hook's remaining time re-sending content that is
 * already on its way.
 */
async function submitWithRetry(
  send: () => Promise<void>,
  isStillNewest: () => boolean,
  retryUntil: number
): Promise<void> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await send();
    } catch (e) {
      const limited = e instanceof RateLimitedError;
      if (!(limited || isTransientError(e))) throw e;
      if (attempt >= RETAIN_RETRY_ATTEMPTS || !isStillNewest()) throw e;
      // Either honour Retry-After in full or do not retry at all: waiting less than the server
      // asked would just earn another 429. Whether it fits is the CALLER's clock, not a constant —
      // a hook process is killed by its host at a known deadline, a long-lived runtime is not.
      const wait = limited ? e.retryAfterMs || 1000 : TRANSIENT_RETRY_MS * (attempt + 1);
      if (Date.now() + wait + REQUEST_BUDGET_MS > retryUntil) throw e;
      await sleep(wait);
    }
  }
}

/**
 * One write-back at a time per session, keyed by the store the cursors live in.
 *
 * The persistent-plugin runtime fires retains without awaiting them (a turn-driven one and an
 * idle-driven one can overlap), and reading the cursor is not atomic with claiming it — there is an
 * await in between. Two overlapping calls therefore both planned an append from the SAME position
 * and submitted overlapping slices, duplicating turns inside the document; and even serialising the
 * claim alone would leave an append racing a replace on the wire, where the order they land in
 * decides whether the result is correct. Chaining the whole read-plan-send-confirm cycle is what
 * makes the cursor mean what it says: the second call sees the first call's CONFIRMED position.
 */
type WriteOutcome = void | "skipped";
const writeBacks = new WeakMap<RetainCursorStore, Map<string, Promise<WriteOutcome>>>();

function serialize(
  cursors: RetainCursorStore,
  sessionId: string,
  write: () => Promise<WriteOutcome>
): Promise<WriteOutcome> {
  const perSession = writeBacks.get(cursors) ?? new Map<string, Promise<WriteOutcome>>();
  writeBacks.set(cursors, perSession);
  // Chain off the previous write-back whether it succeeded or failed — a failure leaves its payload
  // buffered on the cursor (or the cursor dirty), which the next call needs to see before it plans.
  const next = (perSession.get(sessionId) ?? Promise.resolve()).then(write, write);
  const tail = next.catch(() => {});
  perSession.set(sessionId, tail);
  // Drop the entry once it is settled AND still the tail, so a host that outlives many sessions
  // (opencode runs for days) doesn't accumulate one resolved promise per session id forever.
  void tail.then(() => {
    if (perSession.get(sessionId) === tail) perSession.delete(sessionId);
  });
  return next;
}

/**
 * The `context` of a session write-back when `retainContext` is unset. The second sentence keeps an
 * agent's own "fixed"/"passes" a claim: stored as fact, a later session applied it without checking
 * the code (#4791). It lives here rather than in the bank's retain mission because the mission is
 * seeded once and never reaches a bank that already has one; the context rides on every write.
 */
export const DEFAULT_RETAIN_CONTEXT =
  "conversation between the user and you (the coding agent): user turns are the user's words and " +
  "decisions, assistant turns are yours. When an assistant turn says something is fixed, passes or " +
  'works, record it as the agent\'s claim ("the agent reported X fixed"), not as an established fact.';

/**
 * How a live conversation is filed, whoever writes it — this write-back or a Hindsight session
 * (core/session-sync.ts) — so a bank reads the same either way. Configured tags first, built-ins
 * last and deduped: `source:chat` and `harness:<id>` are what the documents list filters and draws
 * its agent logo from, so a template cannot displace them. Configured metadata likewise loses to
 * the built-ins on any key collision. The configured context wins: extraction reads it to decide
 * whose claim a sentence is, and the default names both speakers.
 */
export function conversationDocument(
  sessionId: string,
  harness: string | undefined,
  stamp: RetainStamp | undefined
): { documentId: string; tags: string[]; metadata: Record<string, string>; context: string } {
  const documentId = `conversation:${sessionId}`;
  return {
    documentId,
    tags: [
      ...new Set([
        ...(stamp?.tags ?? []),
        "source:chat",
        ...(harness ? [`harness:${harness}`] : []),
      ]),
    ],
    metadata: {
      ...stamp?.metadata,
      source: "chat",
      session_id: sessionId,
      ref_id: documentId,
      ...(harness ? { harness } : {}),
    },
    context: stamp?.context ?? DEFAULT_RETAIN_CONTEXT,
  };
}

interface LiveWrite {
  client: HindsightClient;
  sessionId: string;
  turns: TransportTurn[];
  startTs: string;
  harness?: string;
  opts: WriteOptions;
}

interface WriteOptions {
  /** Wait for the daemon only after claiming this snapshot's place in the session queue. */
  beforeWrite?: () => Promise<void>;
  /** A replay was prepared for exactly this cursor, before fetching the transcript. */
  replayCursor?: RetainCursor;
  /** A repeat idle still has to validate the shared cursor before skipping the write. */
  checkOnly?: (turns: TransportTurn[]) => boolean;
  /** The hook saw more than one bank, even if the last move could not be written. */
  segmented?: boolean;
  directory?: string;
  cursors?: RetainCursorStore;
  stamp?: RetainStamp;
  retryUntil?: number;
  /** The transcript file the turns came from, when there is one — see RetainCursor.paths. */
  transcriptPath?: string;
  /** Set when this session may go through the sessions API (`sessionsApi`): how it is set up.
   *  See core/session-turns.ts. */
  session?: SessionOptions;
  /** Whether the agent has finished the last turn: the session's turn ends with this write. */
  turnEnd?: boolean;
}

// A failed host read leaves its bank without a watermark. Only a live snapshot from
// that bank can fill the gap. Orphan replay has no authority to resolve it.
const unread = new WeakMap<RetainCursorStore, Map<string, string>>();

function verifiedRead(
  { cursors, replayCursor }: WriteOptions,
  ref: { harness: string; sessionId: string },
  bank: string,
  turns: TransportTurn[] | undefined
): TransportTurn[] | undefined {
  if (!cursors) return turns;
  let pending = unread.get(cursors);
  if (!pending) {
    pending = new Map<string, string>();
    unread.set(cursors, pending);
  }
  const previous = pending.get(ref.sessionId);
  if (previous !== undefined) {
    if (replayCursor) return;
    if (previous !== bank) {
      blockAmbiguousTranscript(ref);
      pending.delete(ref.sessionId);
      return;
    }
  }
  if (!turns) pending.set(ref.sessionId, bank);
  else if (turns.length) pending.delete(ref.sessionId);
  return turns;
}

export type TranscriptSnapshot = TransportTurn[] | Promise<TransportTurn[] | undefined>;

/**
 * Live write-back: upsert a running session under a stable document_id, sending only what is new.
 *
 * Given a cursor store, a session that has already been written APPENDS the turns added since the
 * last successful write; the server concatenates them onto the stored document (with "\n", which is
 * why the transcript is JSONL) and re-chunks. Without one — first write, a rewritten transcript, an
 * unconfirmed previous write, or a server too old to be idempotent — it falls back to REPLACING the
 * current bank's share. An ambiguous cross-bank rewrite is skipped before any request or replay.
 *
 * Uses the same `conversation` strategy as backfilled chats — one strategy for all developer
 * conversations; the mission scales extraction to the substance. The content is a JSON transcript
 * (renderSessionJsonl) whose tool activity is compacted into `role:"action"` turns
 * (see core/transcript*.ts).
 */
export async function retainLiveSession(
  client: HindsightClient,
  sessionId: string,
  source: TranscriptSnapshot,
  startTs: string,
  harness?: string,
  opts: WriteOptions = {}
): Promise<WriteOutcome> {
  const write = async (): Promise<WriteOutcome> => {
    // A host read can finish after the next transform. Consume it in event order.
    const ref = { harness: harness ?? "", sessionId };
    const turns = verifiedRead(
      opts,
      ref,
      client.bank,
      Array.isArray(source) ? source : await source
    );
    if (!turns) return "skipped";
    const checkOnly = opts.checkOnly?.(turns) || !turns.length;
    return applySnapshot({ client, sessionId, turns, startTs, harness, opts }, checkOnly);
  };
  return opts.cursors ? serialize(opts.cursors, sessionId, write) : write();
}

async function applySnapshot(write: LiveWrite, checkOnly: boolean): Promise<WriteOutcome> {
  if (!checkOnly && write.opts.beforeWrite) await write.opts.beforeWrite();
  const input = checkedSnapshot({
    ...write,
    startTs: write.turns[0]?.timestamp ?? write.startTs,
  });
  if (!input || checkOnly) return "skipped";
  if (await streamSession(input)) return;
  return writeSession(input);
}

function checkedSnapshot(input: LiveWrite) {
  const { client, sessionId, turns, harness, opts } = input;
  const ref = { harness: harness ?? "", sessionId };
  if (isTranscriptBlocked(ref)) return;
  const previous = opts.cursors?.read(sessionId);
  // The session may have resumed during the fetch. Its new cursor supersedes the old retry.
  if (opts.replayCursor && !isDeepStrictEqual(previous, opts.replayCursor)) return;
  const target = { bank: client.bank, path: opts.transcriptPath, segmented: opts.segmented };
  const boundary = transcriptBoundary(turns, previous, target);
  if (boundary === "ambiguous") {
    blockAmbiguousTranscript(ref);
    return;
  }
  return { ...input, previous, target, boundary };
}

type CheckedWrite = NonNullable<ReturnType<typeof checkedSnapshot>>;

async function streamSession(input: CheckedWrite): Promise<boolean> {
  const { client, sessionId, turns, opts, previous } = input;
  const { cursors, session: options } = opts;
  // A session already written per turn must never replay the full transcript through the API.
  if (!options || opts.segmented || previous?.turns) return false;
  const result = await syncTurnSession({
    client,
    sessionId,
    turns,
    options,
    cursors,
    context: replayContext(previous, opts),
    turnEnd: opts.turnEnd !== false,
  });
  return result === "sent";
}

/** Another session can retry a write. Keep this session's project and document tags. */
function replayContext(cursor: RetainCursor | undefined, opts: WriteOptions) {
  const { stamp, directory = cursor?.directory } = opts;
  const projectDir = cursor ? cursor.projectDir : projectHint();
  return {
    ...(directory ? { directory } : {}),
    ...(projectDir ? { projectDir } : {}),
    ...(stamp ? { stamp } : {}),
  };
}

function warnIfBankChanged(
  cursor: RetainCursor | undefined,
  { client: { bank }, sessionId, harness }: LiveWrite
) {
  if (!cursor || cursor.bank === bank) return false;
  log.warn(harness ?? "", "session moved to another bank mid-session", {
    session: sessionId,
    from: cursor.bank,
    to: bank,
    atTurn: cursor.turns,
  });
  return true;
}

// A fresh process handles each Stop. Cache a successful probe, but allow
// an upgraded server to start accepting appends mid-session (#4560).
async function appendCapability({ client, opts }: LiveWrite, cursor?: RetainCursor) {
  if (!opts.cursors) return { probed: false, appendSupported: false };
  if (cursor?.appendSupported === true) return { probed: false, appendSupported: true };
  return { probed: true, appendSupported: await supportsAppend(client) };
}

function pendingDelivery(
  client: HindsightClient,
  cursor: RetainCursor | undefined,
  { appendSupported, moved }: { appendSupported: boolean; moved: boolean }
) {
  // A replace subsumes older writes. Never look up operations in a different bank.
  if (moved || !appendSupported) return { cursor, ops: [] };
  if (!cursor?.ops?.length || cursor.dirty) return { cursor, ops: [] };
  return settleOps(client, cursor);
}

async function prepareWrite(input: CheckedWrite) {
  const { client, turns, harness, previous, target, boundary } = input;
  const { probed, appendSupported } = await appendCapability(input, previous);
  const moved = warnIfBankChanged(previous, input);
  const { cursor, ops } = await pendingDelivery(client, previous, { appendSupported, moved });
  const segments = advanceSegments(cursor, client.bank);
  const plan = planRetain(turns, cursor, { ...target, appendSupported }, boundary);
  // Recorded whenever the probe ran, so a deployment where append never activates shows up in the
  // diag trail instead of only as oversized retains (#5286). A cached "yes" is not re-logged.
  if (probed) diag(harness ?? "", "retain_mode", { mode: plan.mode, appendSupported });
  return { cursor, ops, moved, plan, segments, appendSupported };
}

async function writeSession(input: CheckedWrite): Promise<WriteOutcome> {
  const { client, sessionId, turns, startTs, harness, opts } = input;
  const { stamp, cursors, transcriptPath } = opts;
  const retryUntil = opts.retryUntil ?? Date.now() + DEFAULT_RETRY_WINDOW_MS;
  const prepared = await prepareWrite(input);
  const { cursor, moved, plan, segments, appendSupported } = prepared;
  let { ops } = prepared;
  const doc = conversationDocument(sessionId, harness, stamp);
  const refId = doc.documentId;
  // Which files the document holds after this write-back. A replace rebuilds it from THIS file
  // alone, so it forgets the others — which is what lets the file it dropped be appended back as a
  // segment on its next hook, rather than replacing again.
  const paths =
    plan.mode === "replace"
      ? transcriptPath
        ? [transcriptPath]
        : undefined
      : advancePaths(cursor?.paths, transcriptPath);
  // Appends built but never confirmed. A replace rewrites the whole document from the same
  // transcript, so it SUBSUMES them; on every other path they go out first, oldest first, before
  // anything new — the document only ever grows in transcript order. Buffered appends of the bank
  // the session just left belong to THAT document, so they are never replayed into this one.
  const outbox = plan.mode === "replace" || moved ? [] : (cursor?.pending ?? []);
  if (plan.mode === "skip" && !outbox.length) return;

  /** Identity of ONE write: a resubmission of the same bytes is collapsed server-side into the
   *  original operation instead of extracting (or appending) twice. Callers put the previous
   *  write's id (`lastOp`) in `content` too, so the same bytes later in the history are a new write
   *  rather than one the server skips as already done (#6988). */
  const opId = (mode: string, content: string) =>
    uuidV5(`${client.bank}\n${refId}\n${mode}\n${content}`);
  const submit = (content: string, operationId: string, append: boolean) =>
    client.retain(content, doc.context, refId, doc.tags, "conversation", {
      timestamp: startTs,
      updateMode: append ? "append" : undefined,
      operationId,
      metadata: doc.metadata,
    });

  // The position the cursor reaches once everything below has been applied. On a "skip" this is
  // exactly where the cursor already is: skip means the transcript ends at cursor.turns.
  const next = {
    turns: turns.length,
    fingerprint: fingerprintTurns(turns, turns.length),
    bank: client.bank,
    ...(paths ? { paths } : {}),
    ...(segments ? { segments } : {}),
    ...(appendSupported ? { appendSupported: true } : {}),
    ...replayContext(cursor, opts),
  };
  // The last write this session's document moved to, claimed or confirmed. Every new operation id
  // is derived from it, so an id names the whole chain of writes before it rather than only the
  // position just before (#6988): A → B → A → B gives the second B a fresh id.
  let lastOp = cursor?.lastOp;
  /** `next` plus the ops to check on the next write-back, with `id` newly accepted. */
  const accepted = (id?: string) => {
    if (id) ops = [...ops, id].slice(-MAX_CURSOR_OPS);
    return { ...next, ...(ops.length ? { ops } : {}), ...(lastOp ? { lastOp } : {}) };
  };
  // Still ours to retry only while the cursor holds the claim we write below.
  const stillOurs = () => {
    if (!cursors) return true;
    const now = cursors.read(sessionId);
    return now?.turns === next.turns && now?.fingerprint === next.fingerprint;
  };

  if (plan.mode === "replace") {
    // Only this bank's share: a session that moved here keeps its earlier turns in the bank they
    // were written to (#5812). A move with nothing new since has no share to start a document with.
    const share = sendable(bankTurns(turns, segments, client.bank));
    if (!share.length) return;
    const content = renderSessionJsonl(refId, share, startTs);
    // Nothing to buffer: replace is idempotent by construction, so a later one re-establishes the
    // same truth from the same transcript. Claim the position unconfirmed so an outcome we never
    // learn resolves to another replace rather than an append onto an unknown state.
    // The id also names what came before it: content alone repeats when a session returns to an
    // earlier branch (A → B → A), and the server acknowledges a completed id without applying it,
    // leaving B stored (#5845). Naming only the position just before (turn count + fingerprint)
    // still repeated one step later — A → B → A → B gave the second B the first B's id (#6988) —
    // so the base is the previous write's id, which itself names everything before it. A cursor
    // written before `lastOp` existed falls back to the position.
    // The claim below moves the cursor to the NEW position, so a retry reading it back would derive
    // a different base and so a different id: a replace the server did take, whose response was
    // lost, would then be extracted a second time (#6559). The base goes out with the claim, and is
    // reused ONLY to re-send the same transcript that claim was for — same bytes, same operation. A
    // transcript that changed since is a new replace, based on the claimed position: reusing the
    // old base there would make A → B → A (both unconfirmed) repeat A's first id, and the server
    // would dedupe it and keep B (#5845).
    const base =
      cursor?.dirty &&
      cursor.replaceBase !== undefined &&
      cursor.turns === next.turns &&
      cursor.fingerprint === next.fingerprint
        ? cursor.replaceBase
        : (cursor?.lastOp ?? (cursor ? `${cursor.turns}\n${cursor.fingerprint}` : ""));
    const operationId = opId("replace", `${base}\n${content}`);
    lastOp = operationId;
    cursors?.write(sessionId, { ...next, dirty: true, replaceBase: base, lastOp });
    await submitWithRetry(() => submit(content, operationId, false), stillOurs, retryUntil);
    ops = []; // the replace re-sends every turn, so nothing older can still lose any
    cursors?.write(sessionId, accepted(operationId));
    return;
  }

  const queue = [...outbox];
  if (plan.mode === "append") {
    const content = sendable(turns.slice(plan.fromTurn))
      .map((t) => JSON.stringify(t))
      .join("\n");
    // Only tool lines, with `retainActions` off: nothing to append, but the cursor below still moves
    // past them, so they are not looked at again.
    if (content) {
      // Chained like a replace: the same bytes appended again after a rewind are a new operation.
      const prev = queue.at(-1)?.operationId ?? lastOp;
      const operationId = opId("append", prev ? `${prev}\n${content}` : content);
      lastOp = operationId;
      queue.push({ content, operationId, at: Date.now() });
    }
  }

  // Claim the position BEFORE the request, WITH the bytes: a rejected retain — or a process the
  // host kills mid-write — leaves a replayable buffer rather than a cursor that can only be
  // recovered by re-sending (and re-extracting) the entire transcript, forever, for the rest of the
  // session (#3989). Replay is safe precisely because the bytes and the operation id are unchanged:
  // a write the server DID commit collapses into that same operation instead of appending twice,
  // which is the one thing appending onto an unknown state could otherwise get wrong.
  cursors?.write(sessionId, { ...accepted(), pending: queue });
  for (let i = 0; i < queue.length; i++) {
    // One request per entry, each able to burn the full 15s abort — where this used to send exactly
    // once. Never START one that cannot finish inside the caller's budget: a hook harness is killed
    // by its host at `retryUntil` (retain-hook's hostDeadline), and a flush that overruns it buys
    // nothing. The first entry always goes out, so a chronically short budget still makes progress;
    // whatever is left is already durable, so the next write-back sends it.
    if (i > 0 && Date.now() + REQUEST_BUDGET_MS > retryUntil) return;
    const entry = queue[i];
    await submitWithRetry(
      () => submit(entry.content, entry.operationId, true),
      stillOurs,
      retryUntil
    );
    // Confirmed: drop it immediately, so a failure on a LATER entry cannot resubmit it as part of
    // the next flush. Whatever is still queued when this throws is what the next flush replays.
    const remaining = queue.slice(i + 1);
    const done = accepted(entry.operationId);
    cursors?.write(sessionId, remaining.length ? { ...done, pending: remaining } : done);
  }
}
