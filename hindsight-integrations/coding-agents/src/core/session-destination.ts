import { createHash } from "node:crypto";
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import type { Config } from "./config";
import { diag } from "./diag";
import type { RetainCursor } from "./retain-cursor";
import { SESSION_HARNESSES } from "./session-events";
import { sessionsUnsupported, sessionStateDir } from "./session-sync";
import { fileCursorStore, writeFileAtomic } from "./session-cache";

export interface TranscriptRef {
  harness: string;
  sessionId?: string;
  transcriptPath?: string;
}

export function transcriptPathOf(ev: Record<string, unknown>, harness: string): string | undefined {
  const camelCase = harness === "antigravity-cli" || harness === "copilot-cli";
  const path = camelCase ? ev.transcriptPath : ev.transcript_path;
  return typeof path === "string" ? path : undefined;
}

export function hookLocation(
  harness: string,
  ev: Record<string, unknown>,
  { cwd, sessionId }: { cwd?: string; sessionId?: string }
) {
  return {
    harness,
    sessionId,
    cwd: cwd || process.cwd(),
    transcriptPath: transcriptPathOf(ev, harness),
  };
}

interface Destination {
  cfg: Config;
  bankId: string;
}

function sortedPairs(map: Record<string, string> | undefined): [string, string][] {
  return Object.entries(map ?? {})
    .map(([k, v]): [string, string] => [k.toLowerCase(), v])
    .sort(([ak, av], [bk, bv]) => (ak < bk ? -1 : ak > bk ? 1 : av < bv ? -1 : av > bv ? 1 : 0));
}

export function accountScope(cfg: Config): string {
  return hash(
    JSON.stringify([
      cfg.apiToken ?? null,
      sortedPairs(cfg.apiHeaders),
      sortedPairs(cfg.apiHeadersCommand),
    ])
  );
}

function hash(value: string): string {
  return createHash("sha256").update(value).digest("hex");
}

function scope({ cfg, bankId }: Destination): string {
  return hash(JSON.stringify([bankId, cfg.apiUrl, accountScope(cfg)]));
}

function sameCapturePolicy(left: Config, right: Config): boolean {
  return (
    left.retainActions === right.retainActions &&
    (left.autoInject === "thoughts") === (right.autoInject === "thoughts") &&
    JSON.stringify(left.skipOriginators) === JSON.stringify(right.skipOriginators)
  );
}

function destinationFiles({ harness, sessionId, transcriptPath }: TranscriptRef) {
  if (!sessionId) return;
  const dir = join(tmpdir(), `hindsight-${harness}`);
  const transcript = transcriptPath ? resolve(transcriptPath) : "";
  return {
    harness,
    sessionId,
    transcriptPath,
    segmented: join(dir, `${hash(sessionId)}.segmented`),
    blocked: join(dir, `${hash(sessionId)}.blocked`),
    pending: join(dir, `${hash(sessionId)}.unresolved`),
    noRetain: join(dir, `${hash(sessionId)}.no-retain`),
    destination: join(dir, `${hash(JSON.stringify([sessionId, transcript]))}.destination`),
  };
}

function readDestination(file: string): string | undefined {
  try {
    return readFileSync(file, "utf8");
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === "ENOENT" ? undefined : "blocked";
  }
}

function claim(file: string, key: string): boolean {
  const existing = readDestination(file);
  if (existing !== undefined) return existing === key;
  mkdirSync(dirname(file), { recursive: true });
  try {
    writeFileSync(file, key, { flag: "wx", mode: 0o600 });
    return true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    return readDestination(file) === key;
  }
}

/** Project hints can restrict what a hook captures even before a transcript has a bank. */
export function compatibleCapture(current: Config, source: Config): boolean {
  return (
    !current.disabled &&
    !source.disabled &&
    current.apiUrl === source.apiUrl &&
    accountScope(current) === accountScope(source) &&
    sameCapturePolicy(current, source)
  );
}

type Bindings = NonNullable<ReturnType<typeof destinationFiles>>;

export function isSegmented(ref: TranscriptRef): boolean {
  const files = destinationFiles(ref);
  return !!files && readDestination(files.segmented) !== undefined;
}

export function isTranscriptBlocked(ref: TranscriptRef): boolean {
  const files = destinationFiles(ref);
  return !!files && readDestination(files.blocked) !== undefined;
}

// Restoring an earlier prefix cannot establish who owns turns added during the divergence.
export function blockAmbiguousTranscript(ref: TranscriptRef): void {
  diag(ref.harness, "retain_ambiguous_cross_bank_rewrite", { session: ref.sessionId });
  const files = destinationFiles(ref);
  if (files) writeFileAtomic(files.blocked, "blocked");
}

// A streamed session must not follow a per-turn cursor: it would replay the
// whole transcript. Only a confirmed fallback on the original route can split.
function perTurnOnly(cfg: Config, files: Bindings, firstBank: string): boolean {
  if (!SESSION_HARNESSES[files.harness]) return true;
  if (!cfg.sessionsApi && cfg.autoInject !== "thoughts") return true;
  return sessionsUnsupported(sessionStateDir(files.sessionId), {
    sessionId: files.sessionId,
    bankId: firstBank,
    endpoint: cfg.apiUrl,
    account: accountScope(cfg),
  });
}

// The cursor belongs to the most recent file. A continuation rollout (#4493)
// can have a new name, but must have the same destination as its predecessor.
function hasBoundary(cursor: RetainCursor, files: Bindings, anchor: string): boolean {
  if (!Number.isSafeInteger(cursor.turns) || cursor.turns <= 0) return false;
  const transcriptPath = cursor.paths?.at(-1);
  if (!transcriptPath) return false;
  const previous = destinationFiles({ ...files, transcriptPath });
  return !!previous && readDestination(previous.destination) === anchor;
}

function boundaryBank(files: Bindings, anchor: string) {
  const cursor = fileCursorStore(files.harness).read(files.sessionId);
  if (!cursor || cursor.session) return;
  if (!hasBoundary(cursor, files, anchor)) return;
  const first = cursor.segments?.[0] ?? cursor;
  return first.bank;
}

function segmentKey(cfg: Config, anchor: string, files: Bindings): string | undefined {
  if (!cfg.retainSessions) return;
  const firstBank = boundaryBank(files, anchor);
  if (!firstBank || !perTurnOnly(cfg, files, firstBank)) return;
  return hash(JSON.stringify([anchor, cfg.apiUrl, accountScope(cfg)]));
}

function acceptsRoute(files: Bindings, current: Destination, original: Destination): boolean {
  if (!compatibleCapture(current.cfg, original.cfg)) return false;
  const anchor = scope(original);
  if (current.bankId === original.bankId && readDestination(files.segmented) === undefined) {
    return claim(files.destination, anchor);
  }
  const key = segmentKey(current.cfg, anchor, files);
  if (!key || key !== segmentKey(original.cfg, anchor, files)) return false;
  return claim(files.segmented, key) && claim(files.destination, anchor);
}

function pendingChecks(dir: string): string[] {
  try {
    return readdirSync(dir).map((name) => join(dir, name));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
}

function acceptsDestination(files: Bindings, current: Destination, original: Destination): boolean {
  if (!acceptsRoute(files, current, original)) {
    writeFileAtomic(files.blocked, "blocked");
    return false;
  }
  if (current.cfg.retainSessions !== original.cfg.retainSessions) {
    writeFileAtomic(files.noRetain, "no-retain");
  }
  return true;
}

function pauseTranscript(files: Bindings, cwd: string, known: Destination | null): void {
  if (known?.cfg.disabled) {
    writeFileAtomic(files.blocked, "blocked");
    return;
  }
  claim(join(files.pending, hash(cwd)), cwd);
}

function verifyPending(
  files: Bindings,
  directory: string,
  { current, original }: { current: Destination; original: Destination },
  resolveAt: (directory: string) => Destination | null
): boolean {
  for (const file of pendingChecks(files.pending)) {
    const cwd = readFileSync(file, "utf8");
    if (join(files.pending, hash(cwd)) !== file) return false;
    const previous = cwd === directory ? current : resolveAt(cwd);
    if (!previous) {
      pauseTranscript(files, directory, current);
      return false;
    }
    // A recovered route proves access, but no Stop recorded where its turns ended.
    if (previous.bankId !== current.bankId) {
      blockAmbiguousTranscript(files);
      return false;
    }
    if (!acceptsDestination(files, previous, original)) return false;
    rmSync(file, { force: true });
  }
  return true;
}

/** A transient Git failure leaves the directory unverified. Check it before allowing any
 * transcript replay, even if the next hook already moved back to the session root. */
export function bindTranscript(
  ref: TranscriptRef & { cwd: string },
  current: Destination | null,
  original: Destination | null,
  resolveAt: (directory: string) => Destination | null
): "enabled" | "no-retain" | "disabled" {
  const files = destinationFiles(ref);
  if (!files) return "enabled";
  if (readDestination(files.blocked) !== undefined) return "disabled";
  try {
    if (!current || !original) {
      pauseTranscript(files, ref.cwd, current ?? original);
      return "disabled";
    }
    if (!acceptsDestination(files, current, original)) return "disabled";
    if (!verifyPending(files, ref.cwd, { current, original }, resolveAt)) return "disabled";
    return readDestination(files.noRetain) === undefined ? "enabled" : "no-retain";
  } catch {
    return "disabled";
  }
}

/** Detached retries and dirty cursors may predate the last directory change. */
export function canResumeTranscript(
  ref: TranscriptRef,
  target: Destination,
  { requireBinding = false } = {}
): boolean {
  if (target.cfg.disabled) return false;
  const files = destinationFiles(ref);
  if (!files) return !requireBinding;
  if (readDestination(files.blocked) !== undefined) return false;
  if (readDestination(files.noRetain) !== undefined) return false;
  try {
    if (pendingChecks(files.pending).length) return false;
  } catch {
    return false;
  }
  return matchesBinding(files, target, requireBinding);
}

function matchesBinding(files: Bindings, target: Destination, requireBinding: boolean) {
  const saved = readDestination(files.destination);
  const segmented = readDestination(files.segmented);
  if (segmented !== undefined) {
    return !!saved && segmented === segmentKey(target.cfg, saved, files);
  }
  return saved === undefined ? !requireBinding : saved === scope(target);
}
