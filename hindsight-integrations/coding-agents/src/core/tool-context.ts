// Updated 2026-12-28 06:47 UTC by Codex Astra (LIN-656).
import { createHash, randomUUID } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { dirname, isAbsolute, join, relative, sep } from "node:path";
import { withVerifiedCheckout, type BankConfig } from "./bank";
import { loadConfig, resolveBankAt, resolveSessionBank, type Config } from "./config";
import { hookLocation } from "./session-destination";
import { log } from "./log";
import { diag } from "./diag";
import { probeGitLayout, type GitLayout } from "./git-layout";
import { commandHeaders } from "./header-command";
import type { ClientOpts } from "./hindsight";
import { sessionScope } from "./live-entry";
import { recallScope, scopeKey as recallKey } from "./recall-scope";
import { resolveRecallTags } from "./retain-stamp";
import {
  matchesDelivery,
  pendingContextFile,
  readSessionCache,
  writeFileAtomic,
  type ScopedDelivery,
  readSessionRoot,
  resetSessionCache,
  sessionCacheFile,
  sessionRootDir,
  startScopedRecall,
  withSessionRoot,
} from "./session-cache";

const TTL_MS = 5 * 60_000;

interface HookSource {
  harness: string;
  defer: boolean | undefined;
  sessionStart?: boolean;
  notice?: boolean;
  prompt?: string;
}

interface HookLocation {
  cfg: Config & BankConfig;
  cwd: string;
  sessionId?: string;
}

interface Destination extends HookLocation {
  bankId: string;
  derived: string;
  sessionRoot: string;
}

function canonicalDirectory(path: unknown): string | undefined {
  if (typeof path !== "string" || !isAbsolute(path)) return;
  // Resolve symlinks before "..", as the filesystem does when entering a directory.
  const directory = realpathSync.native(path);
  if (statSync(directory).isDirectory()) return directory;
}

// Bank names normalize Unicode. Distinct on-disk directories can have the same NFC name.
function containsDirectory(root: string, directory: string): boolean {
  const fromRoot = relative(root, directory);
  return !isAbsolute(fromRoot) && fromRoot.split(sep, 1)[0] !== "..";
}

function removeTemporary(path: string) {
  try {
    rmSync(path, { recursive: true, force: true });
  } catch {
    // Cleanup must not suppress a successfully claimed result.
  }
}

function checkoutScope(directory: string, workspaceRoot: unknown, repo: GitLayout) {
  if (repo.status === "failed") return;
  const workspace = canonicalDirectory(
    workspaceRoot ?? (repo.status === "resolved" ? repo.worktreeRoot : directory)
  );
  if (!workspace) return;
  if (repo.status === "resolved") {
    return { commonDir: repo.commonDir, root: repo.worktreeRoot, workspace };
  }
  // A plain workspace has no Git boundary. Only a real descendant can use its root.
  if (containsDirectory(workspace, directory)) return { root: workspace, workspace };
}

function authorizedDestination(
  { harness }: HookSource,
  { cwd, sessionId }: HookLocation,
  resolved: ReturnType<typeof resolveBankAt>
): Destination | undefined {
  if (!resolved) return;
  if (resolved.cfg.disabled) {
    log.debug(
      harness,
      "hook skipped: memory off for this directory (disabled, optInOnly, requireGitRepo or a banks override)",
      { bank: resolved.bankId }
    );
    return;
  }
  return { ...resolved, cwd, sessionId };
}

function clientOptions(
  { cfg, bankId }: Destination,
  read?: ReturnType<typeof readOptions>
): ClientOpts {
  return {
    apiUrl: cfg.apiUrl,
    apiToken: cfg.apiToken,
    headers: cfg.apiHeaders,
    headersProvider: commandHeaders(cfg.apiHeadersCommand),
    bank: bankId,
    maxParallelRetains: cfg.maxParallelRetains,
    observationScopes: cfg.observationScopes,
    ...read,
  };
}

function readOptions(harness: string, { cfg, bankId, cwd, sessionRoot, sessionId }: Destination) {
  return {
    pageSearchLimit: cfg.pageSearchLimit,
    pageSearchMinScores: cfg.pageSearchMinScores,
    recallOptions: cfg.recallOptions,
    recallTags: resolveRecallTags(
      cfg.recallTags,
      {
        directory: cwd,
        sessionRoot,
        harness,
        bankId,
        sessionId,
        verifiedProject: cfg.verifiedProject,
      },
      cfg.recallTagGroups,
      cfg.recallTagsMatch
    ),
    recallTagsMatch: cfg.recallTagsMatch,
  };
}

async function pinHeaders(client: ClientOpts, cfg: Config) {
  const headers = (await client.headersProvider?.(false)) ?? {};
  const names = Object.keys(cfg.apiHeadersCommand);
  if (names.some((name) => !headers[name]?.trim())) return;
  if (client.headersProvider) client.headersProvider = async () => headers;
  return names.sort().map((name) => [name, headers[name]]);
}

function scopeKey(parts: unknown[]): string {
  return createHash("sha256").update(JSON.stringify(parts)).digest("hex");
}

// Use the cache's own read scope to compare aliases before invoking a header provider.
function readScope(
  source: HookSource,
  location: HookLocation,
  sessionRoot: string,
  sessionId: string
) {
  // A consumer or an alias probe must never claim the transcript or choose its root.
  const resolved = resolveBankAt(location.cfg, source.harness, location.cwd, sessionRoot);
  const destination = authorizedDestination(source, location, resolved);
  if (!destination) return;
  const read = readOptions(source.harness, destination);
  return { destination, read, scope: readIdentity(sessionId, destination, read) };
}

function readIdentity(
  sessionId: string,
  destination: Destination,
  read: ReturnType<typeof readOptions>
) {
  const { cfg } = destination;
  return scopeKey([
    sessionScope(sessionId, destination),
    cfg.serverMode,
    cfg.serverMode === "daemon" ? cfg.daemonProfile : undefined,
    cfg.autoInject,
    cfg.sessionContext,
    cfg.apiHeaders,
    read,
  ]);
}

// The checkout bounds the session but need not be the directory it started in (#3563).
// Keep that first directory per checkout so a different workspace cannot name this bank.
function deferredSession(ev: Record<string, unknown>, location: HookLocation) {
  const { sessionId } = location;
  const directory = canonicalDirectory(location.cwd);
  if (!directory || !sessionId) return;
  const layout = probeGitLayout(directory);
  const checkout = checkoutScope(directory, ev.workspaceRoot, layout);
  if (!checkout) return;
  const rootId = scopeKey([sessionId, checkout]);
  return { directory, rootId, checkoutRoot: checkout.root, sessionId, layout };
}

type DeferredSession = NonNullable<ReturnType<typeof deferredSession>>;

function taskScope(harness: string, { cfg, cwd, bankId }: Destination, prompt = "") {
  return recallScope({ cfg, directory: cwd, harness, prompt, client: { bank: bankId } });
}

function deferredDestination(
  source: HookSource,
  location: HookLocation,
  session: DeferredSession,
  root: string
) {
  const { directory, checkoutRoot, sessionId } = session;
  const sessionRoot = canonicalDirectory(root);
  if (!sessionRoot || !containsDirectory(checkoutRoot, sessionRoot)) return;
  const logical = readScope(source, location, sessionRoot, sessionId);
  if (!logical) return;
  if (directory !== location.cwd) {
    const physical = readScope(source, { ...location, cwd: directory }, sessionRoot, sessionId);
    if (physical?.scope !== logical.scope) return;
  }
  // A branch may change tasks without changing banks or recall tags. A tool
  // must not claim the other task's batch just to reject its contents.
  const scope =
    logical.destination.cfg.autoInject === "scoped-recall"
      ? scopeKey([logical.scope, taskScope(source.harness, logical.destination)])
      : logical.scope;
  const identity = scopeKey([source.harness, session.rootId, scope]);
  return { ...logical, scope, identity };
}

function scopedReader(source: HookSource, ev: Record<string, unknown>, location: HookLocation) {
  const session = deferredSession(ev, location);
  if (!session) return;
  // A notice can cancel the first prompt while it authenticates. Only a
  // committed session root can authorize delivery.
  const root =
    readSessionRoot(source.harness, session.rootId) ??
    (source.notice ? session.directory : undefined);
  if (!root) return;
  const verified = { ...location, cfg: withVerifiedCheckout(location.cfg, session.layout) };
  return deferredDestination(source, verified, session, root);
}

// A host notice ends a scoped exchange without retrieving credentials or claiming a batch.
// Keep this marker outside the cache a concurrent retrieval is about to replace.
function noticeFile(harness: string, identity: string) {
  return sessionCacheFile(harness, identity) + ".notice";
}

function noticeEpoch(harness: string, identity: string) {
  try {
    return readFileSync(noticeFile(harness, identity), "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return "";
    throw error;
  }
}

// Re-read an existing route without claiming a root, a transcript or credentials.
function currentReader(
  source: HookSource,
  ev: Record<string, unknown>,
  location: Omit<HookLocation, "cfg">
) {
  const { harness } = source;
  const cfg = loadConfig({ harness });
  if (cfg.disabled) return;
  if (source.defer) return scopedReader(source, ev, { ...location, cfg });
  const { sessionId, cwd } = location;
  const root = sessionId ? (readSessionRoot(harness, sessionId) ?? cwd) : cwd;
  const direct = readScope(source, { ...location, cfg }, root, sessionId || "no-session");
  if (direct) return { ...direct, identity: direct.scope };
}

export function cancelScopedRecall(
  source: HookSource,
  ev: Record<string, unknown>,
  location: Omit<HookLocation, "cfg">
) {
  try {
    const context = currentReader({ ...source, notice: true }, ev, location);
    if (context?.destination.cfg.autoInject === "scoped-recall")
      writeFileAtomic(noticeFile(source.harness, context.identity), randomUUID());
  } catch {
    // A malformed or inaccessible checkout cannot affect another scope.
  }
}

function currentReadScope(
  source: HookSource,
  ev: Record<string, unknown>,
  original: Destination,
  identity: string
) {
  try {
    const current = currentReader(source, ev, { cwd: original.cwd, sessionId: original.sessionId });
    if (current?.identity !== identity) return;
    const { destination, read } = current;
    const scope = taskScope(source.harness, destination);
    return recallKey(destination.cfg, destination.bankId, scope, {
      recallTags: read.recallTags,
      epoch: noticeEpoch(source.harness, identity),
    });
  } catch {
    return;
  }
}

function promptOrder({ harness, prompt }: HookSource, destination: Destination, identity: string) {
  if (destination.cfg.autoInject !== "scoped-recall") return;
  if (!prompt) return { epoch: noticeEpoch(harness, identity) };

  // Authentication can complete out of order. Record arrival on the verified
  // route before the credential-specific delivery key is available.
  const latest = startScopedRecall(sessionCacheFile(harness, identity));
  if (!taskScope(harness, destination, prompt))
    writeFileAtomic(noticeFile(harness, identity), randomUUID());
  const epoch = noticeEpoch(harness, identity);
  return { identity, epoch, current: () => latest() && epoch === noticeEpoch(harness, identity) };
}

type DeferredRoute = NonNullable<ReturnType<typeof deferredDestination>>;
type PromptOrder = ReturnType<typeof promptOrder>;

function canAuthenticate(
  source: HookSource,
  { destination, identity }: DeferredRoute,
  pending: PromptOrder
) {
  if (!source.prompt) return true;
  if (!pending) return destination.cfg.autoInject !== "scoped-recall";
  if (pending.identity !== identity) return false;
  return pending.current?.() === true;
}

async function authenticateRoute(
  source: HookSource,
  rootId: string,
  route: DeferredRoute,
  pending: PromptOrder
) {
  const { harness, prompt } = source;
  const { destination, read, scope, identity } = route;
  if (!canAuthenticate(source, route, pending)) return;
  const order = prompt ? pending : promptOrder(source, destination, identity);
  const client = clientOptions(destination, read);
  const headers = await pinHeaders(client, destination.cfg);
  if (!headers || order?.current?.() === false) return;
  const key = scopeKey([harness, rootId, scope, headers]);
  return {
    key,
    client,
    destination,
    identity,
    epoch: order?.epoch,
    path: pendingContextFile(harness, key),
  };
}

// Register scoped producers before any asynchronous boundary, including the
// first-root election. Only the winner's route may run a credential command.
function routeAuthorization(source: HookSource, location: HookLocation, session: DeferredSession) {
  const { harness, prompt } = source;
  const { rootId, directory } = session;
  const resolve = (root: string) => deferredDestination(source, location, session, root);
  const recorded = readSessionRoot(harness, rootId);
  const arrival = prompt ? resolve(recorded ?? directory) : undefined;
  const pending = arrival && promptOrder(source, arrival.destination, arrival.identity);

  return async (root: string) => {
    const resolved = arrival && recorded === root ? arrival : resolve(root);
    if (!resolved) return;
    return authenticateRoute(source, rootId, resolved, pending);
  };
}

async function deferredContext(
  source: HookSource,
  ev: Record<string, unknown>,
  location: HookLocation,
  role: "producer" | "consumer"
) {
  try {
    const session = deferredSession(ev, location);
    if (!session) return;
    const { rootId, directory } = session;
    const verified = { ...location, cfg: withVerifiedCheckout(location.cfg, session.layout) };
    const authorize = routeAuthorization(source, verified, session);
    if (role === "consumer")
      return await authorize(readSessionRoot(source.harness, rootId) ?? directory);
    return await withSessionRoot(source.harness, rootId, directory, authorize);
  } catch {
    return;
  }
}

interface Batch {
  key: string;
  path: string;
}

interface Block {
  delivery?: ScopedDelivery;
  at: number;
  text: string;
}

// Each producer publishes a complete file. The consumer claims the whole batch by rename.
// Stage outside the batch so a claim cannot carry away an unfinished write.
function stashToolContext(batch: Batch, block: Block): void {
  const name = randomUUID();
  const tmp = join(dirname(batch.path), name + ".tmp");
  try {
    mkdirSync(dirname(batch.path), { recursive: true });
    writeFileSync(tmp, JSON.stringify({ key: batch.key, ...block }), { mode: 0o600, flag: "wx" });
    publishBlock(batch, { tmp, name });
  } catch {
    removeTemporary(tmp);
  }
}

function publishBlock({ path }: Batch, { tmp, name }: { tmp: string; name: string }) {
  for (;;) {
    mkdirSync(path, { recursive: true, mode: 0o700 });
    try {
      renameSync(tmp, join(path, name));
      return;
    } catch (error) {
      // A tool took the directory between mkdir and rename. Publish in the next batch.
      if ((error as NodeJS.ErrnoException).code !== "ENOENT" || !existsSync(tmp)) throw error;
    }
  }
}

function readBlock({ path, key }: Batch, name: string): Block[] {
  try {
    const block = JSON.parse(readFileSync(join(path, name), "utf8"));
    if (block?.key !== key) return [];
    if (typeof block.text === "string" && Number.isSafeInteger(block.at)) return [block];
  } catch {
    // A damaged block does not invalidate the rest of the batch.
  }
  return [];
}

type Guard = (delivery: ScopedDelivery) => boolean;

function freshBlocks(batch: Batch, allow: Guard): string {
  const now = Date.now();
  const blocks = readdirSync(batch.path)
    .flatMap((name) => readBlock(batch, name))
    .filter((block) => !("delivery" in block) || (!!block.delivery && allow(block.delivery)))
    .sort((a, b) => a.at - b.at);
  return uniqueBlocks(blocks, now);
}

function uniqueBlocks(blocks: Block[], now: number) {
  // A duplicate must not extend the original block’s lifetime.
  const first = new Map<string, number>();
  for (const { at, text } of blocks) {
    const previous = first.get(text);
    if (previous === undefined || at - previous >= TTL_MS) first.set(text, at);
  }
  return [...first]
    .filter(([, at]) => at <= now && now - at < TTL_MS)
    .map(([text]) => text)
    .join("\n\n");
}

export interface HookStorage {
  destination: Destination;
  client: ClientOpts;
  cacheFile: string;
  epoch?: string;
  currentScope?: () => string | undefined;
  deliver(text?: string, delivery?: ScopedDelivery): string | undefined;
}

function directHookStorage(
  source: HookSource,
  ev: Record<string, unknown>,
  location: HookLocation
): HookStorage | undefined {
  const { harness } = source;
  const resolved = resolveSessionBank(location.cfg, hookLocation(harness, ev, location));
  const destination = authorizedDestination(source, location, resolved);
  if (!destination) return;
  const read = source.sessionStart ? undefined : readOptions(harness, destination);
  const sessionId = destination.sessionId || "no-session";
  const storage: HookStorage = {
    destination,
    client: clientOptions(destination, read),
    cacheFile: sessionCacheFile(harness, sessionId),
    deliver: (text) => text,
  };
  if (read && destination.cfg.autoInject === "scoped-recall") {
    const identity = readIdentity(sessionId, destination, read);
    storage.epoch = noticeEpoch(harness, identity);
    storage.currentScope = () => currentReadScope(source, ev, destination, identity);
  }
  return storage;
}

export async function hookStorage(
  source: HookSource,
  ev: Record<string, unknown>,
  location: HookLocation
): Promise<HookStorage | undefined> {
  const { harness, defer } = source;
  if (!defer) return directHookStorage(source, ev, location);
  const context = await deferredContext(source, ev, location, "producer");
  if (!context) return;
  // Retain hooks still use the harness-wide session id.
  const { key, client, destination } = context;
  sessionRootDir(harness, location.sessionId, location.cwd);
  // Only an authorized producer knows which checkout's cache to reset.
  const cacheFile = sessionCacheFile(harness, key);
  if (source.sessionStart && ev.source === "compact") {
    resetSessionCache(cacheFile);
    diag(harness, "session_compacted", { session: destination.sessionId });
  }
  return {
    destination,
    client,
    cacheFile,
    epoch: context.epoch,
    currentScope: () => currentReadScope(source, ev, destination, context.identity),
    deliver(text, delivery) {
      if (text) stashToolContext(context, { at: Date.now(), text, delivery });
      return undefined;
    },
  };
}

export async function takeToolContext(
  harness: string,
  ev: Record<string, unknown>,
  location: HookLocation
): Promise<string | undefined> {
  const context = await deferredContext({ harness, defer: true }, ev, location, "consumer");
  if (!context) return;
  const source = { harness, defer: true };
  // Awaiting a credential command can span a checkout or permission change.
  // Check the route before the destructive rename, even for preamble-only batches.
  if (context.epoch !== undefined) {
    try {
      if (currentReader(source, ev, location)?.identity !== context.identity) return;
    } catch {
      return;
    }
  }
  return claimBatch(context, (delivery) => {
    const scope = currentReadScope(source, ev, context.destination, context.identity);
    const cache = readSessionCache(sessionCacheFile(harness, context.key));
    return matchesDelivery(delivery, cache, scope, Date.now());
  });
}

function claimBatch({ path, key }: Batch, allow: Guard): string | undefined {
  const claimed = path + "." + randomUUID() + ".claim";
  try {
    renameSync(path, claimed);
  } catch {
    return;
  }
  try {
    return freshBlocks({ path: claimed, key }, allow);
  } catch {
    return;
  } finally {
    removeTemporary(claimed);
  }
}
