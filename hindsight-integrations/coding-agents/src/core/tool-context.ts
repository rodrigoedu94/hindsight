// Updated 2026-12-28 01:21 UTC by Codex (LIN-905).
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
import { resolveBankAt, resolveSessionBank, type Config } from "./config";
import { hookLocation } from "./session-destination";
import { log } from "./log";
import { diag } from "./diag";
import { probeGitLayout, type GitLayout } from "./git-layout";
import { commandHeaders } from "./header-command";
import type { ClientOpts } from "./hindsight";
import { sessionScope } from "./live-entry";
import { resolveRecallTags } from "./retain-stamp";
import {
  pendingContextFile,
  readSessionRoot,
  resetSessionCache,
  sessionCacheFile,
  sessionRootDir,
  withSessionRoot,
} from "./session-cache";

const TTL_MS = 5 * 60_000;

interface HookSource {
  harness: string;
  defer: boolean | undefined;
  sessionStart?: boolean;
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
  const { cfg } = destination;
  const read = readOptions(source.harness, destination);
  const scope = scopeKey([
    sessionScope(sessionId, destination),
    cfg.serverMode,
    cfg.serverMode === "daemon" ? cfg.daemonProfile : undefined,
    cfg.autoInject,
    cfg.sessionContext,
    cfg.apiHeaders,
    read,
  ]);
  return { destination, read, scope };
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
  return logical;
}

// Resolve once after authorization. Even a retry must use the credentials that keyed the cache.
async function authorizedContext(
  source: HookSource,
  location: HookLocation,
  session: DeferredSession,
  root: string
) {
  const resolved = deferredDestination(source, location, session, root);
  if (!resolved) return;
  const { destination, read, scope } = resolved;
  const client = clientOptions(destination, read);
  const headers = await pinHeaders(client, destination.cfg);
  if (!headers) return;
  const { harness } = source;
  const key = scopeKey([harness, session.rootId, scope, headers]);
  return { key, client, destination, path: pendingContextFile(harness, key) };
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
    const authorize = (root: string) => authorizedContext(source, verified, session, root);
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

function freshBlocks(batch: Batch): string {
  const now = Date.now();
  const blocks = readdirSync(batch.path)
    .flatMap((name) => readBlock(batch, name))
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
  deliver(text?: string): string | undefined;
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
  return {
    destination,
    client: clientOptions(
      destination,
      source.sessionStart ? undefined : readOptions(harness, destination)
    ),
    cacheFile: sessionCacheFile(harness, destination.sessionId || "no-session"),
    deliver: (text) => text,
  };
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
    deliver(text) {
      if (text) stashToolContext(context, { at: Date.now(), text });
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
  return claimBatch(context);
}

function claimBatch({ path, key }: Batch): string | undefined {
  const claimed = path + "." + randomUUID() + ".claim";
  try {
    renameSync(path, claimed);
  } catch {
    return;
  }
  try {
    return freshBlocks({ path: claimed, key });
  } catch {
    return;
  } finally {
    removeTemporary(claimed);
  }
}
