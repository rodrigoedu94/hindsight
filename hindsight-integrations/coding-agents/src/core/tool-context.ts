// Updated 2026-12-28 00:32 UTC by Codex (LIN-905).
import { createHash, randomUUID } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { dirname, isAbsolute, join } from "node:path";
import type { Config } from "./config";
import { probeGitLayout } from "./git-layout";
import { commandHeaders } from "./header-command";
import type { ClientOpts } from "./hindsight";
import { sessionScope } from "./live-entry";
import { resolveRecallTags } from "./retain-stamp";
import { pendingContextFile, sessionCacheFile } from "./session-cache";

const TTL_MS = 5 * 60_000;

interface HookSource {
  harness: string;
  defer: boolean | undefined;
  sessionStart?: boolean;
}

interface Destination {
  cfg: Config;
  bankId: string;
  cwd: string;
  sessionRoot?: string;
  sessionId?: string;
}

function canonicalDirectory(path: unknown): string | undefined {
  if (typeof path === "string" && isAbsolute(path)) return realpathSync(path);
}

function removeTemporary(path: string) {
  try {
    rmSync(path, { recursive: true, force: true });
  } catch {
    // Cleanup must not suppress a successfully claimed result.
  }
}

function checkoutScope({ cwd }: Destination, workspaceRoot: unknown) {
  const directory = canonicalDirectory(cwd);
  if (!directory) return;
  const repo = probeGitLayout(directory);
  if (repo.status === "failed") return;
  const worktree = repo.status === "resolved" ? repo.worktreeRoot : directory;
  const workspace = canonicalDirectory(workspaceRoot ?? worktree);
  if (!workspace) return;
  return [repo.status === "resolved" ? repo.commonDir : directory, worktree, workspace];
}

function clientOptions(
  { harness, sessionStart, defer }: HookSource,
  destination: Destination
): ClientOpts {
  const { cfg, bankId, cwd, sessionRoot, sessionId } = destination;
  const options = {
    apiUrl: cfg.apiUrl,
    apiToken: cfg.apiToken,
    headers: cfg.apiHeaders,
    headersProvider: commandHeaders(cfg.apiHeadersCommand),
    bank: bankId,
    maxParallelRetains: cfg.maxParallelRetains,
    observationScopes: cfg.observationScopes,
  };
  if (sessionStart && !defer) return options;
  return {
    ...options,
    pageSearchLimit: cfg.pageSearchLimit,
    pageSearchMinScores: cfg.pageSearchMinScores,
    recallOptions: cfg.recallOptions,
    recallTags: resolveRecallTags(
      cfg.recallTags,
      { directory: cwd, sessionRoot, harness, bankId, sessionId },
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

// Resolve once after authorization. Even a retry must use the credentials that keyed the cache.
async function deferredContext(
  source: HookSource,
  ev: Record<string, unknown>,
  destination: Destination
) {
  const { cfg, sessionId } = destination;
  const { harness } = source;
  try {
    const checkout = checkoutScope(destination, ev.workspaceRoot);
    if (!checkout || !sessionId) return;
    const client = clientOptions(source, destination);
    const headers = await pinHeaders(client, cfg);
    if (!headers) return;
    const scope = [
      harness,
      sessionScope(sessionId, destination),
      checkout,
      cfg.autoInject,
      cfg.sessionContext,
      client.headers,
      headers,
      client.recallTags,
      client.recallTagsMatch,
      client.recallOptions,
    ];
    const key = createHash("sha256").update(JSON.stringify(scope)).digest("hex");
    return { key, client, path: pendingContextFile(harness, key) };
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
  client: ClientOpts;
  cacheFile: string;
  deliver(text?: string): string | undefined;
}

export async function hookStorage(
  source: HookSource,
  ev: Record<string, unknown>,
  destination: Destination
): Promise<HookStorage | undefined> {
  const { harness, defer } = source;
  if (!defer) {
    return {
      client: clientOptions(source, destination),
      cacheFile: sessionCacheFile(harness, destination.sessionId || "no-session"),
      deliver: (text) => text,
    };
  }
  const context = await deferredContext(source, ev, destination);
  if (!context) return;
  const { key, client } = context;
  return {
    client,
    cacheFile: sessionCacheFile(harness, key),
    deliver(text) {
      if (text) stashToolContext(context, { at: Date.now(), text });
      return undefined;
    },
  };
}

export async function takeToolContext(
  harness: string,
  ev: Record<string, unknown>,
  destination: Destination
): Promise<string | undefined> {
  const context = await deferredContext({ harness, defer: true }, ev, destination);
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
