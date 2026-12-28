// Updated 2026-12-28 00:16 UTC by Codex (LIN-905).
import { createHash } from "node:crypto";
import { realpathSync } from "node:fs";
import { isAbsolute } from "node:path";
import { resolveProjectRoot } from "./bank";
import type { Config } from "./config";
import { sessionScope } from "./live-entry";
import {
  pendingContextFile,
  sessionCacheFile,
  takePendingContext,
  writeFileAtomic,
} from "./session-cache";

const TTL_MS = 5 * 60_000;

interface Block {
  at: number;
  text: string;
}

interface Destination {
  cfg: Config;
  bankId: string;
  cwd: string;
  sessionId?: string;
}

function canonicalDirectory(path: unknown): string | undefined {
  if (typeof path === "string" && isAbsolute(path)) return realpathSync(path);
}

// A shared bank or a remembered session root cannot identify the live checkout.
// Bind the roster cache too: a failed refresh falls back to its previous page count.
function toolContextKey(
  harness: string,
  ev: Record<string, unknown>,
  destination: Destination
): string | undefined {
  const { cwd, sessionId } = destination;
  try {
    const directory = canonicalDirectory(cwd);
    if (!directory || !sessionId) return;
    const repo = resolveProjectRoot(directory);
    if (repo.status === "failed") return;
    const project = repo.status === "resolved" ? repo.commonDir : directory;
    const workspace = canonicalDirectory(
      ev.workspaceRoot ?? (repo.status === "resolved" ? repo.root : directory)
    );
    if (!workspace) return;
    const scope = [
      harness,
      sessionScope(sessionId, destination),
      project,
      workspace,
      destination.cfg.autoInject,
    ];
    return createHash("sha256").update(JSON.stringify(scope)).digest("hex");
  } catch {
    return;
  }
}

function freshBlocks(harness: string, key: string): Block[] {
  try {
    const data = JSON.parse(takePendingContext(harness, key) ?? "null");
    if (data?.key !== key || !Array.isArray(data.blocks)) return [];
    const now = Date.now();
    return data.blocks.filter(
      (block: Block) =>
        typeof block?.text === "string" &&
        Number.isSafeInteger(block.at) &&
        block.at <= now &&
        now - block.at < TTL_MS
    );
  } catch {
    return [];
  }
}

// Claim before merging so a concurrent tool can't deliver a block we are about to
// re-publish. Keep each block's original age when another prompt adds a refresh.
function stashToolContext(harness: string, key: string, text: string): void {
  const blocks = freshBlocks(harness, key);
  if (!blocks.some((block) => block.text === text)) blocks.push({ at: Date.now(), text });
  try {
    writeFileAtomic(pendingContextFile(harness, key), JSON.stringify({ key, blocks }));
  } catch {
    /* best-effort, like the session cache */
  }
}

export interface HookStorage {
  cacheFile: string;
  deliver(text?: string): string | undefined;
}

export function hookStorage(
  { harness, defer }: { harness: string; defer: boolean | undefined },
  ev: Record<string, unknown>,
  destination: Destination
): HookStorage | undefined {
  if (!defer || !destination.sessionId) {
    return {
      cacheFile: sessionCacheFile(harness, destination.sessionId || "no-session"),
      deliver: (text) => text,
    };
  }
  const key = toolContextKey(harness, ev, destination);
  if (!key) return;
  return {
    cacheFile: sessionCacheFile(harness, key),
    deliver(text) {
      if (text) stashToolContext(harness, key, text);
      return undefined;
    },
  };
}

export function takeToolContext(
  harness: string,
  ev: Record<string, unknown>,
  destination: Destination
): string | undefined {
  const key = toolContextKey(harness, ev, destination);
  if (!key) return;
  return freshBlocks(harness, key)
    .map((block) => block.text)
    .join("\n\n");
}
