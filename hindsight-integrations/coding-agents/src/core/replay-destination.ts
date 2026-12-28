// 2026-12-28 15:56 UTC by Codex Astra (LIN-788).
import { applyBankConfig, resolveBankAt, type Config } from "./config";
import type { RetainCursor } from "./retain-cursor";
import { readSessionRoot } from "./session-cache";
import { canResumeTranscript, compatibleCapture } from "./session-destination";

export interface ReplayRef {
  harness: string;
  sessionId: string;
  transcriptPath?: string;
}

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

export function replayDestination(base: Config, cursor: RetainCursor, ref: ReplayRef) {
  const first = readSessionRoot(ref.harness, ref.sessionId);
  if (cursor.directory && !first) return;
  // A retry can check an existing binding, never establish one for an old cursor.
  const target = first
    ? replayFromRoot(base, cursor, ref.harness, first)
    : replayWithoutRoot(base, cursor.bank, ref.transcriptPath);
  if (!target?.cfg.retainSessions) return;
  if (canResumeTranscript(ref, target, { requireBinding: Boolean(first) })) return target;
}
