// 2026-12-28 16:12 UTC by Codex Astra (LIN-788).
import type { TransportTurn } from "./chat";
import type { Config } from "./config";
import { diag } from "./diag";
import { describeError } from "./log";
import type { ReplayRef } from "./replay-destination";
import { readClaudeTranscript } from "./transcript";
import { stripInjectedMemory } from "./transcript-util";

/** Read a harness's transcript file into normalized turns. Claude and Codex use different JSONL
 *  schemas, so each harness supplies its own reader (default: Claude). */
export type TranscriptReader = (path: string) => TransportTurn[];

/** Normalize a harness's `lastAssistantMessage` into the same text its transcript reader would
 *  produce for that message. Harness-specific because the field is not always prose: Dcode sends
 *  `str(content)`, a Python repr, whenever the provider returns content blocks. Defaults to
 *  identity for harnesses that send the reply verbatim. */
export type LastMessageReader = (raw: string) => string;

export interface StopReaders {
  /** Harness-specific transcript parser. Defaults to the Claude JSONL reader. */
  readTranscript?: TranscriptReader;
  /** Which client started the session, read from the transcript — gates `skipOriginators`. Only
   *  Codex records one (core/transcript-codex.ts). */
  originator?(transcriptPath: string): string | undefined;
}

export interface ReplayReaders extends StopReaders {
  /** Reads back from the HOST an orphan whose cursor names no transcript file: the persistent-plugin
   *  runtime holds its turns in memory (core/runtime.ts). Absent, such an orphan is skipped. */
  fetchTurns?: (sessionId: string) => Promise<TransportTurn[]>;
}

// Stop can arrive before the final reply is flushed. Only an assistant turn
// can be the same reply, even when the user sent exactly the same text.
export function includeStopReply(turns: TransportTurn[], raw?: string, decode?: LastMessageReader) {
  if (!raw) return;
  const content = stripInjectedMemory(decode?.(raw) ?? raw).trim();
  if (!content) return;
  const last = turns.at(-1);
  if (last?.role === "assistant" && last.content === content) return;
  turns.push({ role: "assistant", content, timestamp: new Date().toISOString() });
}

export function excludedOriginator(cfg: Config, spec: StopReaders, transcriptPath: string) {
  if (!cfg.skipOriginators.length) return;
  const originator = spec.originator?.(transcriptPath);
  if (originator && cfg.skipOriginators.includes(originator)) return originator;
}

export async function readOrphan(args: ReplayReaders, ref: ReplayRef, cfg: Config) {
  const { harness, sessionId, transcriptPath } = ref;
  if (transcriptPath && excludedOriginator(cfg, args, transcriptPath)) return;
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
