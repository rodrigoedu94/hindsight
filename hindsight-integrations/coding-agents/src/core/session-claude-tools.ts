import { jsonlLines } from "./jsonl";
import type { SessionMessage } from "./session-events";
import {
  hasKeptToolInput,
  keptToolText,
  sessionMemoryNote,
  stripInjectedMemory,
} from "./transcript-util";

/** Inspect the original inputs before the session's tool argument cap cuts a path or command. */
export function claudeNoteIds(
  harness: string,
  line: Record<string, unknown>
): Set<string> | undefined {
  if (harness !== "claude-code" || line.type !== "assistant") return;
  const blocks = (line.message as { content?: unknown } | undefined)?.content;
  if (!Array.isArray(blocks)) return;
  const ids = blocks
    .filter((b) => b?.type === "tool_use" && sessionMemoryNote(b.input))
    .map((b) => b.id);
  return ids.length ? new Set(ids) : undefined;
}

/** A question waits for the user's answer. A reply waits for delivery. Keep only its byte
 *  offset in the cursor so the temporary state file never holds the text of an unsent message. */
export type PendingClaudeTools = [callId: string, source: "question" | number][];

function originalCallText(text: string, id: string): string {
  const blocks = JSON.parse(text)?.message?.content;
  if (!Array.isArray(blocks)) return "";
  const call = blocks.find((b) => b?.type === "tool_use" && b.id === id);
  if (!call) return "";
  return keptToolText(call.name, call.input) || sessionMemoryNote(call.input);
}

function deliveredText(path: string, at: number, id: string): string {
  // The call sent to the server already cut long arguments. Apply the rule to the original.
  try {
    for (const { text } of jsonlLines(path, { from: at })) {
      return text ? originalCallText(text, id) : "";
    }
  } catch {
    // The transcript can be replaced between the call and its result.
  }
  return "";
}

function spokenMessage(
  result: SessionMessage,
  pending: Map<string, "question" | number>,
  path: string
): SessionMessage | undefined {
  const id = result.tool_call_id;
  if (!id) return;
  const source = pending.get(id);
  pending.delete(id);
  if (source === undefined || result.is_error) return;
  const question = source === "question";
  const content = question
    ? stripInjectedMemory(result.content ?? "").trim()
    : deliveredText(path, source, id);
  if (!content) return;
  return {
    id: `${result.id}:spoken`,
    role: question ? "user" : "assistant",
    content,
    ...(result.timestamp ? { timestamp: result.timestamp } : {}),
  };
}

function pendingSource(
  call: NonNullable<SessionMessage["tool_calls"]>[number],
  line: { at: number; noteIds?: Set<string> }
) {
  if (call.function.name === "AskUserQuestion") return "question";
  if (hasKeptToolInput(call.function) || line.noteIds?.has(call.id)) return line.at;
}

/** Only successful replies, answers and memory writes also become document text. */
export function addClaudeToolMessages(
  lines: { at: number; events: SessionMessage[]; noteIds?: Set<string> }[],
  path: string,
  previous?: PendingClaudeTools
): PendingClaudeTools | undefined {
  const pending = new Map(previous);
  for (const line of lines) {
    line.events = line.events.flatMap((message) => {
      const call = message.tool_calls?.[0];
      if (call?.id) {
        const source = pendingSource(call, line);
        if (source !== undefined) pending.set(call.id, source);
      }
      if (message.role !== "tool") return message;
      const spoken = spokenMessage(message, pending, path);
      return spoken ? [message, spoken] : message;
    });
  }
  return pending.size ? [...pending] : undefined;
}
