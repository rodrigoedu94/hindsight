import { jsonlLines } from "./jsonl";
import type { SessionMessage } from "./session-events";
import { hasKeptToolInput, keptToolText, stripInjectedMemory } from "./transcript-util";

/** A question waits for the user's answer. A reply waits for delivery. Keep only its byte
 *  offset in the cursor so the temporary state file never holds the text of an unsent message. */
export type PendingClaudeTools = [callId: string, source: "question" | number][];

function originalCallText(text: string, id: string): string {
  const blocks = JSON.parse(text)?.message?.content;
  if (!Array.isArray(blocks)) return "";
  const call = blocks.find((b) => b?.type === "tool_use" && b.id === id);
  if (typeof call?.name !== "string") return "";
  return keptToolText(call.name, call.input);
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

/** Keep calls and results for live checks. Only the spoken part also belongs in the document. */
export function addClaudeToolMessages(
  lines: { at: number; events: SessionMessage[] }[],
  path: string,
  previous?: PendingClaudeTools
): PendingClaudeTools | undefined {
  const pending = new Map(previous);
  for (const line of lines) {
    line.events = line.events.flatMap((message) => {
      const call = message.tool_calls?.[0];
      if (call?.id) {
        const name = call.function.name;
        if (name === "AskUserQuestion") pending.set(call.id, "question");
        else if (hasKeptToolInput(call.function)) pending.set(call.id, line.at);
      }
      if (message.role !== "tool") return message;
      const spoken = spokenMessage(message, pending, path);
      return spoken ? [message, spoken] : message;
    });
  }
  return pending.size ? [...pending] : undefined;
}
