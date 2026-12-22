import { createHash } from "node:crypto";
import { SESSION_HARNESSES, type SessionMessage } from "./session-events";
import { codexOriginator } from "./transcript-codex";

/** The detached prompt and tool hooks must respect the same exclusions as Stop. */
export function sessionDecoder(harness: string, path: string | undefined, excluded: string[]) {
  const decode = SESSION_HARNESSES[harness]?.eventsOf;
  if (harness !== "codex") return decode;
  if (!path || !excluded.length) return decode;
  return excluded.includes(codexOriginator(path) ?? "") ? undefined : decode;
}

const MESSAGE_CAP = 50_000;

/** Split after matching hook and transcript copies, before assigning batch checkpoints.
 * Keep the original id for the first part and never shift a sibling block's id. */
export function messageParts(message: SessionMessage): SessionMessage[] {
  const text = message.content;
  if (message.role === "tool") return [message];
  if (!text || text.length <= MESSAGE_CAP) return [message];
  const key = createHash("sha256").update(message.id).digest("hex");
  const parts: SessionMessage[] = [];
  let start = 0;
  while (start < text.length) {
    let end = Math.min(start + MESSAGE_CAP, text.length);
    if (end < text.length && /[\uD800-\uDBFF]/.test(text[end - 1])) end--;
    parts.push({
      ...message,
      id: start ? `part:${key}:${start}` : message.id,
      content: text.slice(start, end),
    });
    start = end;
  }
  return parts;
}
