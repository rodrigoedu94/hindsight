// Updated 2026-12-27 12:13 UTC by Codex Astra (LIN-656).
import { stripInjectedMemory } from "./transcript-util";

const SINGLE = "Delegated task finished. Read the result with task_status ";
const BATCH = "Delegated tasks finished. Call task_status once per taskId in ";
const READ_MESSAGE = "Read the message with t3_thread_read ";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function payload(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    // A question can quote a complete notification and add its own words.
    return undefined;
  }
}

function taskId(value: unknown) {
  return typeof value === "string" && value.startsWith("node:delegated-task:");
}

function completion(prompt: string) {
  if (prompt.startsWith(SINGLE)) {
    const result = payload(prompt.slice(SINGLE.length));
    return isRecord(result) && taskId(result.taskId);
  }
  if (!prompt.startsWith(BATCH)) return false;
  const ids = payload(prompt.slice(BATCH.length));
  return Array.isArray(ids) && ids.length > 0 && ids.every(taskId);
}

const deliveryHeaders = [
  /^\[T3 Code: the agent in T3 thread "[^"]+"(?: on linked environment "[^"]+")? sent this message, not the user\.\]$/,
  /^\[T3 Code: scheduled task "[^"]+" sent this prompt, not the user typing in this chat\.\]$/,
  /^\[T3 Code: this message came through T3 Code's tools, not from the user typing in this chat\.\]$/,
];

function forwardedMessage(prompt: string) {
  const [header, body, extra] = prompt.split(/\r?\n\r?\n/, 3);
  if (!body || !deliveryHeaders.some((pattern) => pattern.test(header))) return false;
  // Hosts can deliver the agent's text directly. A message reference, in
  // contrast, has a known end, so keep a user's question that follows it.
  if (!body.startsWith(READ_MESSAGE)) return true;
  if (extra !== undefined) return false;
  const ref = payload(body.slice(READ_MESSAGE.length));
  return isRecord(ref) && typeof ref.threadId === "string" && typeof ref.itemId === "string";
}

function watchNotice(prompt: string) {
  if (
    /^Pull request #\d+ \([^\s)]+\) was (merged into [^\r\n]+|closed without merging), so T3 Code stopped watching it\./.test(
      prompt
    )
  ) {
    return prompt.endsWith("if that turn also leaves something open.");
  }
  if (
    !/^Update on pull request #\d+ \([^\s)]+\), which T3 Code is watching for you:\r?\n/.test(
      prompt
    )
  )
    return false;
  return (
    prompt.endsWith("so the thread returns to their inbox.") ||
    prompt.endsWith("Call watch_pull_request to watch it again.")
  );
}

function fromSystem(source: unknown) {
  return isRecord(source) && (source.kind === "monitor" || source.kind === "delegated_task");
}

// Most prompt hooks receive only text. Prefer the notification envelope when available.
export function isHostNotice(prompt: string, event: Record<string, unknown> = {}): boolean {
  if (event.createdBy === "user" || event.source === "user") return false;
  if (event.source === "poll_event" || fromSystem(event.source)) return true;
  if (isRecord(event.notification) && fromSystem(event.notification.source)) return true;
  return [completion, forwardedMessage, watchNotice].some((matches) => matches(prompt));
}

export function userPrompt(raw: string, event?: Record<string, unknown>): string {
  const prompt = stripInjectedMemory(raw).trim();
  return isHostNotice(prompt, event) ? "" : prompt;
}
