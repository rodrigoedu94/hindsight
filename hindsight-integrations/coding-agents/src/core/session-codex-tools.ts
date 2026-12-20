import { jsonlLines } from "./jsonl";
import type { SessionMessage } from "./session-events";
import { commandText, parseArgs } from "./transcript-codex";
import { hasKeptToolInput, keptToolText } from "./transcript-util";

type RecordData = Record<string, unknown>;
const inputTypes = new Set(["function_call", "custom_tool_call"]);
const outputTypes = new Set(["function_call_output", "custom_tool_call_output"]);
const rejected = new Set(["declined", "failed", "cancelled", "canceled", "aborted", "interrupted"]);

export function commandFailed(item: RecordData): boolean {
  const code = Number(item.exit_code ?? item.exitCode ?? 0);
  return rejected.has(String(item.status)) || item.is_error === true || code !== 0;
}

interface Source {
  harness: string;
  transcriptPath?: string;
  turnEnd?: boolean;
}

type Call = { id: string; kind: "call"; content: string };
type Result = { id: string; kind: "result"; failed: boolean };
type Delivery = Call | Result;
interface Line {
  response: boolean;
  at: number;
  events: SessionMessage[];
  delivery?: Delivery;
}

// A result can arrive on the next hook. Persist only where the input was recorded.
type CommandState = number | "settled";
export type PendingCodexCommands = [callId: string, state: CommandState][];

function commandReply(input: RecordData): string {
  const command = commandText(input.cmd ?? input.command);
  return keptToolText("exec_command", { ...input, command });
}

function directReply(payload: RecordData): string {
  const { name } = payload;
  if (typeof name !== "string" || !hasKeptToolInput({ name })) return "";
  const args = parseArgs(payload.arguments ?? payload.input);
  if (!args || typeof args !== "object") return "";
  return name === "exec_command" ? commandReply(args as RecordData) : keptToolText(name, args);
}

function reportedError(response: RecordData | undefined): boolean {
  return response?.isError === true || response?.is_error === true;
}

export function mcpFailed(item: RecordData, result: unknown): boolean {
  return commandFailed(item) || !!item.error || reportedError(result as RecordData | undefined);
}

function runnerFailed(text: string): boolean {
  // A file or a tool reply can quote an exit status. Only read the runner's header.
  const end = text.search(/\r?\nOutput:/);
  if (end < 0) return false;
  const exit = /^(?:Process exited with code |Exit code:[ \t]*)(-?\d+)[ \t]*\r?$/m.exec(
    text.slice(0, end)
  );
  return Number(exit?.[1] ?? 0) !== 0;
}

function outputFailed(output: unknown): boolean {
  if (typeof output === "string" && !output.trimStart().startsWith("{"))
    return runnerFailed(output);
  const result = parseArgs(output) as RecordData | undefined;
  const metadata = result?.metadata as RecordData | undefined;
  return reportedError(result) || commandFailed(metadata ?? {});
}

function resultFailed(payload: RecordData): boolean {
  return commandFailed(payload) || !!payload.error || outputFailed(payload.output);
}

export function responseResult(payload: RecordData) {
  if (!outputTypes.has(String(payload.type))) return;
  const output = payload.output ?? "";
  return {
    text: typeof output === "string" ? output : JSON.stringify(output),
    failed: resultFailed(payload),
  };
}

type ResultSource = [id: string, response: boolean, failed: boolean];

/** A completed item and a response can report the same result on separate hook reads.
 * Match by call id, never by output text. Keep new evidence of failure. */
export function distinctResults(lines: Line[], previous: ResultSource[] = []): ResultSource[] {
  const recent = new Map(previous.map((item) => [item[0], item]));
  for (const line of lines) {
    line.events = line.events.filter((message) => {
      const id = message.tool_call_id;
      if (!id) return true;
      const earlier = recent.get(id);
      const failed = message.is_error === true;
      if (earlier && earlier[1] !== line.response) {
        recent.delete(id);
        return failed && !earlier[2];
      }
      recent.set(id, [id, line.response, failed]);
      return true;
    });
  }
  return [...recent.values()].slice(-100);
}

function responseDelivery(p: RecordData, id: string): Delivery | undefined {
  if (outputTypes.has(String(p.type))) {
    return { id, kind: "result", failed: resultFailed(p) };
  }
  if (!inputTypes.has(String(p.type)) || commandFailed(p)) return;
  const content = directReply(p);
  if (content) return { id, kind: "call", content };
}

export function codexDelivery(source: Source, line: RecordData, at: number): Delivery | undefined {
  if (source.harness !== "codex") return;
  return deliveryOf(line, at);
}

export function responseCallId(payload: RecordData, at: number): string {
  return String(payload.call_id ?? payload.id ?? `o${at}:0`);
}

function deliveryOf(line: RecordData, at: number): Delivery | undefined {
  const p = line.payload as RecordData | undefined;
  if (!p) return;
  const id = responseCallId(p, at);
  if (line.type === "response_item" && hasKeptToolInput()) return responseDelivery(p, id);
  if (line.type === "event_msg" && p.type === "exec_command_end") {
    return { id, kind: "result", failed: commandFailed(p) };
  }
}

function commandFailure({ response, delivery }: Line): string[] {
  if (response || delivery?.kind !== "result") return [];
  return delivery.failed ? [delivery.id] : [];
}

function isAction(message: SessionMessage): boolean {
  return message.role === "tool" || !!message.tool_calls;
}

function markFailed(line: Line, failed: Set<string>): string[] {
  const result = line.events.find((m) => m.role === "tool");
  if (!result?.tool_call_id || !failed.has(result.tool_call_id)) return [];
  result.is_error = true;
  if (line.delivery?.kind === "result") line.delivery.failed = true;
  // A completed item can also contain a synthesized reply. A failed call never delivered it.
  line.events = line.events.filter(isAction);
  return [result.tool_call_id];
}

/** The runner reports the exit code separately from the response text, sometimes
 * on an earlier hook. Carry only unmatched failure ids between reads. */
export function applyCommandFailures(lines: Line[], previous: string[] = []): string[] {
  const failed = new Set([...previous, ...lines.flatMap(commandFailure)]);
  if (!failed.size) return [];
  const matched = lines.flatMap((line) => markFailed(line, failed));
  for (const id of matched) failed.delete(id);
  return [...failed].slice(-100);
}

function replyMessage(line: { at: number }, call: Call, timestamp: unknown): SessionMessage {
  const dated = typeof timestamp === "string" && Number.isFinite(Date.parse(timestamp));
  return {
    id: `o${line.at}:spoken`,
    role: "assistant",
    content: call.content,
    ...(dated ? { timestamp } : {}),
  };
}

function deliveredReply(
  path: string,
  position: { at: number; id: string }
): SessionMessage | undefined {
  const { at, id } = position;
  try {
    for (const { text } of jsonlLines(path, { from: at })) {
      if (!text) return;
      const line = JSON.parse(text);
      const call = deliveryOf(line, at);
      if (call?.kind !== "call" || call.id !== id) return;
      return replyMessage(position, call, line.timestamp);
    }
  } catch {
    // A rotated transcript may no longer contain the original call.
  }
}

class CommandReplies {
  private readonly calls = new Map<string, SessionMessage>();
  readonly commands: Map<string, CommandState>;

  get pending(): PendingCodexCommands | undefined {
    return this.commands.size ? [...this.commands] : undefined;
  }

  constructor(
    private readonly path: string,
    previous?: PendingCodexCommands
  ) {
    this.commands = new Map(previous);
  }

  accept(line: Line, delivery: Delivery) {
    if (delivery.kind === "result") {
      this.settle(line, delivery);
      return;
    }
    const call = line.events[0];
    if (!call) return;
    this.commands.set(delivery.id, line.at);
    this.calls.set(delivery.id, replyMessage(line, delivery, call.timestamp));
  }

  private settle(line: Line, { id, failed }: Result) {
    const at = this.commands.get(id);
    if (typeof at !== "number") return;
    this.commands.set(id, "settled");
    if (failed) return;
    const reply = this.calls.get(id) ?? deliveredReply(this.path, { id, at });
    if (reply) line.events.push(reply);
  }

  finish(last: Line | undefined) {
    if (!last) return;
    // Older plain rollouts have no output. Match the transcript reader at turn end.
    for (const [id, at] of this.commands) {
      if (typeof at === "number") this.settle(last, { kind: "result", id, failed: false });
    }
  }
}

/** An item carries both command and outcome. Prefer it over the direct call in the same
 * read, but do not repeat a reply already settled on an earlier hook. */
function completedCalls(lines: Line[], commands: Map<string, CommandState>): Set<string> {
  const completed = new Set<string>();
  for (const line of lines) {
    if (line.response) continue;
    const id = line.events.find((m) => m.role === "tool")?.tool_call_id;
    if (!id) continue;
    completed.add(id);
    if (commands.get(id) === "settled") {
      line.events = line.events.filter(isAction);
    }
    commands.delete(id);
  }
  return completed;
}

export function addCodexToolMessages(
  lines: Line[],
  source: Source,
  previous?: PendingCodexCommands
): PendingCodexCommands | undefined {
  if (!source.transcriptPath) return previous;
  if (!hasKeptToolInput()) return;
  const replies = new CommandReplies(source.transcriptPath, previous);
  const completed = completedCalls(lines, replies.commands);
  for (const line of lines) {
    const delivery = line.delivery;
    if (delivery && !completed.has(delivery.id)) replies.accept(line, delivery);
  }
  if (source.turnEnd) replies.finish(lines.at(-1));
  else return replies.pending;
}
