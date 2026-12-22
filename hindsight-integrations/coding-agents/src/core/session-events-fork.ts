import { queuedPrompt, unwrapChannel } from "./transcript";
import {
  commandText,
  fallbackUserText,
  isPrivateMessage,
  mcpToolName,
  parseArgs,
} from "./transcript-codex";
import { keptToolText, stripInjectedMemory } from "./transcript-util";
import { commandFailed, mcpFailed, responseCallId, responseResult } from "./session-codex-tools";
import type { ModelCall, SessionMessage } from "./session-events";

type RecordData = Record<string, unknown>;
type UnsignedMessage = Omit<SessionMessage, "id">;

interface ClaudePrompt {
  channel: boolean;
  queued: string;
}

interface ClaudeMeta {
  base: string;
  timestamp?: string;
  call?: ModelCall;
}

export interface EventDeps {
  resultCap: number;
  cap: (s: string, n: number) => string;
  compactInput: (input: unknown) => RecordData;
  textOf: (content: unknown) => string;
  toolCall: (callId: string, name: string, input: RecordData) => UnsignedMessage;
  claudeModelCall: (msg: RecordData | undefined) => ModelCall | undefined;
}

function claudePrompt(line: RecordData): ClaudePrompt | undefined {
  if (line.isSidechain === true || line.isCompactSummary === true) return;
  const channel =
    line.type === "user" && (line.origin as { kind?: string } | undefined)?.kind === "channel";
  const queued = queuedPrompt(line);
  if (queued) return { channel: false, queued };
  if (line.isMeta === true && !channel) return;
  return { channel, queued };
}

function textBlock(block: RecordData): block is { type: "text"; text: string } {
  return block.type === "text" && typeof block.text === "string" && !!block.text.trim();
}

function spokenMessage(
  role: "user" | "assistant",
  text: string,
  unwrap: boolean
): UnsignedMessage | undefined {
  const kept = stripInjectedMemory(unwrap ? unwrapChannel(text) : text);
  return kept.trim() ? { role, content: kept } : undefined;
}

function compact(message: UnsignedMessage | undefined): UnsignedMessage[] {
  return message ? [message] : [];
}

function mapBlocks(
  content: unknown,
  convert: (block: RecordData) => UnsignedMessage | undefined
): UnsignedMessage[] {
  if (!Array.isArray(content)) return [];
  return (content as RecordData[]).flatMap((block) => compact(convert(block)));
}

function claudeAssistantBlock(block: RecordData, deps: EventDeps): UnsignedMessage | undefined {
  if (textBlock(block)) return spokenMessage("assistant", block.text, false);
  if (block.type !== "tool_use") return;
  const id = String(block.id ?? "");
  const name = String(block.name ?? "");
  return deps.toolCall(id, name, deps.compactInput(block.input));
}

function claudeToolResult(block: RecordData, deps: EventDeps): UnsignedMessage {
  return {
    role: "tool",
    tool_call_id: String(block.tool_use_id ?? ""),
    content: deps.cap(deps.textOf(block.content), deps.resultCap),
    ...(block.is_error === true ? { is_error: true } : {}),
  };
}

function claudeUserBlock(
  block: RecordData,
  unwrap: boolean,
  deps: EventDeps
): UnsignedMessage | undefined {
  if (textBlock(block)) return spokenMessage("user", block.text, unwrap);
  if (block.type === "tool_result") return claudeToolResult(block, deps);
}

function claudeUserMessages(
  content: unknown,
  unwrap: boolean,
  deps: EventDeps
): UnsignedMessage[] {
  const leading =
    typeof content === "string" && content.trim()
      ? compact(spokenMessage("user", content, unwrap))
      : [];
  return [...leading, ...mapBlocks(content, (block) => claudeUserBlock(block, unwrap, deps))];
}

function claudeUnsignedMessages(
  line: RecordData,
  prompt: ClaudePrompt,
  content: unknown,
  deps: EventDeps
): UnsignedMessage[] {
  if (prompt.queued) return compact(spokenMessage("user", prompt.queued, false));
  if (line.type === "assistant") {
    return mapBlocks(content, (block) => claudeAssistantBlock(block, deps));
  }
  if (line.type === "user") return claudeUserMessages(content, prompt.channel, deps);
  return [];
}

function stampClaudeMessages(messages: UnsignedMessage[], meta: ClaudeMeta): SessionMessage[] {
  return messages.map((message, index) => ({
    id: `${meta.base}:${index}`,
    ...message,
    ...(meta.timestamp ? { timestamp: meta.timestamp } : {}),
    ...(meta.call && message.role === "assistant" ? { model_call: meta.call } : {}),
  }));
}

function claudeMeta(
  line: RecordData,
  offset: number,
  msg: RecordData | undefined,
  deps: EventDeps
): ClaudeMeta {
  return {
    base: typeof line.uuid === "string" && line.uuid ? line.uuid : `o${offset}`,
    timestamp: typeof line.timestamp === "string" && line.timestamp ? line.timestamp : undefined,
    call: line.type === "assistant" ? deps.claudeModelCall(msg) : undefined,
  };
}

/** Claude Code: user prompts, assistant text and tool calls, tool results, plus channel/queued turns. */
export function claudeEventsFrom(
  line: RecordData,
  offset: number,
  deps: EventDeps
): SessionMessage[] {
  const prompt = claudePrompt(line);
  if (!prompt) return [];
  const msg = line.message as { content?: unknown; usage?: unknown } | undefined;
  const content = msg && typeof msg === "object" ? msg.content : undefined;
  const meta = claudeMeta(line, offset, msg as RecordData | undefined, deps);
  return stampClaudeMessages(claudeUnsignedMessages(line, prompt, content, deps), meta);
}

function codexMessage(
  item: RecordData,
  id: string,
  role: unknown,
  deps: EventDeps
): SessionMessage[] {
  if (role !== "user" && role !== "assistant") return [];
  if (isPrivateMessage(item)) return [];
  const text = item.role === "user" ? fallbackUserText(item) : deps.textOf(item.content);
  const content = stripInjectedMemory(text);
  return content.trim() ? [{ id, role, content }] : [];
}

function codexCall(payload: RecordData, offset: number, deps: EventDeps): SessionMessage[] {
  const { type, name } = payload;
  if (type !== "function_call" && type !== "custom_tool_call") return [];
  if (typeof name !== "string" || !name) return [];
  const callId = responseCallId(payload, offset);
  const rawArgs = type === "function_call" ? payload.arguments : payload.input;
  const args = deps.compactInput(parseArgs(rawArgs));
  const action =
    name === "exec_command"
      ? deps.toolCall(callId, "Bash", { command: commandText(args.cmd ?? args.command) })
      : deps.toolCall(callId, name, args);
  return [{ id: `o${offset}:0`, ...action }];
}

function codexResponse(payload: RecordData, offset: number, deps: EventDeps): SessionMessage[] {
  const result = responseResult(payload);
  if (result) {
    return [
      {
        id: `o${offset}:0`,
        role: "tool",
        tool_call_id: responseCallId(payload, offset),
        content: deps.cap(result.text, deps.resultCap),
        is_error: result.failed,
      },
    ];
  }
  if (payload.type === "message") return codexMessage(payload, `o${offset}:0`, payload.role, deps);
  return codexCall(payload, offset, deps);
}

function completedMcpTool(item: RecordData, deps: EventDeps) {
  const name = mcpToolName(item);
  if (!name) return;
  const input = parseArgs(item.arguments);
  const result = item.result as { content?: unknown } | undefined;
  const failed = mcpFailed(item, result);
  return {
    name,
    input: deps.compactInput(input),
    output: deps.textOf(result?.content),
    failed,
    reply: failed ? "" : keptToolText(name, input),
  };
}

function completedTool(item: RecordData, deps: EventDeps) {
  switch (item.type) {
    case "McpToolCall":
      return completedMcpTool(item, deps);
    case "CommandExecution": {
      const command = commandText(item.cmd ?? item.command);
      const failed = commandFailed(item);
      return {
        name: "Bash",
        input: { command },
        output: item.aggregated_output ?? item.stdout,
        failed,
        reply: failed ? "" : keptToolText("exec_command", { command: command.trim() }),
      };
    }
    case "FileChange": {
      const files = Object.keys((item.changes ?? {}) as RecordData);
      return {
        name: "Edit",
        input: { file_path: files.join(", ") },
        output: item.stdout,
        failed: item.status === "failed",
        reply: "",
      };
    }
  }
}

function codexToolItem(item: RecordData, offset: number, deps: EventDeps): SessionMessage[] {
  const tool = completedTool(item, deps);
  if (!tool) return [];
  const callId = String(item.call_id ?? item.id ?? `o${offset}`);
  const base = `${callId}@${offset}`;
  const msg = (index: number, body: UnsignedMessage): SessionMessage => ({
    id: `${base}:${index}`,
    ...body,
  });
  const events = [
    msg(0, deps.toolCall(callId, tool.name, tool.input)),
    msg(1, {
      role: "tool",
      tool_call_id: callId,
      content: deps.cap(String(tool.output ?? ""), deps.resultCap),
      ...(tool.failed ? { is_error: true } : {}),
    }),
  ];
  // The server drops tool output on save. Prose must survive even when actions are off.
  if (tool.reply) events.push(msg(2, { role: "assistant", content: tool.reply }));
  return events;
}

function codexItems(line: RecordData, offset: number, deps: EventDeps): SessionMessage[] {
  const payload = (line.payload ?? {}) as RecordData;
  if (line.type === "response_item") return codexResponse(payload, offset, deps);
  if (line.type !== "event_msg" || payload.type !== "item_completed") return [];
  const item = (payload.item ?? {}) as RecordData;
  if (item.type === "UserMessage" || item.type === "AgentMessage") {
    const id = String(item.id ?? `o${offset}`);
    const role = item.type === "UserMessage" ? "user" : "assistant";
    return codexMessage(item, `${id}@${offset}:0`, role, deps);
  }
  return codexToolItem(item, offset, deps);
}

/** The rollout time belongs to every message produced by the item, including tool output. */
export function codexEventsFrom(
  line: RecordData,
  offset: number,
  deps: EventDeps
): SessionMessage[] {
  const messages = codexItems(line, offset, deps);
  const { timestamp } = line;
  if (typeof timestamp !== "string" || !Number.isFinite(Date.parse(timestamp))) return messages;
  return messages.map((message) => ({ ...message, timestamp }));
}
