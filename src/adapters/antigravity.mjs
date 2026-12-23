import { copyFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { readJsonSafe, readJsonStrict, writeJsonAtomic } from '../core/state-store.mjs';

export const DEFAULT_HOOKS_PATH = join(homedir(), '.gemini', 'config', 'hooks.json');
export const DEFAULT_ADAPTER_HOME = join(homedir(), '.hindsight', 'agy-adapter');
export const ADAPTER_HOOK_KEY = 'hindsight-agy-adapter';
export const OFFICIAL_HOOK_KEY = 'coding-agents';

const MESSAGE_CAP = 50_000;
const RESULT_CAP = 8_000;
const INPUT_VALUE_CAP = 2_000;

function cap(text, max) {
  const s = typeof text === 'string' ? text : String(text ?? '');
  return s.length > max ? s.slice(0, max) : s;
}

export function stripInjectedBlocks(text) {
  if (typeof text !== 'string') return '';
  return text
    .replace(/<hindsight_memory>[\s\S]*?<\/hindsight_memory>/gi, '')
    .replace(/<hindsight_page_refresh>[\s\S]*?<\/hindsight_page_refresh>/gi, '')
    .replace(/<hindsight_knowledge_refresh>[\s\S]*?<\/hindsight_knowledge_refresh>/gi, '')
    .replace(/<SYSTEM_MESSAGE>[\s\S]*?<\/SYSTEM_MESSAGE>/gi, '')
    .trim();
}

export function unwrapUserRequest(text) {
  if (typeof text !== 'string') return '';
  const match = /<USER_REQUEST>([\s\S]*?)<\/USER_REQUEST>/.exec(text);
  const body = match
    ? match[1]
    : text.replace(/<ADDITIONAL_METADATA>[\s\S]*?<\/ADDITIONAL_METADATA>/g, '');
  return stripInjectedBlocks(body).trim();
}

function compactArgs(args) {
  if (!args || typeof args !== 'object') return {};
  const out = {};
  for (const [k, v] of Object.entries(args)) {
    out[k] = typeof v === 'string' ? cap(v, INPUT_VALUE_CAP) : v;
  }
  return out;
}

function quoteScriptPath(filePath) {
  const normalized = filePath.replace(/\\/g, '/');
  if (!/[\s"'&|<>^()]/.test(normalized)) return normalized;
  return `"${normalized.replace(/"/g, '\\"')}"`;
}

function getFullTranscriptMap(transcriptPath, ctx) {
  if (!transcriptPath || transcriptPath.endsWith('transcript_full.jsonl')) return null;
  if (ctx.fullTranscriptMap) return ctx.fullTranscriptMap;
  const fullPath = join(dirname(transcriptPath), 'transcript_full.jsonl');
  const map = new Map();
  if (existsSync(fullPath)) {
    try {
      for (const line of readFileSync(fullPath, 'utf8').split(/\r?\n/)) {
        if (!line) continue;
        const parsed = JSON.parse(line);
        if (typeof parsed.step_index === 'number') map.set(parsed.step_index, parsed);
      }
    } catch {
      ctx.fullTranscriptMap = map;
      return map;
    }
  }
  ctx.fullTranscriptMap = map;
  return map;
}

function resolveLineContent(line, ctx = {}) {
  const truncated = Array.isArray(line.truncated_fields)
    ? line.truncated_fields.includes('content')
    : false;
  if (truncated) {
    const full = getFullTranscriptMap(ctx.transcriptPath, ctx)?.get(line.step_index);
    if (full && typeof full.content === 'string') return full.content;
  }
  return typeof line.content === 'string' ? line.content : '';
}

function extractModelCall(line) {
  if (typeof line.input_tokens !== 'number' && typeof line.output_tokens !== 'number') {
    return undefined;
  }
  return {
    ...(typeof line.model === 'string' ? { model: line.model } : {}),
    input_tokens: typeof line.input_tokens === 'number' ? line.input_tokens : 0,
    output_tokens: typeof line.output_tokens === 'number' ? line.output_tokens : 0,
    cache_read_tokens: typeof line.cache_read_tokens === 'number' ? line.cache_read_tokens : 0,
  };
}

const USER_TYPES = new Set(['USER_INPUT', 'user']);
const ASSISTANT_TYPES = new Set(['PLANNER_RESPONSE', 'assistant', 'model']);

function withTimestamp(msg, timestamp) {
  return timestamp ? { ...msg, timestamp } : msg;
}

export function parseAntigravityTranscriptLine(line, ctx = {}) {
  const type = line.type ?? line.role;
  const stepId =
    typeof line.step_index === 'number' ? `s${line.step_index}` : `o${ctx.offset ?? 0}_${ctx.lineIndex ?? 0}`;
  const timestamp = typeof line.created_at === 'string' ? line.created_at : undefined;

  if (USER_TYPES.has(type)) {
    const clean = unwrapUserRequest(resolveLineContent(line, ctx));
    return clean ? [withTimestamp({ id: `${stepId}:u`, role: 'user', content: cap(clean, MESSAGE_CAP) }, timestamp)] : [];
  }
  if (!ASSISTANT_TYPES.has(type)) return [];

  const clean = stripInjectedBlocks(resolveLineContent(line, ctx));
  if (!clean) return [];
  const modelCall = extractModelCall(line);
  const msg = { id: `${stepId}:a`, role: 'assistant', content: cap(clean, MESSAGE_CAP) };
  if (modelCall) msg.model_call = modelCall;
  return [withTimestamp(msg, timestamp)];
}

function buildToolResultMessage(ev, callId, ts) {
  const failed = typeof ev.error === 'string' && ev.error.trim().length > 0;
  const rawContent = failed ? ev.error : typeof ev.result === 'string' ? ev.result : '';
  const msg = { id: `tr:${callId}`, role: 'tool', tool_call_id: callId, content: cap(rawContent, RESULT_CAP) };
  if (failed) msg.is_error = true;
  return withTimestamp(msg, ts);
}

export function formatAntigravityToolEvent(ev) {
  const call = ev?.toolCall;
  if (!call?.name) return [];
  const callId = String(call.id || `step_${ev.stepIdx ?? 0}_${call.name}`);
  const ts = typeof ev.ts === 'string' ? ev.ts : undefined;
  const callMsg = {
    id: `tc:${callId}`,
    role: 'assistant',
    tool_calls: [
      { id: callId, type: 'function', function: { name: String(call.name), arguments: JSON.stringify(compactArgs(call.args)) } },
    ],
  };
  return [withTimestamp(callMsg, ts), buildToolResultMessage(ev, callId, ts)];
}

function buildOfficialCommandFallback(eventName) {
  const distDir = join(homedir(), '.hindsight', 'coding-agents', 'dist');
  if (eventName === 'PreInvocation') return `node ${quoteScriptPath(join(distDir, 'antigravity-hook.js'))}`;
  if (eventName === 'Stop') return `node ${quoteScriptPath(join(distDir, 'antigravity-stop-hook.js'))}`;
  return null;
}

export function createAntigravityAdapter(opts = {}) {
  const adapterHome = opts.adapterHome ?? DEFAULT_ADAPTER_HOME;
  const manifestPath = join(adapterHome, 'install-manifest.json');

  return {
    name: 'antigravity-cli',
    parseEvent(ev) {
      const workspacePath = Array.isArray(ev.workspacePaths) ? ev.workspacePaths[0] : undefined;
      return {
        sessionId: typeof ev.conversationId === 'string' ? ev.conversationId : undefined,
        rootSessionId: typeof ev.rootConversationId === 'string' ? ev.rootConversationId : undefined,
        cwd: workspacePath || (typeof ev.cwd === 'string' ? ev.cwd : ''),
        transcriptPath: typeof ev.transcriptPath === 'string' ? ev.transcriptPath : undefined,
      };
    },
    isSubagent(ev) {
      return (
        typeof ev.rootConversationId === 'string' &&
        typeof ev.conversationId === 'string' &&
        ev.rootConversationId !== ev.conversationId
      );
    },
    parseTranscriptLine: parseAntigravityTranscriptLine,
    formatToolEvent: formatAntigravityToolEvent,
    emitInject(text) {
      return {
        injectSteps: [{ systemMessage: { systemMessage: text } }],
      };
    },
    resolveOfficialCommand(eventName) {
      if (opts.officialCommands?.[eventName]) return opts.officialCommands[eventName];
      const manifest = readJsonSafe(manifestPath, null);
      const saved = manifest?.officialCommands?.[eventName];
      if (typeof saved === 'string' && saved) return saved;
      return buildOfficialCommandFallback(eventName);
    },
  };
}

function extractOfficialCommands(entry) {
  if (!entry || typeof entry !== 'object') return {};
  const out = {};
  const pre = entry.PreInvocation?.[0]?.command;
  const stop = entry.Stop?.[0]?.command;
  if (typeof pre === 'string') out.PreInvocation = pre;
  if (typeof stop === 'string') out.Stop = stop;
  return out;
}

export function buildAdapterHookEntry(cliPath) {
  const quoted = quoteScriptPath(cliPath);
  const cmd = (ev) => `node ${quoted} hook ${ev}`;
  return {
    SessionStart: [{ type: 'command', command: cmd('SessionStart'), timeout: 10 }],
    PreInvocation: [{ type: 'command', command: cmd('PreInvocation'), timeout: 30 }],
    PostToolUse: [
      {
        matcher: '',
        hooks: [{ type: 'command', command: cmd('PostToolUse'), timeout: 10 }],
      },
    ],
    Stop: [{ type: 'command', command: cmd('Stop'), timeout: 30 }],
  };
}

function backupHooksFile(hooksPath, adapterHome) {
  if (!existsSync(hooksPath)) return null;
  const backupsDir = join(adapterHome, 'backups');
  mkdirSync(backupsDir, { recursive: true });
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  const backupPath = join(backupsDir, `hooks-${stamp}.json`);
  copyFileSync(hooksPath, backupPath);
  return backupPath;
}

function readHooksStrictOrThrow(hooksPath, adapterHome) {
  if (!existsSync(hooksPath)) return { current: {}, backupPath: null };
  const backupPath = backupHooksFile(hooksPath, adapterHome);
  const current = readJsonStrict(hooksPath);
  return { current: current ?? {}, backupPath };
}

export function installHooks({
  hooksPath = DEFAULT_HOOKS_PATH,
  adapterHome = DEFAULT_ADAPTER_HOME,
  cliPath,
} = {}) {
  const manifestPath = join(adapterHome, 'install-manifest.json');
  const { current, backupPath } = readHooksStrictOrThrow(hooksPath, adapterHome);
  const existingManifest = readJsonSafe(manifestPath, null);

  const officialPresent = Object.prototype.hasOwnProperty.call(current, OFFICIAL_HOOK_KEY);
  const freshCommands = officialPresent ? extractOfficialCommands(current[OFFICIAL_HOOK_KEY]) : {};
  const manifest = existingManifest
    ? {
        ...existingManifest,
        officialCommands: {
          ...(existingManifest.officialCommands || {}),
          ...freshCommands,
        },
      }
    : {
        installedAt: new Date().toISOString(),
        hooksPath,
        backupPath,
        hadOfficialEntry: officialPresent,
        officialOriginalEnabled: officialPresent ? current[OFFICIAL_HOOK_KEY]?.enabled : undefined,
        officialCommands: freshCommands,
      };

  if (officialPresent) {
    current[OFFICIAL_HOOK_KEY] = {
      ...current[OFFICIAL_HOOK_KEY],
      enabled: false,
    };
  }

  current[ADAPTER_HOOK_KEY] = buildAdapterHookEntry(cliPath);
  writeJsonAtomic(hooksPath, current);
  writeJsonAtomic(manifestPath, {
    ...manifest,
    updatedAt: new Date().toISOString(),
    enabled: true,
    cliPath,
  });

  return { installed: true, hooksPath, backupPath, manifestPath };
}

function restoreOfficialEntry(entry, originalEnabled) {
  if (originalEnabled === undefined) {
    const { enabled: _e, ...rest } = entry;
    return rest;
  }
  return { ...entry, enabled: originalEnabled };
}

function hasKey(obj, key) {
  return Object.prototype.hasOwnProperty.call(obj, key);
}

function computeOfficialState(entry, enabled, manifest) {
  return enabled
    ? { ...entry, enabled: false }
    : restoreOfficialEntry(entry, manifest?.officialOriginalEnabled);
}

function listThirdPartyHooks(current) {
  return Object.keys(current).filter((k) => k !== ADAPTER_HOOK_KEY && k !== OFFICIAL_HOOK_KEY);
}

function isEnabledFlag(entry) {
  return entry ? entry.enabled !== false : false;
}

export function setHooksEnabled({
  hooksPath = DEFAULT_HOOKS_PATH,
  adapterHome = DEFAULT_ADAPTER_HOME,
  enabled,
}) {
  const manifestPath = join(adapterHome, 'install-manifest.json');
  const { current } = readHooksStrictOrThrow(hooksPath, adapterHome);
  const manifest = readJsonSafe(manifestPath, null);
  if (hasKey(current, ADAPTER_HOOK_KEY)) {
    current[ADAPTER_HOOK_KEY] = { ...current[ADAPTER_HOOK_KEY], enabled };
  }
  if (hasKey(current, OFFICIAL_HOOK_KEY)) {
    current[OFFICIAL_HOOK_KEY] = computeOfficialState(current[OFFICIAL_HOOK_KEY], enabled, manifest);
  }
  writeJsonAtomic(hooksPath, current);
  if (manifest) writeJsonAtomic(manifestPath, { ...manifest, enabled, updatedAt: new Date().toISOString() });
  return { enabled, hooksPath };
}

export function uninstallHooks({
  hooksPath = DEFAULT_HOOKS_PATH,
  adapterHome = DEFAULT_ADAPTER_HOME,
} = {}) {
  const manifestPath = join(adapterHome, 'install-manifest.json');
  const { current, backupPath } = readHooksStrictOrThrow(hooksPath, adapterHome);
  const manifest = readJsonSafe(manifestPath, null);

  delete current[ADAPTER_HOOK_KEY];
  if (manifest?.hadOfficialEntry && hasKey(current, OFFICIAL_HOOK_KEY)) {
    current[OFFICIAL_HOOK_KEY] = restoreOfficialEntry(current[OFFICIAL_HOOK_KEY], manifest.officialOriginalEnabled);
  }

  writeJsonAtomic(hooksPath, current);
  return { uninstalled: true, hooksPath, backupPath, restoredOfficial: Boolean(manifest?.hadOfficialEntry) };
}

export function getHooksStatus({
  hooksPath = DEFAULT_HOOKS_PATH,
  adapterHome = DEFAULT_ADAPTER_HOME,
} = {}) {
  const current = readJsonSafe(hooksPath, {});
  const manifest = readJsonSafe(join(adapterHome, 'install-manifest.json'), null);
  const adapterEntry = current[ADAPTER_HOOK_KEY];
  const officialEntry = current[OFFICIAL_HOOK_KEY];
  const adapterEnabled = isEnabledFlag(adapterEntry);
  const officialEnabled = isEnabledFlag(officialEntry);
  return {
    hooksPath,
    adapterInstalled: Boolean(adapterEntry),
    adapterEnabled,
    officialInstalled: Boolean(officialEntry),
    officialEnabled,
    conflictBothEnabled: adapterEnabled && officialEnabled,
    thirdPartyHooks: listThirdPartyHooks(current),
    manifest,
  };
}
