import { spawn, spawnSync } from 'node:child_process';
import { resolveSessionConfig } from './config.mjs';
import { createHindsightClient } from './http-client.mjs';
import {
  isOpenedSession,
  isUnsupportedSession,
  retrying,
  syncSession,
  takeThoughtsForDelivery,
} from './session-engine.mjs';
import {
  appendTiming,
  enqueueEvent,
  loadSessionState,
  readDeliveryState,
  readJsonSafe,
  readPendingThoughts,
  readQueuedEvents,
  removeQueuedEvents,
  resolveStateRoot,
  saveSessionState,
  sessionDirFor,
  withThoughtsLock,
} from './state-store.mjs';
import { buildInjectionText } from './thoughts.mjs';
import { join } from 'node:path';

const STOP_SYNC_TIMEOUT_MS = 8000;
const STOP_RETRY_WINDOW_MS = 15 * 60_000;

export function delegateToCommand(cmd, rawStdin, timeoutSec = 25) {
  if (!cmd) return { status: 0, stdout: '{}' };
  const res = spawnSync(cmd, {
    input: rawStdin,
    shell: true,
    timeout: timeoutSec * 1000,
    encoding: 'utf8',
    windowsHide: true,
    stdio: ['pipe', 'pipe', 'ignore'],
  });
  const status = typeof res.status === 'number' ? res.status : 1;
  if (res.error || status !== 0) {
    return { status, error: res.error?.message, stdout: '{}' };
  }
  return { status: 0, stdout: (res.stdout ?? '').trim() || '{}' };
}

function buildWorkerArgs(dir, opts = {}, extra = []) {
  const args = [dir, ...extra];
  if (opts.configPath) args.push('--config', opts.configPath);
  if (opts.stateRoot) args.push('--state-dir', opts.stateRoot);
  return args;
}

export function defaultSpawnWorker(cliPath, args) {
  try {
    const child = spawn(process.execPath, [cliPath, 'worker', ...args], {
      detached: true,
      stdio: 'ignore',
      windowsHide: true,
      env: process.env,
    });
    child.on('error', () => {});
    child.unref();
  } catch {
    return;
  }
}

function recordTiming(dir, eventName, startNs, extra = {}) {
  const durationMs = Number(process.hrtime.bigint() - startNs) / 1_000_000;
  appendTiming(dir, {
    ts: new Date().toISOString(),
    event: eventName,
    ms: Math.round(durationMs * 100) / 100,
    ...extra,
  });
}

function writeSessionMeta(dir, meta) {
  enqueueEvent(dir, { kind: 'meta', ...meta });
}

function isBankMismatch(dir, bankId) {
  const savedBank = loadSessionState(dir).bank;
  return Boolean(savedBank && bankId) && savedBank !== bankId;
}

function buildInjectedOutput(adapter, dir, cwd, bankId) {
  if (isBankMismatch(dir, bankId)) return { output: {}, deliveredSeqs: [] };
  const delivery = readDeliveryState(dir);
  const pending = readPendingThoughts(dir);
  if (delivery.declarationDelivered && pending.length === 0) {
    return { output: {}, deliveredSeqs: [] };
  }
  const locked = withThoughtsLock(dir, 500, () => takeThoughtsForDelivery(dir));
  if (!locked.locked) return { output: {}, deliveredSeqs: [] };
  const { thoughts, declarationNeeded } = locked.value;
  const text = buildInjectionText({ declarationNeeded, thoughts, cwd });
  if (!text) return { output: {}, deliveredSeqs: [] };
  return {
    output: adapter.emitInject(text),
    deliveredSeqs: thoughts.map((t) => t.seq),
  };
}

function markSessionFallbackToOfficial(dir, bankId) {
  const state = loadSessionState(dir);
  state.unsupported = true;
  if (bankId) state.bank = bankId;
  saveSessionState(dir, state);
  removeQueuedEvents(readQueuedEvents(dir));
}

function handleForegroundSyncEvent({ adapter, parsed, eventName, rawEvent, resolved, dir, cliPath, opts, spawnWorker, startNs }) {
  const workerArgs = buildWorkerArgs(dir, opts);
  if (eventName === 'PostToolUse') {
    enqueueEvent(dir, {
      kind: 'tool',
      ts: new Date().toISOString(),
      toolCall: rawEvent.toolCall,
      stepIdx: rawEvent.stepIdx,
      result: rawEvent.result,
      error: rawEvent.error,
      transcriptPath: parsed.transcriptPath,
      cwd: parsed.cwd,
    });
    spawnWorker(cliPath, workerArgs);
    recordTiming(dir, eventName, startNs, { tool: rawEvent.toolCall?.name });
    return {};
  }

  writeSessionMeta(dir, {
    sessionId: parsed.sessionId,
    transcriptPath: parsed.transcriptPath,
    cwd: parsed.cwd,
    eventName,
  });

  if (eventName === 'SessionStart') {
    spawnWorker(cliPath, workerArgs);
    recordTiming(dir, eventName, startNs);
    return {};
  }

  if (resolved.thoughtsEnabled) {
    const injected = buildInjectedOutput(adapter, dir, parsed.cwd, resolved.bankId);
    spawnWorker(cliPath, workerArgs);
    recordTiming(dir, eventName, startNs, {
      invocationNum: rawEvent.invocationNum,
      delivered: injected.deliveredSeqs,
    });
    return injected.output;
  }

  const officialCmd = adapter.resolveOfficialCommand('PreInvocation');
  const delegated = delegateToCommand(officialCmd, JSON.stringify(rawEvent));
  spawnWorker(cliPath, workerArgs);
  recordTiming(dir, eventName, startNs, {
    delegated: Boolean(officialCmd),
    ...(delegated.status !== 0 ? { delegateStatus: delegated.status, delegateError: delegated.error } : {}),
  });
  try {
    return JSON.parse(delegated.stdout);
  } catch {
    return {};
  }
}

function queueStopRetry({ parsed, dir, cliPath, opts, spawnWorker, startNs, fallback }) {
  enqueueEvent(dir, {
    kind: 'meta',
    sessionId: parsed.sessionId,
    transcriptPath: parsed.transcriptPath,
    cwd: parsed.cwd,
    turnEnd: true,
  });
  spawnWorker(cliPath, buildWorkerArgs(dir, opts, ['--retry', '--turn-end']));
  recordTiming(dir, 'Stop', startNs, { fallback });
  return {};
}

async function handleStopEvent({ adapter, parsed, rawEvent, resolved, dir, cliPath, opts, spawnWorker, fetchImpl, startNs }) {
  const officialStop = adapter.resolveOfficialCommand('Stop');
  if (isUnsupportedSession(dir, resolved.bankId)) {
    const delegated = delegateToCommand(officialStop, JSON.stringify(rawEvent));
    recordTiming(dir, 'Stop', startNs, {
      fallback: 'cached_unsupported',
      ...(delegated.status !== 0 ? { delegateStatus: delegated.status } : {}),
    });
    try {
      return JSON.parse(delegated.stdout);
    } catch {
      return {};
    }
  }

  const client = createHindsightClient(resolved.cfg, resolved.bankId, { fetchImpl });
  const wasOpened = isOpenedSession(dir);
  try {
    const res = await syncSession({
      dir,
      sessionId: parsed.sessionId,
      bankId: resolved.bankId,
      cwd: parsed.cwd,
      harness: adapter.name,
      cfg: resolved.cfg,
      thoughts: resolved.thoughtsEnabled,
      client,
      transcriptPath: parsed.transcriptPath,
      parseTranscriptLine: adapter.parseTranscriptLine,
      formatToolEvent: adapter.formatToolEvent,
      turnEnd: true,
      timeoutMs: STOP_SYNC_TIMEOUT_MS,
    });
    if (res.locked === false) {
      return queueStopRetry({ parsed, dir, cliPath, opts, spawnWorker, startNs, fallback: 'lock_timeout_retry' });
    }
    if (res.unsupported) {
      const delegated = delegateToCommand(officialStop, JSON.stringify(rawEvent));
      recordTiming(dir, 'Stop', startNs, {
        fallback: 'server_404',
        ...(delegated.status !== 0 ? { delegateStatus: delegated.status } : {}),
      });
      try {
        return JSON.parse(delegated.stdout);
      } catch {
        return {};
      }
    }
    recordTiming(dir, 'Stop', startNs, { sentCount: res.sentCount, fallback: null });
    return {};
  } catch {
    if (!wasOpened && !isOpenedSession(dir)) {
      markSessionFallbackToOfficial(dir, resolved.bankId);
      const delegated = delegateToCommand(officialStop, JSON.stringify(rawEvent));
      recordTiming(dir, 'Stop', startNs, {
        fallback: 'offline_before_open',
        ...(delegated.status !== 0 ? { delegateStatus: delegated.status } : {}),
      });
      try {
        return JSON.parse(delegated.stdout);
      } catch {
        return {};
      }
    }
    return queueStopRetry({ parsed, dir, cliPath, opts, spawnWorker, startNs, fallback: 'queued_retry' });
  }
}

function parseRawEvent(rawStdin) {
  try {
    const parsed = JSON.parse(rawStdin || '{}');
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

function delegateJson(cmd, rawStdin) {
  const delegated = delegateToCommand(cmd, rawStdin);
  try {
    return JSON.parse(delegated.stdout);
  } catch {
    return {};
  }
}

function delegateNonSessionEvent(adapter, eventName, rawStdin) {
  const canDelegate = eventName === 'PreInvocation' || eventName === 'Stop';
  return canDelegate ? delegateJson(adapter.resolveOfficialCommand(eventName), rawStdin) : {};
}

function handleUnsupportedCachedEvent(ctx) {
  if (ctx.eventName !== 'PreInvocation') return {};
  const out = delegateJson(ctx.adapter.resolveOfficialCommand('PreInvocation'), ctx.rawStdin);
  recordTiming(ctx.dir, ctx.eventName, ctx.startNs, { fallback: 'cached_unsupported' });
  return out;
}

function routeActiveEvent(ctx) {
  if (ctx.eventName === 'Stop') return handleStopEvent(ctx);
  if (isUnsupportedSession(ctx.dir, ctx.resolved.bankId)) return handleUnsupportedCachedEvent(ctx);
  return handleForegroundSyncEvent(ctx);
}

export async function dispatchHook({
  adapter,
  eventName,
  rawStdin,
  cliPath,
  opts = {},
  spawnWorker = defaultSpawnWorker,
}) {
  const startNs = process.hrtime.bigint();
  if (process.env.HINDSIGHT_DISABLE_HOOKS === '1') return {};
  const rawEvent = parseRawEvent(rawStdin);
  if (!rawEvent) return {};
  const parsed = adapter.parseEvent(rawEvent);
  if (!parsed.sessionId || adapter.isSubagent(rawEvent)) return {};

  const resolved = resolveSessionConfig({
    cwd: parsed.cwd,
    harness: adapter.name,
    configPath: opts.configPath,
    env: opts.env,
    checkGit: opts.checkGit,
  });
  if (!resolved.active) return {};
  if (!resolved.useSessions) return delegateNonSessionEvent(adapter, eventName, rawStdin);

  const dir = sessionDirFor(resolveStateRoot(opts), parsed.sessionId);
  return routeActiveEvent({
    adapter,
    parsed,
    eventName,
    rawEvent,
    rawStdin,
    resolved,
    dir,
    cliPath,
    opts,
    spawnWorker,
    fetchImpl: opts.fetchImpl,
    startNs,
  });
}

async function resolveWorkerMeta(dir, turnEnd) {
  const saved = readJsonSafe(join(dir, 'meta.json'), {});
  const { readQueuedEvents, writeJsonAtomic } = await import('./state-store.mjs');
  const meta = {
    sessionId: saved.sessionId,
    transcriptPath: saved.transcriptPath,
    cwd: saved.cwd,
    queuedTurnEnd: turnEnd,
  };
  for (const entry of readQueuedEvents(dir)) {
    const d = entry.data;
    if (!d) continue;
    if (d.sessionId) meta.sessionId = d.sessionId;
    if (d.transcriptPath) meta.transcriptPath = d.transcriptPath;
    if (d.cwd) meta.cwd = d.cwd;
    if (d.turnEnd) meta.queuedTurnEnd = true;
  }
  if (meta.sessionId && meta.cwd) {
    writeJsonAtomic(join(dir, 'meta.json'), {
      sessionId: meta.sessionId,
      transcriptPath: meta.transcriptPath,
      cwd: meta.cwd,
    });
  }
  return meta;
}

export async function runWorker({ adapter, dir, retry = false, turnEnd = false, opts = {} }) {
  const meta = await resolveWorkerMeta(dir, turnEnd);
  if (!meta.sessionId || !meta.cwd) return { ok: false, reason: 'missing_metadata' };

  const resolved = resolveSessionConfig({
    cwd: meta.cwd,
    harness: adapter.name,
    configPath: opts.configPath,
    env: opts.env,
    checkGit: opts.checkGit,
  });
  if (!resolved.useSessions) return { ok: false, reason: 'sessions_disabled' };

  const client = createHindsightClient(resolved.cfg, resolved.bankId, { fetchImpl: opts.fetchImpl });
  const runOnce = async () => {
    const res = await syncSession({
      dir,
      sessionId: meta.sessionId,
      bankId: resolved.bankId,
      cwd: meta.cwd,
      harness: adapter.name,
      cfg: resolved.cfg,
      thoughts: resolved.thoughtsEnabled,
      client,
      transcriptPath: meta.transcriptPath,
      parseTranscriptLine: adapter.parseTranscriptLine,
      formatToolEvent: adapter.formatToolEvent,
      turnEnd: meta.queuedTurnEnd,
      timeoutMs: opts.timeoutMs ?? 10_000,
    });
    if (retry && res.locked === false) {
      throw new Error('session_lock_timeout');
    }
    return res;
  };

  const res = retry
    ? await retrying(runOnce, Date.now() + (opts.retryWindowMs ?? STOP_RETRY_WINDOW_MS), opts.retryIntervalMs ?? 15_000)
    : await runOnce();
  return { ok: true, result: res };
}
