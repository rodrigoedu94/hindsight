import { randomBytes } from 'node:crypto';
import {
  appendFileSync,
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';

export const DEFAULT_STATE_ROOT = join(homedir(), '.hindsight', 'agy-adapter', 'sessions');
const STALE_LOCK_MS = 60_000;

export function safeSessionKey(sessionId) {
  return String(sessionId || 'unknown').replace(/[^\w-]/g, '_');
}

export function resolveStateRoot(opts = {}) {
  return opts.stateRoot ?? process.env.HINDSIGHT_AGY_ADAPTER_STATE_DIR ?? DEFAULT_STATE_ROOT;
}

export function sessionDirFor(stateRoot, sessionId) {
  return join(stateRoot, safeSessionKey(sessionId));
}

export function emptySessionState() {
  return {
    offset: 0,
    prefixHash: '',
    ackedSeq: 0,
    filesHash: '',
    opened: false,
    bank: undefined,
    unsupported: false,
    declarationDelivered: false,
    seenIds: [],
  };
}

export function writeJsonAtomic(filePath, data) {
  mkdirSync(dirname(filePath), { recursive: true });
  const tmp = `${filePath}.tmp.${process.pid}.${randomBytes(4).toString('hex')}`;
  writeFileSync(tmp, `${JSON.stringify(data, null, 2)}\n`, 'utf8');
  renameSync(tmp, filePath);
}

export function readJsonSafe(filePath, fallback) {
  try {
    if (!existsSync(filePath)) return fallback;
    return JSON.parse(readFileSync(filePath, 'utf8'));
  } catch {
    return fallback;
  }
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

export function readJsonStrict(filePath) {
  if (!existsSync(filePath)) return null;
  const parsed = JSON.parse(readFileSync(filePath, 'utf8'));
  if (!isPlainObject(parsed)) {
    throw new Error(`Expected JSON object in ${filePath}`);
  }
  return parsed;
}

export function loadSessionState(dir) {
  const saved = readJsonSafe(join(dir, 'state.json'), null);
  return { ...emptySessionState(), ...(isPlainObject(saved) ? saved : {}) };
}

export function saveSessionState(dir, state) {
  writeJsonAtomic(join(dir, 'state.json'), state);
}

function toDeliveryObject(saved) {
  return {
    ackedSeq: typeof saved.ackedSeq === 'number' ? saved.ackedSeq : 0,
    declarationDelivered: saved.declarationDelivered === true,
  };
}

export function readDeliveryState(dir) {
  const deliveryFile = join(dir, 'delivery.json');
  const saved = existsSync(deliveryFile) ? readJsonSafe(deliveryFile, null) : null;
  return toDeliveryObject(isPlainObject(saved) ? saved : loadSessionState(dir));
}

export function saveDeliveryState(dir, delivery) {
  writeJsonAtomic(join(dir, 'delivery.json'), {
    ackedSeq: typeof delivery.ackedSeq === 'number' ? delivery.ackedSeq : 0,
    declarationDelivered: delivery.declarationDelivered === true,
  });
}

export function readPendingThoughts(dir) {
  const list = readJsonSafe(join(dir, 'pending-thoughts.json'), []);
  return Array.isArray(list) ? list : [];
}

function isThoughtAfterAck(thought, ackedSeq) {
  return Boolean(thought) && typeof thought.seq === 'number' && thought.seq > ackedSeq;
}

export function stashPendingThoughts(dir, incoming, ackedSeq) {
  const existing = readPendingThoughts(dir);
  const bySeq = new Map();
  for (const t of [...existing, ...incoming]) {
    if (isThoughtAfterAck(t, ackedSeq)) {
      bySeq.set(t.seq, t);
    }
  }
  const merged = [...bySeq.values()].sort((a, b) => a.seq - b.seq);
  writeJsonAtomic(join(dir, 'pending-thoughts.json'), merged);
  return merged;
}

export function drainPendingThoughts(dir, currentAckedSeq) {
  const file = join(dir, 'pending-thoughts.json');
  const existing = readPendingThoughts(dir).filter(
    (t) => t && typeof t.seq === 'number' && t.seq > currentAckedSeq
  );
  if (existsSync(file)) {
    writeJsonAtomic(file, []);
  }
  existing.sort((a, b) => a.seq - b.seq);
  return existing;
}

export function enqueueEvent(dir, event) {
  const qdir = join(dir, 'queue');
  mkdirSync(qdir, { recursive: true });
  const name = `${Date.now()}-${String(process.hrtime.bigint()).slice(-8)}-${randomBytes(3).toString('hex')}.json`;
  writeJsonAtomic(join(qdir, name), event);
  return name;
}

export function readQueuedEvents(dir) {
  const qdir = join(dir, 'queue');
  if (!existsSync(qdir)) return [];
  const files = readdirSync(qdir)
    .filter((f) => f.endsWith('.json'))
    .sort();
  const events = [];
  for (const file of files) {
    const full = join(qdir, file);
    const data = readJsonSafe(full, null);
    if (data !== null) events.push({ file: full, data });
  }
  return events;
}

export function removeQueuedEvents(entries) {
  for (const entry of entries) {
    try {
      rmSync(entry.file, { force: true });
    } catch {
      continue;
    }
  }
}

export function appendTiming(dir, entry) {
  try {
    mkdirSync(dir, { recursive: true });
    appendFileSync(join(dir, 'timing.jsonl'), `${JSON.stringify(entry)}\n`, 'utf8');
  } catch {
    return;
  }
}

function sleepSync(ms) {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

function tryAcquireLockOnce(lockFile, token) {
  try {
    const fd = openSync(lockFile, 'wx');
    try {
      writeFileSync(fd, token, 'utf8');
    } finally {
      closeSync(fd);
    }
    return 'acquired';
  } catch {
    try {
      if (Date.now() - statSync(lockFile).mtimeMs > STALE_LOCK_MS) {
        rmSync(lockFile, { force: true });
        return 'retry';
      }
    } catch {
      return 'retry';
    }
    return 'wait';
  }
}

function releaseOwnedLock(lockFile, token) {
  try {
    if (readFileSync(lockFile, 'utf8') === token) {
      rmSync(lockFile, { force: true });
    }
  } catch {
    return;
  }
}

function makeLockToken() {
  return `${process.pid}:${randomBytes(6).toString('hex')}`;
}

export function withSessionLock(dir, waitMs, fn, lockName = 'session.lock') {
  mkdirSync(dir, { recursive: true });
  const lockFile = join(dir, lockName);
  const token = makeLockToken();
  const deadline = Date.now() + waitMs;
  for (;;) {
    const attempt = tryAcquireLockOnce(lockFile, token);
    if (attempt === 'acquired') break;
    if (attempt === 'retry') continue;
    if (Date.now() >= deadline) return { locked: false, value: undefined };
    sleepSync(25);
  }
  try {
    return { locked: true, value: fn() };
  } finally {
    releaseOwnedLock(lockFile, token);
  }
}

export function withThoughtsLock(dir, waitMs, fn) {
  return withSessionLock(dir, waitMs, fn, 'thoughts.lock');
}

function startLockHeartbeat(lockFile, token) {
  const timer = setInterval(() => {
    try {
      if (readFileSync(lockFile, 'utf8') === token) {
        const now = new Date();
        utimesSync(lockFile, now, now);
      }
    } catch {
      return;
    }
  }, 20_000);
  if (typeof timer.unref === 'function') timer.unref();
  return timer;
}

export async function withSessionLockAsync(dir, waitMs, fn, lockName = 'session.lock') {
  mkdirSync(dir, { recursive: true });
  const lockFile = join(dir, lockName);
  const token = makeLockToken();
  const deadline = Date.now() + waitMs;
  for (;;) {
    const attempt = tryAcquireLockOnce(lockFile, token);
    if (attempt === 'acquired') break;
    if (attempt === 'retry') continue;
    if (Date.now() >= deadline) return { locked: false, value: undefined };
    await new Promise((r) => setTimeout(r, 40));
  }
  const heartbeat = startLockHeartbeat(lockFile, token);
  try {
    return { locked: true, value: await fn() };
  } finally {
    clearInterval(heartbeat);
    releaseOwnedLock(lockFile, token);
  }
}
