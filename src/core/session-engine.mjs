import { createHash } from 'node:crypto';
import { closeSync, existsSync, openSync, readFileSync, readSync, statSync } from 'node:fs';
import { buildConversationOptions, collectChangedFiles } from './bank.mjs';
import {
  drainPendingThoughts,
  loadSessionState,
  readDeliveryState,
  readQueuedEvents,
  removeQueuedEvents,
  saveDeliveryState,
  saveSessionState,
  stashPendingThoughts,
  withSessionLockAsync,
  withThoughtsLock,
} from './state-store.mjs';
import { THOUGHT_QUERY } from './thoughts.mjs';

const LOCK_WAIT_MS = 5000;
const BATCH_SIZE = 200;
const PREFIX_SAMPLE_BYTES = 512;
const SEEN_IDS_CAP = 500;
const DEFAULT_RETRY_EVERY_MS = 15_000;
const READ_CHUNK_BYTES = 64 * 1024;
const MAX_LINE_BYTES = 4 * 1024 * 1024;

export function sha1Hex(text) {
  return createHash('sha1').update(String(text)).digest('hex');
}

function readPrefixHash(filePath, byteLen) {
  if (byteLen <= 0) return '';
  const sampleLen = Math.min(byteLen, PREFIX_SAMPLE_BYTES);
  const fd = openSync(filePath, 'r');
  try {
    const buf = Buffer.alloc(sampleLen);
    const bytesRead = readSync(fd, buf, 0, sampleLen, 0);
    return createHash('sha1').update(buf.subarray(0, bytesRead)).digest('hex');
  } finally {
    closeSync(fd);
  }
}

function flushCompletedLine(scan, piece, endPos) {
  const combined = scan.carry.length ? Buffer.concat([scan.carry, piece]) : piece;
  if (!scan.skipping && combined.length <= MAX_LINE_BYTES) {
    const lineText = combined.toString('utf8').replace(/\r$/, '');
    if (lineText) scan.lines.push(lineText);
  }
  scan.carry = Buffer.alloc(0);
  scan.skipping = false;
  scan.nextOffset = endPos;
}

function appendTrailingFragment(scan, tail) {
  if (!scan.skipping && scan.carry.length + tail.length <= MAX_LINE_BYTES) {
    scan.carry = Buffer.concat([scan.carry, tail]);
    return;
  }
  scan.skipping = true;
  scan.carry = Buffer.alloc(0);
}

function consumeChunk(scan, slice, basePos) {
  let start = 0;
  for (;;) {
    const nl = slice.indexOf(0x0a, start);
    if (nl < 0) return appendTrailingFragment(scan, slice.subarray(start));
    flushCompletedLine(scan, slice.subarray(start, nl), basePos + nl + 1);
    start = nl + 1;
  }
}

function readDeltaLines(filePath, offset) {
  const size = statSync(filePath).size;
  if (size <= offset) return { lines: [], nextOffset: offset };
  const fd = openSync(filePath, 'r');
  const scan = { lines: [], nextOffset: offset, carry: Buffer.alloc(0), skipping: false };
  try {
    const chunk = Buffer.alloc(READ_CHUNK_BYTES);
    for (let pos = offset; pos < size; ) {
      const bytesRead = readSync(fd, chunk, 0, Math.min(READ_CHUNK_BYTES, size - pos), pos);
      if (bytesRead <= 0) break;
      consumeChunk(scan, chunk.subarray(0, bytesRead), pos);
      pos += bytesRead;
    }
    return { lines: scan.lines, nextOffset: scan.nextOffset };
  } finally {
    closeSync(fd);
  }
}

function recordStep(stepMap, msgs, step) {
  if (!stepMap || typeof step !== 'number') return;
  for (const msg of msgs) stepMap.set(msg, step);
}

function parseJsonObject(raw) {
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

function extractMessagesFromLines(lines, reader) {
  const messages = [];
  const ctx = { transcriptPath: reader.transcriptPath, lineIndex: 0, offset: reader.startOffset };
  for (let i = 0; i < lines.length; i++) {
    const parsed = parseJsonObject(lines[i]);
    if (!parsed) continue;
    ctx.lineIndex = i;
    const extracted = reader.parseTranscriptLine(parsed, ctx);
    if (!Array.isArray(extracted)) continue;
    recordStep(reader.stepMap, extracted, parsed.step_index);
    messages.push(...extracted);
  }
  return messages;
}

export function readTranscriptDelta({ transcriptPath, state, parseTranscriptLine, stepMap }) {
  if (!transcriptPath || !existsSync(transcriptPath)) {
    return { messages: [], offset: state.offset, prefixHash: state.prefixHash, reset: false };
  }
  const size = statSync(transcriptPath).size;
  const currentPrefix = readPrefixHash(transcriptPath, size);
  const reset =
    size < state.offset ||
    (state.offset > 0 && state.prefixHash !== '' && currentPrefix !== state.prefixHash);
  const startOffset = reset ? 0 : state.offset;
  const { lines, nextOffset } = readDeltaLines(transcriptPath, startOffset);
  const reader = { parseTranscriptLine, transcriptPath, startOffset, stepMap };
  const messages = extractMessagesFromLines(lines, reader);
  return { messages, offset: nextOffset, prefixHash: currentPrefix, reset };
}

function collectEntryMessages(entry, formatToolEvent, stepMap) {
  if (entry.data?.kind !== 'tool' || !formatToolEvent) return [];
  const formatted = formatToolEvent(entry.data);
  recordStep(stepMap, formatted, entry.data.stepIdx);
  return formatted;
}

function collectToolMessagesFromQueue(queuedEntries, formatToolEvent, stepMap) {
  const messages = [];
  for (const entry of queuedEntries) {
    messages.push(...collectEntryMessages(entry, formatToolEvent, stepMap));
  }
  return messages;
}

function annotateStream(messages, stepMap, baseOrder, fallbackAnchor) {
  let anchor = fallbackAnchor;
  return messages.map((msg, i) => {
    const step = stepMap.get(msg);
    if (typeof step === 'number') anchor = step;
    return { msg, anchor, order: baseOrder + i };
  });
}

function mergeInChronologicalOrder(transcriptMessages, toolMessages, stepMap) {
  const items = [
    ...annotateStream(transcriptMessages, stepMap, 0, -Infinity),
    ...annotateStream(toolMessages, stepMap, transcriptMessages.length, Infinity),
  ];
  items.sort((a, b) => (a.anchor !== b.anchor ? (a.anchor < b.anchor ? -1 : 1) : a.order - b.order));
  return items.map((item) => item.msg);
}

function dedupeMessages(messages, seenList, reset) {
  const seen = new Set(reset ? [] : seenList);
  const out = [];
  for (const msg of messages) {
    if (!msg || !msg.id) continue;
    if (seen.has(msg.id)) continue;
    seen.add(msg.id);
    out.push(msg);
  }
  const mergedSeen = [...seen].slice(-SEEN_IDS_CAP);
  return { messages: out, seenIds: mergedSeen };
}

function filterToolMessages(messages, sendTools) {
  if (sendTools) return messages;
  return messages.filter((m) => m.role !== 'tool' && !(m.tool_calls && m.tool_calls.length > 0));
}

function buildFilesState(messages, state, cwd, filesFn) {
  if (!messages.some((m) => m.tool_calls && m.tool_calls.length > 0)) {
    return { filesState: undefined, nextHash: state.filesHash };
  }
  const files = (filesFn ?? collectChangedFiles)(cwd);
  const nextHash = sha1Hex(JSON.stringify(files));
  if (nextHash === state.filesHash) {
    return { filesState: undefined, nextHash: state.filesHash };
  }
  return { filesState: { files }, nextHash };
}

function isFreshThought(thought, ackedSeq) {
  return Boolean(thought) && typeof thought.seq === 'number' && thought.seq > ackedSeq;
}

function buildStatePatch(last, opened, filesState) {
  const includeFiles = last && Boolean(filesState);
  if (!includeFiles && opened) return undefined;
  return {
    ...(includeFiles ? filesState : {}),
    ...(!opened ? { thought_query: THOUGHT_QUERY } : {}),
  };
}

function buildAppendPayload({ batch, last, opened, filesState, turnEnd, ackedSeq, options }) {
  const payload = {
    messages: batch,
    acked_thought: ackedSeq,
  };
  const statePatch = buildStatePatch(last, opened, filesState);
  if (statePatch) payload.state = statePatch;
  if (last && turnEnd) payload.turn_end = true;
  if (!opened) payload.session = options;
  return payload;
}

function collectNewThoughts(thoughts, ackedSeq, target) {
  for (const t of thoughts) {
    if (isFreshThought(t, ackedSeq)) target.push(t);
  }
}

function makeBatchPayload({ toSend, i, state, filesState, turnEnd, options }) {
  return buildAppendPayload({
    batch: toSend.slice(i, i + BATCH_SIZE),
    last: i + BATCH_SIZE >= toSend.length,
    opened: state.opened,
    filesState,
    turnEnd,
    ackedSeq: state.ackedSeq,
    options,
  });
}

async function sendBatches({ client, sessionId, toSend, state, filesState, turnEnd, options, timeoutMs, onOpened }) {
  const returnedThoughts = [];
  let checking = false;
  for (let i = 0; i === 0 || i < toSend.length; i += BATCH_SIZE) {
    const payload = makeBatchPayload({ toSend, i, state, filesState, turnEnd, options });
    const res = await client.appendSession(sessionId, payload, timeoutMs);
    if (!res.supported) return { unsupported: true, returnedThoughts: [], checking: false };
    if (!state.opened) {
      state.opened = true;
      onOpened?.();
    }
    checking = res.checking === true;
    collectNewThoughts(res.thoughts, state.ackedSeq, returnedThoughts);
  }
  return { unsupported: false, returnedThoughts, checking };
}

export async function retrying(fn, retryUntilMs, intervalMs = DEFAULT_RETRY_EVERY_MS) {
  for (;;) {
    try {
      return await fn();
    } catch (err) {
      if (Date.now() + intervalMs > retryUntilMs) throw err;
      await new Promise((r) => setTimeout(r, intervalMs));
    }
  }
}

function latestAck(dir, stateAck) {
  return Math.max(stateAck, readDeliveryState(dir).ackedSeq);
}

function resetStateForBankChange(dir, state, bankId) {
  const locked = withThoughtsLock(dir, 500, () => {
    drainPendingThoughts(dir, Number.MAX_SAFE_INTEGER);
    saveDeliveryState(dir, { ackedSeq: 0, declarationDelivered: false });
  });
  if (!locked.locked) {
    throw new Error('Failed to acquire thoughts.lock while switching bank');
  }
  state.opened = false;
  state.offset = 0;
  state.prefixHash = '';
  state.seenIds = [];
  state.ackedSeq = 0;
  state.filesHash = '';
  state.unsupported = false;
  state.declarationDelivered = false;
  state.bank = bankId;
}

function stashFreshThoughts(dir, returnedThoughts, stateAck) {
  const locked = withThoughtsLock(dir, 500, () => {
    const effectiveAck = latestAck(dir, stateAck);
    if (returnedThoughts.length > 0) {
      stashPendingThoughts(dir, returnedThoughts, effectiveAck);
    }
    return effectiveAck;
  });
  if (!locked.locked && returnedThoughts.length > 0) {
    throw new Error('Failed to acquire thoughts.lock to persist returned thoughts');
  }
  return locked.locked ? locked.value : latestAck(dir, stateAck);
}

function reconcileBankSwitch(dir, state, bankId) {
  if (!bankId) return;
  if (state.bank && state.bank !== bankId) {
    resetStateForBankChange(dir, state, bankId);
    return;
  }
  state.bank = bankId;
}

export async function syncSession(args) {
  const {
    dir,
    sessionId,
    bankId,
    cwd,
    harness,
    cfg,
    thoughts,
    client,
    transcriptPath,
    parseTranscriptLine,
    formatToolEvent,
    turnEnd = false,
    timeoutMs = 10_000,
    filesFn,
  } = args;

  const lockResult = await withSessionLockAsync(dir, LOCK_WAIT_MS, async () => {
    const state = loadSessionState(dir);
    reconcileBankSwitch(dir, state, bankId);
    if (state.unsupported) {
      return { unsupported: true, opened: state.opened, thoughts: [], checking: false, sentCount: 0 };
    }

    state.ackedSeq = latestAck(dir, state.ackedSeq);
    const queued = readQueuedEvents(dir);
    const stepMap = new WeakMap();
    const delta = readTranscriptDelta({ transcriptPath, state, parseTranscriptLine, stepMap });
    const toolMessages = collectToolMessagesFromQueue(queued, formatToolEvent, stepMap);
    const combined = mergeInChronologicalOrder(delta.messages, toolMessages, stepMap);
    const deduped = dedupeMessages(combined, state.seenIds, delta.reset);
    const sendTools = cfg.retainActions || thoughts;
    const toSend = filterToolMessages(deduped.messages, sendTools);
    const { filesState, nextHash } = buildFilesState(deduped.messages, state, cwd, filesFn);

    const options = buildConversationOptions({
      cfg,
      harness,
      sessionId,
      bankId,
      cwd,
      thoughts,
    });

    const sent = await sendBatches({
      client,
      sessionId,
      toSend,
      state,
      filesState,
      turnEnd,
      options,
      timeoutMs,
      onOpened: () => saveSessionState(dir, state),
    });
    if (sent.unsupported) {
      state.unsupported = true;
      saveSessionState(dir, state);
      removeQueuedEvents(queued);
      return { unsupported: true, opened: state.opened, thoughts: [], checking: false, sentCount: 0 };
    }
    const { returnedThoughts, checking } = sent;

    state.offset = delta.offset;
    state.prefixHash = delta.prefixHash;
    state.filesHash = nextHash;
    state.seenIds = deduped.seenIds;
    saveSessionState(dir, state);
    state.ackedSeq = stashFreshThoughts(dir, returnedThoughts, state.ackedSeq);
    saveSessionState(dir, state);
    removeQueuedEvents(queued);
    return {
      unsupported: false,
      opened: state.opened,
      thoughts: returnedThoughts,
      checking,
      sentCount: toSend.length,
    };
  });

  if (!lockResult.locked) {
    return { unsupported: false, locked: false, thoughts: [], checking: false, sentCount: 0 };
  }
  return { locked: true, ...lockResult.value };
}

export function takeThoughtsForDelivery(dir) {
  const delivery = readDeliveryState(dir);
  const drained = drainPendingThoughts(dir, delivery.ackedSeq);
  const declarationNeeded = !delivery.declarationDelivered;
  if (drained.length > 0 || declarationNeeded) {
    if (drained.length > 0) {
      delivery.ackedSeq = Math.max(delivery.ackedSeq, ...drained.map((t) => t.seq));
    }
    delivery.declarationDelivered = true;
    saveDeliveryState(dir, delivery);
  }
  return { thoughts: drained, declarationNeeded, ackedSeq: delivery.ackedSeq };
}

export function isUnsupportedSession(dir, bankId) {
  const state = loadSessionState(dir);
  if (state.unsupported !== true) return false;
  return bankId ? state.bank === bankId : true;
}

export function isOpenedSession(dir) {
  return loadSessionState(dir).opened === true;
}

export function readTranscriptFileSafe(transcriptPath) {
  try {
    return existsSync(transcriptPath) ? readFileSync(transcriptPath, 'utf8') : '';
  } catch {
    return '';
  }
}
