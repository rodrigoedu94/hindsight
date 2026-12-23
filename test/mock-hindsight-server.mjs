import { createServer } from 'node:http';

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

export async function startMockHindsightServer(initialMode = 'normal') {
  const sessions = new Map();
  const requests = [];
  let mode = initialMode;
  let failRemaining = 0;
  let failStatus = 500;
  let delayMs = 0;
  const scriptedThoughts = [];

  function getOrCreateSession(bankId, sessionId) {
    const key = `${bankId}::${sessionId}`;
    if (!sessions.has(key)) {
      sessions.set(key, {
        bankId,
        sessionId,
        options: null,
        state: {},
        turns: [],
        turnIds: new Set(),
        turnEnds: 0,
        thoughts: [],
        nextThoughtSeq: 1,
        lastAck: 0,
      });
    }
    return sessions.get(key);
  }

  function maybeInjectScriptedThoughts(session) {
    for (const rule of scriptedThoughts) {
      if (rule.firedSessions.has(`${session.bankId}::${session.sessionId}`)) continue;
      if (rule.sessionId && rule.sessionId !== session.sessionId) continue;
      if (session.turns.length >= rule.minTurns) {
        rule.firedSessions.add(`${session.bankId}::${session.sessionId}`);
        session.thoughts.push({
          seq: session.nextThoughtSeq++,
          number: rule.number ?? session.nextThoughtSeq - 1,
          text: rule.text,
          source: rule.source ?? { document_id: 'conversation:past-1', quote: rule.quote ?? 'Use X' },
        });
      }
    }
  }

  function sendJson(res, status, payload) {
    res.writeHead(status, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(payload));
  }

  function handleGet(res, s) {
    if (!s) return sendJson(res, 404, { detail: 'session not found' });
    return sendJson(res, 200, {
      bank_id: s.bankId,
      session_id: s.sessionId,
      options: s.options,
      state: s.state,
      turn_count: s.turns.length,
      turn_ends: s.turnEnds,
      turns: s.turns,
      thoughts: s.thoughts,
      last_ack: s.lastAck,
    });
  }

  function appendMessages(s, messages) {
    for (const msg of Array.isArray(messages) ? messages : []) {
      if (!msg?.id || s.turnIds.has(msg.id)) continue;
      s.turnIds.add(msg.id);
      s.turns.push({ seq: s.turns.length + 1, ...msg });
    }
  }

  function applySessionUpdates(s, body) {
    if (body?.session) s.options = { ...(s.options ?? {}), ...body.session };
    if (body?.state) s.state = { ...s.state, ...body.state };
    appendMessages(s, body?.messages);
    if (body?.turn_end === true) s.turnEnds++;
  }

  function handlePost(res, bankId, sessionId, body) {
    const s = getOrCreateSession(bankId, sessionId);
    applySessionUpdates(s, body);
    const acked = typeof body?.acked_thought === 'number' ? body.acked_thought : 0;
    if (acked > s.lastAck) s.lastAck = acked;
    maybeInjectScriptedThoughts(s);
    return sendJson(res, 200, { thoughts: s.thoughts.filter((t) => t.seq > acked), checking: false });
  }

  function handleSessionRoute({ method, res, bankId, sessionId, body }) {
    const key = `${bankId}::${sessionId}`;
    if (method === 'DELETE') {
      sessions.delete(key);
      return sendJson(res, 200, { deleted: true });
    }
    if (method === 'GET') return handleGet(res, sessions.get(key));
    if (method === 'POST') return handlePost(res, bankId, sessionId, body);
    return sendJson(res, 405, { detail: 'method not allowed' });
  }

  function checkFaultInjection(res) {
    if (mode === 'unsupported') {
      sendJson(res, 404, { detail: 'sessions disabled' });
      return true;
    }
    if (failRemaining > 0) {
      failRemaining--;
      sendJson(res, failStatus, { detail: 'simulated error' });
      return true;
    }
    if (mode === 'fail') {
      sendJson(res, failStatus, { detail: 'simulated outage' });
      return true;
    }
    return false;
  }

  const server = createServer(async (req, res) => {
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');
    const rawBody = await readBody(req);
    const body = rawBody ? JSON.parse(rawBody) : undefined;
    requests.push({ method: req.method, path: url.pathname, body, ts: Date.now() });
    if (delayMs > 0) await new Promise((r) => setTimeout(r, delayMs));
    const match = /^\/v1\/default\/banks\/([^/]+)\/sessions\/([^/]+)$/.exec(url.pathname);
    if (!match) return sendJson(res, 404, { detail: 'not found' });
    if (checkFaultInjection(res)) return;
    return handleSessionRoute({
      method: req.method,
      res,
      bankId: decodeURIComponent(match[1]),
      sessionId: decodeURIComponent(match[2]),
      body,
    });
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  const url = `http://127.0.0.1:${addr.port}`;

  return {
    url,
    requests,
    sessions,
    setMode(next) {
      mode = next;
    },
    failNext(count, status = 500) {
      failRemaining = count;
      failStatus = status;
    },
    setDelay(ms) {
      delayMs = ms;
    },
    addThoughtRule(rule) {
      scriptedThoughts.push({ ...rule, firedSessions: new Set() });
    },
    getSessionData(bankId, sessionId) {
      return sessions.get(`${bankId}::${sessionId}`) ?? null;
    },
    close() {
      return new Promise((resolve) => server.close(resolve));
    },
  };
}
