import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAntigravityAdapter } from '../src/adapters/antigravity.mjs';
import { dispatchHook } from '../src/core/dispatcher.mjs';
import { startMockHindsightServer } from './mock-hindsight-server.mjs';

function makeStubScript(dir, name, logFile, outputObj) {
  const script = join(dir, name);
  const code = [
    "import { appendFileSync, readFileSync } from 'node:fs';",
    'const raw = readFileSync(0, "utf8");',
    `appendFileSync(${JSON.stringify(logFile)}, raw + "\\n");`,
    `process.stdout.write(${JSON.stringify(JSON.stringify(outputObj))});`,
  ].join('\n');
  writeFileSync(script, code);
  return `node ${script.replace(/\\/g, '/')}`;
}

function setupFixture() {
  const root = mkdtempSync(join(tmpdir(), 'hindsight-agy-coexist-'));
  const preLog = join(root, 'official-pre.log');
  const stopLog = join(root, 'official-stop.log');
  const configPath = join(root, 'coding-agent.json');
  const stateDir = join(root, 'state');
  const transcriptPath = join(root, 'transcript_full.jsonl');
  writeFileSync(transcriptPath, `${JSON.stringify({ step_index: 0, type: 'USER_INPUT', content: '<USER_REQUEST>Hello</USER_REQUEST>' })}\n`);
  const preCmd = makeStubScript(root, 'stub-pre.mjs', preLog, { injectSteps: [{ systemMessage: { systemMessage: 'OFFICIAL_RECALL' } }] });
  const stopCmd = makeStubScript(root, 'stub-stop.mjs', stopLog, {});
  const adapter = createAntigravityAdapter({
    adapterHome: root,
    officialCommands: { PreInvocation: preCmd, Stop: stopCmd },
  });
  return {
    root,
    preLog,
    stopLog,
    configPath,
    stateDir,
    transcriptPath,
    adapter,
    cleanup: () => rmSync(root, { recursive: true, force: true }),
  };
}

async function runStopAgainstMode({ mode, sessionId, extraCfg = {} }) {
  const server = await startMockHindsightServer(mode);
  const f = setupFixture();
  try {
    writeFileSync(f.configPath, JSON.stringify({ apiUrl: server.url, optInOnly: false, sessionsApi: true, autoInject: 'thoughts', ...extraCfg }));
    const out = await dispatchHook({
      adapter: f.adapter,
      eventName: 'Stop',
      rawStdin: JSON.stringify({ conversationId: sessionId, workspacePaths: [join(f.root, 'proj')], transcriptPath: f.transcriptPath }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: f.configPath, stateRoot: f.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    return {
      out,
      officialStopCalled: existsSync(f.stopLog),
      officialStopLog: existsSync(f.stopLog) ? readFileSync(f.stopLog, 'utf8') : '',
      sessionData: server.getSessionData('coding-agent::proj', sessionId),
    };
  } finally {
    f.cleanup();
    await server.close();
  }
}

test('active adapter session never calls official Stop hook', async () => {
  const res = await runStopAgainstMode({ mode: 'normal', sessionId: 's-active' });
  assert.deepEqual(res.out, {});
  assert.equal(res.officialStopCalled, false);
  assert.equal(res.sessionData.turnEnds, 1);
  assert.equal(res.sessionData.options.thoughts, true);
});

test('excluded bank (sessionsApi: false) delegates PreInvocation and Stop to official hooks', async () => {
  const server = await startMockHindsightServer();
  const f = setupFixture();
  try {
    const excludedDir = join(f.root, 'excluded');
    writeFileSync(
      f.configPath,
      JSON.stringify({
        apiUrl: server.url,
        optInOnly: false,
        sessionsApi: true,
        autoInject: 'thoughts',
        mapPathToBank: { [excludedDir]: 'excluded-bank' },
        banks: { 'excluded-bank': { sessionsApi: false, autoInject: 'recall' } },
      })
    );
    const preOut = await dispatchHook({
      adapter: f.adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({ conversationId: 's-dir', workspacePaths: [excludedDir], transcriptPath: f.transcriptPath, invocationNum: 0 }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: f.configPath, stateRoot: f.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    assert.equal(preOut.injectSteps[0].systemMessage.systemMessage, 'OFFICIAL_RECALL');
    await dispatchHook({
      adapter: f.adapter,
      eventName: 'Stop',
      rawStdin: JSON.stringify({ conversationId: 's-dir', workspacePaths: [excludedDir], transcriptPath: f.transcriptPath }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: f.configPath, stateRoot: f.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    assert.equal(existsSync(f.preLog), true);
    assert.equal(existsSync(f.stopLog), true);
    assert.equal(server.requests.length, 0);
  } finally {
    f.cleanup();
    await server.close();
  }
});

test('server returning 404 delegates Stop to official stop hook', async () => {
  const res = await runStopAgainstMode({ mode: 'unsupported', sessionId: 's-404' });
  assert.equal(res.officialStopCalled, true);
  assert.ok(res.officialStopLog.includes('s-404'));
});

test('server offline from start delegates Stop to official stop hook', async () => {
  const f = setupFixture();
  try {
    writeFileSync(f.configPath, JSON.stringify({ apiUrl: 'http://127.0.0.1:1', optInOnly: false, sessionsApi: true, autoInject: 'thoughts' }));
    const out = await dispatchHook({
      adapter: f.adapter,
      eventName: 'Stop',
      rawStdin: JSON.stringify({ conversationId: 's-offline', workspacePaths: [join(f.root, 'proj')], transcriptPath: f.transcriptPath }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: f.configPath, stateRoot: f.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    assert.deepEqual(out, {});
    assert.equal(existsSync(f.stopLog), true);
    const { isUnsupportedSession } = await import('../src/core/session-engine.mjs');
    const { sessionDirFor } = await import('../src/core/state-store.mjs');
    assert.equal(isUnsupportedSession(sessionDirFor(f.stateDir, 's-offline')), true);
  } finally {
    f.cleanup();
  }
});

test('Stop queues retry worker when session.lock times out', async () => {
  const server = await startMockHindsightServer();
  const f = setupFixture();
  try {
    writeFileSync(f.configPath, JSON.stringify({ apiUrl: server.url, optInOnly: false, sessionsApi: true, autoInject: 'thoughts' }));
    const { sessionDirFor } = await import('../src/core/state-store.mjs');
    const { mkdirSync } = await import('node:fs');
    const dir = sessionDirFor(f.stateDir, 's-locked');
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'session.lock'), 'held-by-other');
    const spawned = [];
    const out = await dispatchHook({
      adapter: f.adapter,
      eventName: 'Stop',
      rawStdin: JSON.stringify({ conversationId: 's-locked', workspacePaths: [join(f.root, 'proj')], transcriptPath: f.transcriptPath }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: f.configPath, stateRoot: f.stateDir, checkGit: () => true },
      spawnWorker: (_cli, args) => spawned.push(args),
    });
    assert.deepEqual(out, {});
    assert.equal(existsSync(f.stopLog), false);
    assert.ok(spawned.some((args) => args.includes('--retry') && args.includes('--turn-end')));
  } finally {
    f.cleanup();
    await server.close();
  }
});

test('cached unsupported status is scoped to resolved bank and clears on bank switch', async () => {
  const server = await startMockHindsightServer();
  const f = setupFixture();
  try {
    writeFileSync(
      f.configPath,
      JSON.stringify({ apiUrl: server.url, bankIdTemplate: 'new-bank', optInOnly: false, sessionsApi: true, autoInject: 'thoughts' }),
    );
    const { loadSessionState, saveSessionState, sessionDirFor } = await import('../src/core/state-store.mjs');
    const dir = sessionDirFor(f.stateDir, 's-bank-switch');
    saveSessionState(dir, {
      offset: 0,
      prefixHash: '',
      ackedSeq: 0,
      filesHash: '',
      opened: false,
      unsupported: true,
      declarationDelivered: false,
      seenIds: [],
      bank: 'old-bank',
    });

    const spawned = [];
    await dispatchHook({
      adapter: f.adapter,
      eventName: 'SessionStart',
      rawStdin: JSON.stringify({ conversationId: 's-bank-switch', workspacePaths: [join(f.root, 'proj')], transcriptPath: f.transcriptPath }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: f.configPath, stateRoot: f.stateDir, checkGit: () => true },
      spawnWorker: (_cli, args) => spawned.push(args),
    });
    assert.equal(spawned.length, 1);

    await dispatchHook({
      adapter: f.adapter,
      eventName: 'Stop',
      rawStdin: JSON.stringify({ conversationId: 's-bank-switch', workspacePaths: [join(f.root, 'proj')], transcriptPath: f.transcriptPath }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: f.configPath, stateRoot: f.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    assert.equal(existsSync(f.stopLog), false);
    const state = loadSessionState(dir);
    assert.equal(state.bank, 'new-bank');
    assert.equal(state.unsupported, false);
    assert.equal(state.opened, true);
  } finally {
    f.cleanup();
    await server.close();
  }
});

test('offline-before-open persists bank and missing bank is rechecked on resolved bank', async () => {
  const f = setupFixture();
  try {
    writeFileSync(f.configPath, JSON.stringify({ apiUrl: 'http://127.0.0.1:1', bankIdTemplate: 'old-bank', optInOnly: false, sessionsApi: true, autoInject: 'thoughts' }));
    const { loadSessionState, saveSessionState, sessionDirFor } = await import('../src/core/state-store.mjs');
    const { isUnsupportedSession } = await import('../src/core/session-engine.mjs');
    await dispatchHook({
      adapter: f.adapter,
      eventName: 'Stop',
      rawStdin: JSON.stringify({ conversationId: 's-offline-bank', workspacePaths: [join(f.root, 'proj')], transcriptPath: f.transcriptPath }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: f.configPath, stateRoot: f.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    const offlineDir = sessionDirFor(f.stateDir, 's-offline-bank');
    assert.equal(loadSessionState(offlineDir).bank, 'old-bank');
    assert.equal(isUnsupportedSession(offlineDir, 'old-bank'), true);
    assert.equal(isUnsupportedSession(offlineDir, 'new-bank'), false);

    const legacyDir = sessionDirFor(f.stateDir, 's-legacy-nobank');
    saveSessionState(legacyDir, { offset: 0, prefixHash: '', ackedSeq: 0, filesHash: '', opened: false, unsupported: true, declarationDelivered: false, seenIds: [] });
    assert.equal(isUnsupportedSession(legacyDir), true);
    assert.equal(isUnsupportedSession(legacyDir, 'new-bank'), false);
  } finally {
    f.cleanup();
  }
});
