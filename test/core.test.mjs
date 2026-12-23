import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAntigravityAdapter } from '../src/adapters/antigravity.mjs';
import { buildConversationOptions, resolveObservationScopes } from '../src/core/bank.mjs';
import { resolveSessionConfig } from '../src/core/config.mjs';
import { dispatchHook, runWorker } from '../src/core/dispatcher.mjs';
import { sessionDirFor, stashPendingThoughts, saveDeliveryState } from '../src/core/state-store.mjs';
import { startMockHindsightServer } from './mock-hindsight-server.mjs';

function makeTempEnv() {
  const root = mkdtempSync(join(tmpdir(), 'hindsight-agy-core-'));
  const repoDir = join(root, 'repo');
  const stateDir = join(root, 'state');
  const configPath = join(root, 'coding-agent.json');
  const transcriptPath = join(root, 'transcript_full.jsonl');
  writeFileSync(transcriptPath, '');
  return { root, repoDir, stateDir, configPath, transcriptPath, cleanup: () => rmSync(root, { recursive: true, force: true }) };
}

function writeJsonl(path, rows) {
  writeFileSync(path, `${rows.map((r) => JSON.stringify(r)).join('\n')}\n`);
}

function writeConfig(path, url, extra = {}) {
  writeFileSync(
    path,
    JSON.stringify({
      apiUrl: url,
      optInOnly: false,
      sessionsApi: true,
      autoInject: 'thoughts',
      ...extra,
    })
  );
}

test('single delivery of thoughts with acked_thought confirmation', async () => {
  const server = await startMockHindsightServer();
  const env = makeTempEnv();
  try {
    writeConfig(env.configPath, server.url);
    server.addThoughtRule({ minTurns: 1, number: 12, text: 'Use explicit staging.' });

    const adapter = createAntigravityAdapter({ adapterHome: env.root });
    const sessionId = 'sess-single-delivery';
    const dir = sessionDirFor(env.stateDir, sessionId);
    const workers = [];
    const spawnWorker = (_cli, args) => workers.push(args);

    writeJsonl(env.transcriptPath, [
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-23T01:00:00Z', content: '<USER_REQUEST>Commit files</USER_REQUEST>' },
    ]);

    const firstPre = await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({
        conversationId: sessionId,
        workspacePaths: [env.repoDir],
        transcriptPath: env.transcriptPath,
        invocationNum: 0,
      }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker,
    });
    assert.ok(firstPre.injectSteps[0].systemMessage.systemMessage.includes('Hindsight is this project'));

    await runWorker({
      adapter,
      dir,
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
    });

    const secondPre = await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({
        conversationId: sessionId,
        workspacePaths: [env.repoDir],
        transcriptPath: env.transcriptPath,
        invocationNum: 1,
      }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker,
    });
    const deliveredText = secondPre.injectSteps[0].systemMessage.systemMessage;
    assert.ok(deliveredText.includes('Hindsight thought #12: Use explicit staging.'));

    const thirdPre = await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({
        conversationId: sessionId,
        workspacePaths: [env.repoDir],
        transcriptPath: env.transcriptPath,
        invocationNum: 2,
      }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker,
    });
    assert.deepEqual(thirdPre, {});

    await runWorker({
      adapter,
      dir,
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
    });

    const sessionData = server.getSessionData('coding-agent::repo', sessionId);
    assert.equal(sessionData.lastAck, 1);

    const fourthPre = await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({
        conversationId: sessionId,
        workspacePaths: [env.repoDir],
        transcriptPath: env.transcriptPath,
        invocationNum: 3,
      }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker,
    });
    assert.deepEqual(fourthPre, {});
  } finally {
    env.cleanup();
    await server.close();
  }
});

test('recovery after transient server failure via retry worker without duplicates', async () => {
  const server = await startMockHindsightServer();
  const env = makeTempEnv();
  try {
    writeConfig(env.configPath, server.url);
    const adapter = createAntigravityAdapter({ adapterHome: env.root });
    const sessionId = 'sess-retry';
    const dir = sessionDirFor(env.stateDir, sessionId);
    const spawned = [];

    writeJsonl(env.transcriptPath, [
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-23T01:00:00Z', content: '<USER_REQUEST>First</USER_REQUEST>' },
    ]);

    await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({ conversationId: sessionId, workspacePaths: [env.repoDir], transcriptPath: env.transcriptPath, invocationNum: 0 }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker: (_c, a) => spawned.push(a),
    });
    await runWorker({ adapter, dir, opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true } });

    writeJsonl(env.transcriptPath, [
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-23T01:00:00Z', content: '<USER_REQUEST>First</USER_REQUEST>' },
      { step_index: 1, type: 'PLANNER_RESPONSE', created_at: '2026-12-23T01:00:05Z', content: 'Done first.' },
    ]);

    server.failNext(2, 503);

    const stopOut = await dispatchHook({
      adapter,
      eventName: 'Stop',
      rawStdin: JSON.stringify({ conversationId: sessionId, workspacePaths: [env.repoDir], transcriptPath: env.transcriptPath }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker: (_c, a) => spawned.push(a),
    });
    assert.deepEqual(stopOut, {});
    assert.ok(spawned.some((args) => args.includes('--retry') && args.includes('--turn-end')));

    await runWorker({
      adapter,
      dir,
      retry: true,
      turnEnd: true,
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true, retryIntervalMs: 30, retryWindowMs: 2000 },
    });

    const data = server.getSessionData('coding-agent::repo', sessionId);
    assert.equal(data.turnEnds, 1);
    assert.equal(data.turns.length, 2);
  } finally {
    env.cleanup();
    await server.close();
  }
});

test('truncated and rewritten transcript resets offset without duplicate turns', async () => {
  const server = await startMockHindsightServer();
  const env = makeTempEnv();
  try {
    writeConfig(env.configPath, server.url);
    const adapter = createAntigravityAdapter({ adapterHome: env.root });
    const sessionId = 'sess-truncate';
    const dir = sessionDirFor(env.stateDir, sessionId);

    writeJsonl(env.transcriptPath, [
      { step_index: 0, type: 'USER_INPUT', content: '<USER_REQUEST>Turn A</USER_REQUEST>' },
      { step_index: 1, type: 'PLANNER_RESPONSE', content: 'Answer A' },
    ]);

    await runWorker({
      adapter,
      dir,
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
    }).catch(() => {});

    await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({ conversationId: sessionId, workspacePaths: [env.repoDir], transcriptPath: env.transcriptPath, invocationNum: 0 }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    await runWorker({ adapter, dir, opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true } });
    assert.equal(server.getSessionData('coding-agent::repo', sessionId).turns.length, 2);

    writeJsonl(env.transcriptPath, [
      { step_index: 0, type: 'USER_INPUT', content: '<USER_REQUEST>Turn A</USER_REQUEST>' },
    ]);
    await runWorker({ adapter, dir, opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true } });
    assert.equal(server.getSessionData('coding-agent::repo', sessionId).turns.length, 2);

    writeJsonl(env.transcriptPath, [
      { step_index: 0, type: 'USER_INPUT', content: '<USER_REQUEST>Rewritten start</USER_REQUEST>' },
      { step_index: 1, type: 'PLANNER_RESPONSE', content: 'Rewritten reply' },
      { step_index: 2, type: 'USER_INPUT', content: '<USER_REQUEST>Turn B</USER_REQUEST>' },
    ]);
    await runWorker({ adapter, dir, opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true } });
    const data = server.getSessionData('coding-agent::repo', sessionId);
    const ids = data.turns.map((t) => t.id);
    assert.equal(new Set(ids).size, ids.length);
    assert.ok(data.turns.some((t) => t.content === 'Turn B'));
  } finally {
    env.cleanup();
    await server.close();
  }
});

test('two simultaneous conversations stay isolated with no thought leakage', async () => {
  const server = await startMockHindsightServer();
  const env = makeTempEnv();
  try {
    writeConfig(env.configPath, server.url);
    server.addThoughtRule({ sessionId: 'sess-alpha', minTurns: 1, number: 1, text: 'Alpha-only thought.' });
    server.addThoughtRule({ sessionId: 'sess-beta', minTurns: 1, number: 2, text: 'Beta-only thought.' });

    const adapter = createAntigravityAdapter({ adapterHome: env.root });
    const tA = join(env.root, 'a.jsonl');
    const tB = join(env.root, 'b.jsonl');
    writeJsonl(tA, [{ step_index: 0, type: 'USER_INPUT', content: '<USER_REQUEST>Task A</USER_REQUEST>' }]);
    writeJsonl(tB, [{ step_index: 0, type: 'USER_INPUT', content: '<USER_REQUEST>Task B</USER_REQUEST>' }]);

    const dA = sessionDirFor(env.stateDir, 'sess-alpha');
    const dB = sessionDirFor(env.stateDir, 'sess-beta');

    await dispatchHook({
      adapter,
      eventName: 'SessionStart',
      rawStdin: JSON.stringify({ conversationId: 'sess-alpha', workspacePaths: [env.repoDir], transcriptPath: tA }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    await dispatchHook({
      adapter,
      eventName: 'SessionStart',
      rawStdin: JSON.stringify({ conversationId: 'sess-beta', workspacePaths: [env.repoDir], transcriptPath: tB }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });

    await Promise.all([
      runWorker({ adapter, dir: dA, opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true } }),
      runWorker({ adapter, dir: dB, opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true } }),
    ]);

    const outA = await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({ conversationId: 'sess-alpha', workspacePaths: [env.repoDir], transcriptPath: tA, invocationNum: 1 }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    const outB = await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({ conversationId: 'sess-beta', workspacePaths: [env.repoDir], transcriptPath: tB, invocationNum: 1 }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });

    const txtA = outA.injectSteps[0].systemMessage.systemMessage;
    const txtB = outB.injectSteps[0].systemMessage.systemMessage;
    assert.ok(txtA.includes('Alpha-only thought.') && !txtA.includes('Beta-only thought.'));
    assert.ok(txtB.includes('Beta-only thought.') && !txtB.includes('Alpha-only thought.'));
  } finally {
    env.cleanup();
    await server.close();
  }
});

test('config respects optInPaths, mapPathToBank, requireGitRepo, and per-bank exclusion', () => {
  const env = makeTempEnv();
  try {
    writeFileSync(
      env.configPath,
      JSON.stringify({
        apiUrl: 'http://127.0.0.1:8888',
        optInOnly: true,
        optInPaths: ['C:/workspace/app', 'C:/workspace/private'],
        requireGitRepo: true,
        autoInject: 'thoughts',
        mapPathToBank: {
          'C:/workspace/app': 'app-bank',
          'C:/workspace/private': 'private-bank',
        },
        banks: {
          'private-bank': { sessionsApi: false, autoInject: 'recall' },
        },
        paths: {
          'C:/workspace/app/secret': { disabled: true },
        },
      })
    );

    const app = resolveSessionConfig({ cwd: 'C:\\workspace\\app\\tools', configPath: env.configPath, checkGit: () => true });
    assert.equal(app.bankId, 'app-bank');
    assert.equal(app.thoughtsEnabled, true);
    assert.equal(app.useSessions, true);

    const excluded = resolveSessionConfig({ cwd: 'C:\\workspace\\private\\case', configPath: env.configPath, checkGit: () => true });
    assert.equal(excluded.bankId, 'private-bank');
    assert.equal(excluded.useSessions, false);
    assert.equal(excluded.thoughtsEnabled, false);
    assert.equal(excluded.cfg.autoInject, 'recall');

    const outside = resolveSessionConfig({ cwd: 'C:\\other\\proj', configPath: env.configPath, checkGit: () => true });
    assert.equal(outside.active, false);

    const disabledPath = resolveSessionConfig({ cwd: 'C:\\workspace\\app\\secret\\x', configPath: env.configPath, checkGit: () => true });
    assert.equal(disabledPath.active, false);

    const noGit = resolveSessionConfig({ cwd: 'C:\\workspace\\app\\nogit', configPath: env.configPath, checkGit: () => false });
    assert.equal(noGit.active, false);
  } finally {
    env.cleanup();
  }
});

test('PreInvocation delivers stashed thoughts without waiting on session.lock', async () => {
  const server = await startMockHindsightServer();
  const env = makeTempEnv();
  try {
    writeConfig(env.configPath, server.url);
    const adapter = createAntigravityAdapter({ adapterHome: env.root });
    const sessionId = 'sess-lock-free';
    const dir = sessionDirFor(env.stateDir, sessionId);

    saveDeliveryState(dir, { ackedSeq: 0, declarationDelivered: true });
    stashPendingThoughts(dir, [{ seq: 3, number: 9, text: 'Lock-free thought.' }], 0);
    writeFileSync(join(dir, 'session.lock'), '');

    const t0 = Date.now();
    const out = await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({
        conversationId: sessionId,
        workspacePaths: [env.repoDir],
        transcriptPath: env.transcriptPath,
        invocationNum: 2,
      }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    const elapsed = Date.now() - t0;
    assert.ok(elapsed < 450, `expected <450ms without session.lock wait, got ${elapsed}ms`);
    assert.ok(out.injectSteps[0].systemMessage.systemMessage.includes('Lock-free thought.'));

    rmSync(join(dir, 'session.lock'), { force: true });
    writeJsonl(env.transcriptPath, [
      { step_index: 0, type: 'USER_INPUT', content: '<USER_REQUEST>Check ack</USER_REQUEST>' },
    ]);
    await runWorker({
      adapter,
      dir,
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
    });
    const sessionData = server.getSessionData('coding-agent::repo', sessionId);
    assert.equal(sessionData.lastAck, 3);
  } finally {
    env.cleanup();
    await server.close();
  }
});

test('config resolves bankIdTemplate before bank overrides and matches mixed-case Windows paths', () => {
  const env = makeTempEnv();
  try {
    writeFileSync(
      env.configPath,
      JSON.stringify({
        apiUrl: 'http://127.0.0.1:8888',
        optInOnly: true,
        optInPaths: ['C:/workspace/private', 'C:/workspace/work'],
        bankIdTemplate: 'team::{gitProject}',
        mapPathToBank: { 'C:/workspace/private': 'private-bank' },
        banks: {
          'private-bank': { sessionsApi: false, autoInject: 'recall' },
          'team::my-app': { sessionsApi: false, autoInject: 'pages' },
        },
      })
    );

    const mixed = resolveSessionConfig({ cwd: 'c:\\workspace\\private\\case', configPath: env.configPath, checkGit: () => true });
    assert.equal(mixed.bankId, 'private-bank');
    assert.equal(mixed.useSessions, false);

    const templated = resolveSessionConfig({
      cwd: 'C:\\Work\\my-app\\subdir',
      configPath: env.configPath,
      checkGit: () => true,
      probeGit: () => ({ gitProject: 'my-app', project: 'subdir', branch: 'main' }),
    });
    assert.equal(templated.bankId, 'team::my-app');
    assert.equal(templated.useSessions, false);
    assert.equal(templated.cfg.autoInject, 'pages');
  } finally {
    env.cleanup();
  }
});

test('corrupt or null delivery.json falls back cleanly and stale lock token protects successor', async () => {
  const env = makeTempEnv();
  const { readDeliveryState, saveSessionState, withSessionLock } = await import('../src/core/state-store.mjs');
  const { readFileSync } = await import('node:fs');
  try {
    const dir = sessionDirFor(env.stateDir, 'sess-corrupt');
    saveSessionState(dir, { offset: 1, prefixHash: '', ackedSeq: 5, filesHash: '', opened: true, unsupported: false, declarationDelivered: true, seenIds: [] });
    writeFileSync(join(dir, 'delivery.json'), 'null');
    const recovered = readDeliveryState(dir);
    assert.equal(recovered.ackedSeq, 5);
    assert.equal(recovered.declarationDelivered, true);

    const lockFile = join(dir, 'session.lock');
    withSessionLock(dir, 200, () => {
      writeFileSync(lockFile, 'other-owner-token');
    });
    assert.equal(readFileSync(lockFile, 'utf8'), 'other-owner-token');
  } finally {
    env.cleanup();
  }
});

test('worker args preserve custom --config and --state-dir flags', async () => {
  const server = await startMockHindsightServer();
  const env = makeTempEnv();
  try {
    writeConfig(env.configPath, server.url);
    const adapter = createAntigravityAdapter({ adapterHome: env.root });
    const captured = [];
    await dispatchHook({
      adapter,
      eventName: 'PreInvocation',
      rawStdin: JSON.stringify({ conversationId: 'sess-cfg', workspacePaths: [env.repoDir], transcriptPath: env.transcriptPath, invocationNum: 0 }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true },
      spawnWorker: (_cli, args) => captured.push(args),
    });
    assert.ok(captured[0].includes('--config'));
    assert.ok(captured[0].includes(env.configPath));
    assert.ok(captured[0].includes('--state-dir'));
    assert.ok(captured[0].includes(env.stateDir));
  } finally {
    env.cleanup();
    await server.close();
  }
});

async function runChronoScenario(sessionId, transcriptRows) {
  const server = await startMockHindsightServer();
  const env = makeTempEnv();
  try {
    writeConfig(env.configPath, server.url);
    const adapter = createAntigravityAdapter({ adapterHome: env.root });
    const dir = sessionDirFor(env.stateDir, sessionId);
    const opts = { configPath: env.configPath, stateRoot: env.stateDir, checkGit: () => true };

    writeJsonl(env.transcriptPath, transcriptRows);
    await dispatchHook({
      adapter,
      eventName: 'SessionStart',
      rawStdin: JSON.stringify({ conversationId: sessionId, workspacePaths: [env.repoDir], transcriptPath: env.transcriptPath }),
      cliPath: 'fake-cli.mjs',
      opts,
      spawnWorker: () => {},
    });
    await dispatchHook({
      adapter,
      eventName: 'PostToolUse',
      rawStdin: JSON.stringify({
        conversationId: sessionId,
        workspacePaths: [env.repoDir],
        transcriptPath: env.transcriptPath,
        stepIdx: 1,
        toolCall: { id: 't1', name: 'read_file', args: { Path: 'a.txt' } },
        result: 'ok',
      }),
      cliPath: 'fake-cli.mjs',
      opts,
      spawnWorker: () => {},
    });
    await runWorker({ adapter, dir, opts });
    return server.getSessionData('coding-agent::repo', sessionId).turns.map((t) => t.id);
  } finally {
    env.cleanup();
    await server.close();
  }
}

test('merges transcript and queued tool events in chronological step order', async () => {
  const ids = await runChronoScenario('sess-chrono', [
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-23T01:00:00Z', content: '<USER_REQUEST>Run check</USER_REQUEST>' },
    { step_index: 2, type: 'PLANNER_RESPONSE', created_at: '2026-12-23T01:00:02Z', content: 'Check passed.' },
  ]);
  assert.deepEqual(ids, ['s0:u', 'tc:t1', 'tr:t1', 's2:a']);
});

test('merges stepped tool events before later assistant even with step-less transcript line', async () => {
  const ids = await runChronoScenario('sess-stepless', [
    { step_index: 0, type: 'USER_INPUT', content: '<USER_REQUEST>Start</USER_REQUEST>' },
    { type: 'PLANNER_RESPONSE', content: 'Unstepped note.' },
    { step_index: 2, type: 'PLANNER_RESPONSE', content: 'Done.' },
  ]);
  assert.ok(ids.indexOf('tc:t1') < ids.indexOf('s2:a'));
  assert.ok(ids.indexOf('tr:t1') < ids.indexOf('s2:a'));
  assert.equal(ids[0], 's0:u');
});

function extractCallSlice(content, openParenIdx) {
  let depth = 0;
  for (let i = openParenIdx; i < content.length; i += 1) {
    if (content[i] === '(') depth += 1;
    if (content[i] === ')') depth -= 1;
    if (depth === 0) return content.slice(openParenIdx, i + 1);
  }
  return content.slice(openParenIdx);
}

test('all child_process spawns in src pass windowsHide: true', () => {
  const srcDir = join(dirname(fileURLToPath(import.meta.url)), '..', 'src');
  const spawnRe = /\b(?:execFileSync|execFile|execSync|spawnSync|spawn|fork)\s*\(/g;
  const files = readdirSync(srcDir, { recursive: true })
    .map(String)
    .filter((f) => f.endsWith('.mjs'));
  let checked = 0;
  for (const rel of files) {
    const content = readFileSync(join(srcDir, rel), 'utf8');
    for (const match of content.matchAll(spawnRe)) {
      const openIdx = match.index + match[0].length - 1;
      const callSlice = extractCallSlice(content, openIdx);
      assert.match(callSlice, /\bwindowsHide\s*:\s*true\b/, `${rel} missing windowsHide: true in ${match[0]})`);
      checked += 1;
    }
  }
  assert.ok(checked >= 1, 'expected at least one child_process call in src/');
});

test('buildConversationOptions defaults observation_scopes to shared and uses official retain context', () => {
  const base = {
    harness: 'antigravity-cli',
    sessionId: 'sess-scopes',
    bankId: 'repo',
    cwd: '',
    thoughts: true,
  };
  const expectedContext =
    "conversation between the user and you (the coding agent): user turns are the user's words and " +
    'decisions, assistant turns are yours. When an assistant turn says something is fixed, passes or ' +
    'works, record it as the agent\'s claim ("the agent reported X fixed"), not as an established fact.';
  const defaultOpts = buildConversationOptions({ cfg: {}, ...base });
  assert.equal(defaultOpts.observation_scopes, 'shared');
  assert.equal(defaultOpts.context, expectedContext);

  const perSourceOpts = buildConversationOptions({ cfg: { observationScopes: 'per_source' }, ...base });
  assert.deepEqual(perSourceOpts.observation_scopes, [[], ['source:chat']]);
  assert.deepEqual(resolveObservationScopes(['source:b', 'source:a', 'source:a'], 'per_source'), [
    [],
    ['source:a'],
    ['source:b'],
  ]);
  assert.equal(resolveObservationScopes(['source:chat'], null), 'shared');
  assert.equal(resolveObservationScopes(['source:chat', 'harness:antigravity-cli'], 'combined'), 'combined');
});
