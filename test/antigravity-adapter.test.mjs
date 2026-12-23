import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  createAntigravityAdapter,
  formatAntigravityToolEvent,
  parseAntigravityTranscriptLine,
  unwrapUserRequest,
} from '../src/adapters/antigravity.mjs';
import { dispatchHook } from '../src/core/dispatcher.mjs';
import { startMockHindsightServer } from './mock-hindsight-server.mjs';

test('unwrapUserRequest strips envelope and injected memory tags', () => {
  const raw =
    '<USER_REQUEST>\nFix bug X\n</USER_REQUEST>\n<ADDITIONAL_METADATA>time</ADDITIONAL_METADATA><hindsight_memory>old</hindsight_memory>';
  assert.equal(unwrapUserRequest(raw), 'Fix bug X');
});

test('parseAntigravityTranscriptLine resolves truncated content from transcript_full.jsonl', () => {
  const root = mkdtempSync(join(tmpdir(), 'hindsight-agy-parse-'));
  try {
    const compact = join(root, 'transcript.jsonl');
    const full = join(root, 'transcript_full.jsonl');
    writeFileSync(
      full,
      `${JSON.stringify({ step_index: 5, type: 'PLANNER_RESPONSE', content: 'Full text beyond truncation' })}\n`
    );
    const msgs = parseAntigravityTranscriptLine(
      { step_index: 5, type: 'PLANNER_RESPONSE', content: 'Full...', truncated_fields: ['content'], input_tokens: 100, output_tokens: 20, model: 'gemini-2.5-pro' },
      { transcriptPath: compact }
    );
    assert.equal(msgs.length, 1);
    assert.equal(msgs[0].id, 's5:a');
    assert.equal(msgs[0].content, 'Full text beyond truncation');
    assert.equal(msgs[0].model_call.input_tokens, 100);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('formatAntigravityToolEvent maps PostToolUse call and error result with stable IDs', () => {
  const msgs = formatAntigravityToolEvent({
    ts: '2026-12-23T01:00:00Z',
    stepIdx: 4,
    toolCall: { id: 'call_123', name: 'run_command', args: { CommandLine: 'npm test' } },
    result: '',
    error: 'exit code 1',
  });
  assert.equal(msgs.length, 2);
  assert.equal(msgs[0].id, 'tc:call_123');
  assert.equal(msgs[0].tool_calls[0].function.name, 'run_command');
  assert.equal(msgs[1].id, 'tr:call_123');
  assert.equal(msgs[1].is_error, true);
  assert.equal(msgs[1].content, 'exit code 1');
});

test('subagent events are ignored and foreground PostToolUse returns quickly even if server stalls', async () => {
  const server = await startMockHindsightServer();
  server.setDelay(3000);
  const root = mkdtempSync(join(tmpdir(), 'hindsight-agy-latency-'));
  const configPath = join(root, 'coding-agent.json');
  const stateDir = join(root, 'state');
  try {
    writeFileSync(configPath, JSON.stringify({ apiUrl: server.url, optInOnly: false, sessionsApi: true, autoInject: 'thoughts' }));
    const adapter = createAntigravityAdapter({ adapterHome: root });

    const sub = await dispatchHook({
      adapter,
      eventName: 'PostToolUse',
      rawStdin: JSON.stringify({
        conversationId: 'sub-1',
        rootConversationId: 'parent-1',
        workspacePaths: [root],
        toolCall: { id: 't1', name: 'read_file', args: { Path: 'a.txt' } },
      }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath, stateRoot: stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    assert.deepEqual(sub, {});
    assert.equal(server.requests.length, 0);

    const t0 = Date.now();
    const res = await dispatchHook({
      adapter,
      eventName: 'PostToolUse',
      rawStdin: JSON.stringify({
        conversationId: 'parent-1',
        rootConversationId: 'parent-1',
        workspacePaths: [root],
        toolCall: { id: 't2', name: 'read_file', args: { Path: 'b.txt' } },
        result: 'ok',
        error: '',
      }),
      cliPath: 'fake-cli.mjs',
      opts: { configPath, stateRoot: stateDir, checkGit: () => true },
      spawnWorker: () => {},
    });
    const elapsed = Date.now() - t0;
    assert.deepEqual(res, {});
    assert.ok(elapsed < 1000, `expected fast foreground hook, got ${elapsed}ms`);
  } finally {
    rmSync(root, { recursive: true, force: true });
    await server.close();
  }
});
