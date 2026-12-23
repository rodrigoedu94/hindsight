import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  ADAPTER_HOOK_KEY,
  OFFICIAL_HOOK_KEY,
  getHooksStatus,
  installHooks,
  setHooksEnabled,
  uninstallHooks,
} from '../src/adapters/antigravity.mjs';

const INITIAL_HOOKS = {
  'third-party-a': {
    PreInvocation: [{ type: 'command', command: 'third-party-a hook pre-invocation' }],
    Stop: [{ type: 'command', command: 'third-party-a hook stop' }],
  },
  'coding-agents': {
    PreInvocation: [{ command: 'node /fake/antigravity-hook.js', timeout: 30 }],
    Stop: [{ command: 'node /fake/antigravity-stop-hook.js', timeout: 30 }],
  },
  'third-party-b': {
    PreInvocation: [{ type: 'command', command: 'third-party-b-hook' }],
  },
};

test('install, reinstall, disable, enable, and uninstall are idempotent and preserve third-party hooks', () => {
  const root = mkdtempSync(join(tmpdir(), 'hindsight-agy-install-'));
  const hooksPath = join(root, 'hooks.json');
  const adapterHome = join(root, 'adapter-home');
  try {
    writeFileSync(hooksPath, `${JSON.stringify(INITIAL_HOOKS, null, 2)}\n`);

    const r1 = installHooks({ hooksPath, adapterHome, cliPath: '/opt/adapter/src/cli.mjs' });
    assert.equal(r1.installed, true);
    assert.ok(r1.backupPath && existsSync(r1.backupPath));

    const afterInstall = JSON.parse(readFileSync(hooksPath, 'utf8'));
    assert.deepEqual(afterInstall['third-party-a'], INITIAL_HOOKS['third-party-a']);
    assert.deepEqual(afterInstall['third-party-b'], INITIAL_HOOKS['third-party-b']);
    assert.equal(afterInstall[OFFICIAL_HOOK_KEY].enabled, false);
    assert.ok(afterInstall[ADAPTER_HOOK_KEY]);
    assert.equal(afterInstall[ADAPTER_HOOK_KEY].PreInvocation[0].timeout, 30);
    assert.equal(afterInstall[ADAPTER_HOOK_KEY].Stop[0].timeout, 30);

    installHooks({ hooksPath, adapterHome, cliPath: '/opt/adapter/src/cli.mjs' });
    const status = getHooksStatus({ hooksPath, adapterHome });
    assert.equal(status.adapterInstalled, true);
    assert.equal(status.adapterEnabled, true);
    assert.equal(status.officialEnabled, false);
    assert.equal(status.conflictBothEnabled, false);
    assert.deepEqual(status.thirdPartyHooks.sort(), ['third-party-a', 'third-party-b']);

    afterInstall[OFFICIAL_HOOK_KEY] = { ...INITIAL_HOOKS[OFFICIAL_HOOK_KEY] };
    writeFileSync(hooksPath, `${JSON.stringify(afterInstall, null, 2)}\n`);
    assert.equal(getHooksStatus({ hooksPath, adapterHome }).conflictBothEnabled, true);

    afterInstall[OFFICIAL_HOOK_KEY] = { ...INITIAL_HOOKS[OFFICIAL_HOOK_KEY], enabled: false };
    afterInstall['new-third-party'] = { Stop: [{ type: 'command', command: 'echo ok' }] };
    writeFileSync(hooksPath, `${JSON.stringify(afterInstall, null, 2)}\n`);

    setHooksEnabled({ hooksPath, adapterHome, enabled: false });
    let mid = JSON.parse(readFileSync(hooksPath, 'utf8'));
    assert.equal(mid[ADAPTER_HOOK_KEY].enabled, false);
    assert.equal(mid[OFFICIAL_HOOK_KEY].enabled, undefined);

    setHooksEnabled({ hooksPath, adapterHome, enabled: true });
    mid = JSON.parse(readFileSync(hooksPath, 'utf8'));
    assert.equal(mid[ADAPTER_HOOK_KEY].enabled, true);
    assert.equal(mid[OFFICIAL_HOOK_KEY].enabled, false);

    uninstallHooks({ hooksPath, adapterHome });
    uninstallHooks({ hooksPath, adapterHome });
    const finalHooks = JSON.parse(readFileSync(hooksPath, 'utf8'));
    assert.equal(Object.prototype.hasOwnProperty.call(finalHooks, ADAPTER_HOOK_KEY), false);
    assert.deepEqual(finalHooks[OFFICIAL_HOOK_KEY], INITIAL_HOOKS[OFFICIAL_HOOK_KEY]);
    assert.deepEqual(finalHooks['third-party-a'], INITIAL_HOOKS['third-party-a']);
    assert.deepEqual(finalHooks['third-party-b'], INITIAL_HOOKS['third-party-b']);
    assert.deepEqual(finalHooks['new-third-party'], { Stop: [{ type: 'command', command: 'echo ok' }] });
    assert.ok(readdirSync(join(adapterHome, 'backups')).length >= 2);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('installHooks refuses to overwrite corrupt hooks.json and preserves raw bytes in backup', () => {
  const root = mkdtempSync(join(tmpdir(), 'hindsight-agy-corrupt-'));
  const hooksPath = join(root, 'hooks.json');
  const adapterHome = join(root, 'adapter-home');
  try {
    const rawCorrupt = '{ "third-party-a": broken';
    writeFileSync(hooksPath, rawCorrupt);
    assert.throws(() => installHooks({ hooksPath, adapterHome, cliPath: '/opt/my dir/cli.mjs' }));
    assert.equal(readFileSync(hooksPath, 'utf8'), rawCorrupt);
    const backups = readdirSync(join(adapterHome, 'backups'));
    assert.equal(backups.length, 1);
    assert.equal(readFileSync(join(adapterHome, 'backups', backups[0]), 'utf8'), rawCorrupt);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('installHooks quotes CLI path containing spaces and cli exits non-zero on install failure', async () => {
  const root = mkdtempSync(join(tmpdir(), 'hindsight-agy-quote-'));
  const hooksPath = join(root, 'hooks.json');
  const adapterHome = join(root, 'adapter-home');
  try {
    writeFileSync(hooksPath, '{}\n');
    installHooks({ hooksPath, adapterHome, cliPath: 'C:/Users/Example User/adapter/src/cli.mjs' });
    const parsed = JSON.parse(readFileSync(hooksPath, 'utf8'));
    assert.ok(parsed[ADAPTER_HOOK_KEY].PreInvocation[0].command.startsWith('node "C:/Users/Example User/adapter/src/cli.mjs"'));

    const { spawnSync } = await import('node:child_process');
    const cliFile = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'cli.mjs');
    writeFileSync(hooksPath, '{invalid');
    const res = spawnSync(process.execPath, [cliFile, 'install', '--hooks-path', hooksPath, '--adapter-home', adapterHome], { encoding: 'utf8' });
    assert.notEqual(res.status, 0);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('installHooks refreshes officialCommands on reinstall while keeping original enabled state', async () => {
  const root = mkdtempSync(join(tmpdir(), 'hindsight-agy-refresh-'));
  const hooksPath = join(root, 'hooks.json');
  const adapterHome = join(root, 'adapter-home');
  try {
    const { createAntigravityAdapter, uninstallHooks } = await import('../src/adapters/antigravity.mjs');
    writeFileSync(
      hooksPath,
      JSON.stringify({
        [OFFICIAL_HOOK_KEY]: {
          enabled: true,
          PreInvocation: [{ type: 'command', command: 'node /old-install/hook.js' }],
          Stop: [{ type: 'command', command: 'node /old-install/stop.js' }],
        },
      }),
    );
    installHooks({ hooksPath, adapterHome, cliPath: '/opt/adapter/cli.mjs' });
    const updatedHooks = JSON.parse(readFileSync(hooksPath, 'utf8'));
    updatedHooks[OFFICIAL_HOOK_KEY].PreInvocation[0].command = 'node /new-install/hook.js';
    updatedHooks[OFFICIAL_HOOK_KEY].Stop[0].command = 'node /new-install/stop.js';
    writeFileSync(hooksPath, JSON.stringify(updatedHooks));

    installHooks({ hooksPath, adapterHome, cliPath: '/opt/adapter/cli.mjs' });
    const adapter = createAntigravityAdapter({ adapterHome });
    assert.equal(adapter.resolveOfficialCommand('PreInvocation'), 'node /new-install/hook.js');
    assert.equal(adapter.resolveOfficialCommand('Stop'), 'node /new-install/stop.js');

    uninstallHooks({ hooksPath, adapterHome });
    const restored = JSON.parse(readFileSync(hooksPath, 'utf8'));
    assert.equal(restored[OFFICIAL_HOOK_KEY].enabled, true);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
