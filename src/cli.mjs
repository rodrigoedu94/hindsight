#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_ADAPTER_HOME,
  DEFAULT_HOOKS_PATH,
  createAntigravityAdapter,
  getHooksStatus,
  installHooks,
  setHooksEnabled,
  uninstallHooks,
} from './adapters/antigravity.mjs';
import { dispatchHook, runWorker } from './core/dispatcher.mjs';

const CLI_PATH = fileURLToPath(import.meta.url);

function parseFlags(argv) {
  const positionals = [];
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg.startsWith('--')) {
      const key = arg.slice(2);
      const next = argv[i + 1];
      if (next && !next.startsWith('--')) {
        flags[key] = next;
        i++;
      } else {
        flags[key] = true;
      }
    } else {
      positionals.push(arg);
    }
  }
  return { positionals, flags };
}

function readStdin() {
  try {
    return readFileSync(0, 'utf8');
  } catch {
    return '';
  }
}

function printResult(res, quiet) {
  if (!quiet) console.log(JSON.stringify(res, null, 2));
}

function buildContext(flags) {
  const hooksPath = typeof flags['hooks-path'] === 'string' ? flags['hooks-path'] : DEFAULT_HOOKS_PATH;
  const adapterHome = typeof flags['adapter-home'] === 'string' ? flags['adapter-home'] : DEFAULT_ADAPTER_HOME;
  return {
    hooksPath,
    adapterHome,
    configPath: typeof flags.config === 'string' ? flags.config : undefined,
    stateRoot: typeof flags['state-dir'] === 'string' ? flags['state-dir'] : undefined,
    quiet: Boolean(flags.quiet),
    adapter: createAntigravityAdapter({ adapterHome }),
  };
}

const COMMANDS = {
  install: async (ctx) => {
    printResult(installHooks({ hooksPath: ctx.hooksPath, adapterHome: ctx.adapterHome, cliPath: CLI_PATH }), ctx.quiet);
    return 0;
  },
  uninstall: async (ctx) => {
    printResult(uninstallHooks({ hooksPath: ctx.hooksPath, adapterHome: ctx.adapterHome }), ctx.quiet);
    return 0;
  },
  disable: async (ctx) => {
    printResult(setHooksEnabled({ hooksPath: ctx.hooksPath, adapterHome: ctx.adapterHome, enabled: false }), ctx.quiet);
    return 0;
  },
  enable: async (ctx) => {
    printResult(setHooksEnabled({ hooksPath: ctx.hooksPath, adapterHome: ctx.adapterHome, enabled: true }), ctx.quiet);
    return 0;
  },
  status: async (ctx) => {
    printResult(getHooksStatus({ hooksPath: ctx.hooksPath, adapterHome: ctx.adapterHome }), false);
    return 0;
  },
  hook: async (ctx, arg1) => {
    if (!arg1) return 1;
    const output = await dispatchHook({
      adapter: ctx.adapter,
      eventName: arg1,
      rawStdin: readStdin(),
      cliPath: CLI_PATH,
      opts: { configPath: ctx.configPath, stateRoot: ctx.stateRoot },
    });
    process.stdout.write(JSON.stringify(output ?? {}));
    return 0;
  },
  worker: async (ctx, arg1, flags) => {
    if (!arg1) return 1;
    await runWorker({
      adapter: ctx.adapter,
      dir: arg1,
      retry: Boolean(flags.retry),
      turnEnd: Boolean(flags['turn-end']),
      opts: { configPath: ctx.configPath, stateRoot: ctx.stateRoot },
    });
    return 0;
  },
};

async function main() {
  const { positionals, flags } = parseFlags(process.argv.slice(2));
  const [command, arg1] = positionals;
  const handler = COMMANDS[command];
  if (!handler) {
    console.error('Usage: cli.mjs <install|uninstall|enable|disable|status|hook <event>|worker <dir>>');
    return 1;
  }
  return handler(buildContext(flags), arg1, flags);
}

main().then(
  (code) => process.exit(code),
  (err) => {
    if (process.argv[2] === 'hook') {
      process.stdout.write('{}');
      process.exit(0);
    }
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  }
);
