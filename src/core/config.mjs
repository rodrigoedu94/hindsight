import { existsSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { basename, join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { applyTemplate, probeGitProject } from './bank.mjs';

export const DEFAULT_CONFIG_PATH = join(homedir(), '.hindsight', 'coding-agent.json');
export const DEFAULT_API_URL = 'https://api.hindsight.ai';

const OVERRIDE_EXCLUDED = new Set([
  'optInOnly',
  'optInPaths',
  'mapPathToBank',
  'requireGitRepo',
  'banks',
  'paths',
  'harnesses',
]);

export function normalizePathKey(input) {
  if (!input || typeof input !== 'string') return '';
  let out = input.normalize('NFC').replace(/\\/g, '/').replace(/\/+$/, '');
  if (/^[a-zA-Z]:/.test(out)) out = out.toLowerCase();
  return out;
}

function isUnderPrefix(candidate, prefix) {
  const c = normalizePathKey(candidate);
  const p = normalizePathKey(prefix);
  if (!c || !p) return false;
  return c === p || c.startsWith(`${p}/`);
}

function readJsonFile(filePath) {
  try {
    if (!existsSync(filePath)) return {};
    const parsed = JSON.parse(readFileSync(filePath, 'utf8'));
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

const ENV_BOOL_MAP = { true: true, false: false };

function setIfPresent(out, key, val) {
  if (val !== undefined && val !== '') out[key] = val;
}

function envConfig(env = process.env) {
  const out = {};
  setIfPresent(out, 'apiUrl', env.HINDSIGHT_API_URL);
  setIfPresent(out, 'apiToken', env.HINDSIGHT_API_TOKEN);
  setIfPresent(out, 'autoInject', env.HINDSIGHT_AUTO_INJECT);
  setIfPresent(out, 'sessionsApi', ENV_BOOL_MAP[env.HINDSIGHT_SESSIONS_API]);
  setIfPresent(out, 'retainSessions', ENV_BOOL_MAP[env.HINDSIGHT_RETAIN_SESSIONS]);
  return out;
}

function tokenFromEnv(name, env = process.env) {
  if (typeof name !== 'string' || !name) return undefined;
  const val = env[name]?.trim();
  return val || undefined;
}

function mergeLayer(base, layer) {
  if (!layer || typeof layer !== 'object') return { ...base };
  const merged = { ...base, ...layer };
  if (layer.apiTokenEnv) {
    const resolved = tokenFromEnv(layer.apiTokenEnv);
    if (resolved) merged.apiToken = resolved;
  }
  return merged;
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function applyHarnessLayer(raw, harness) {
  const harnesses = raw.harnesses;
  if (!harness || !isPlainObject(harnesses)) return raw;
  const entry = harnesses[harness];
  if (!isPlainObject(entry)) return raw;
  const { banks: _b, paths: _p, harnesses: _h, ...rest } = entry;
  return mergeLayer(raw, rest);
}

export function loadRawConfig(opts = {}) {
  const env = opts.env ?? process.env;
  const configPath = opts.configPath ?? env.HINDSIGHT_AGY_ADAPTER_CONFIG ?? DEFAULT_CONFIG_PATH;
  const fileRaw = readJsonFile(configPath);
  const merged = mergeLayer(envConfig(env), fileRaw);
  const withHarness = applyHarnessLayer(merged, opts.harness);
  return {
    configPath,
    raw: withHarness,
    banks: fileRaw.banks && typeof fileRaw.banks === 'object' ? fileRaw.banks : {},
    paths: fileRaw.paths && typeof fileRaw.paths === 'object' ? fileRaw.paths : {},
    mapPathToBank:
      fileRaw.mapPathToBank && typeof fileRaw.mapPathToBank === 'object'
        ? fileRaw.mapPathToBank
        : {},
    optInPaths: Array.isArray(fileRaw.optInPaths) ? fileRaw.optInPaths : [],
    optInOnly: Boolean(fileRaw.optInOnly),
    requireGitRepo: Boolean(fileRaw.requireGitRepo),
  };
}

function findLongestPrefixEntry(map, cwd) {
  let bestKey = '';
  let bestVal;
  for (const [k, v] of Object.entries(map ?? {})) {
    if (!isUnderPrefix(cwd, k)) continue;
    const norm = normalizePathKey(k);
    if (norm.length > bestKey.length) {
      bestKey = norm;
      bestVal = v;
    }
  }
  return bestVal;
}

export function isOptedIn(loaded, cwd) {
  if (!loaded.optInOnly) return true;
  if (!cwd) return false;
  return loaded.optInPaths.some((p) => isUnderPrefix(cwd, p));
}

function isGitRepo(cwd) {
  if (!cwd) return false;
  try {
    const out = execFileSync('git', ['-C', cwd, 'rev-parse', '--is-inside-work-tree'], {
      timeout: 3000,
      stdio: ['ignore', 'pipe', 'ignore'],
      encoding: 'utf8',
      windowsHide: true,
    });
    return out.trim() === 'true';
  } catch {
    return false;
  }
}

function stripOverrideExcluded(section) {
  const safe = {};
  for (const [k, v] of Object.entries(section ?? {})) {
    if (!OVERRIDE_EXCLUDED.has(k)) safe[k] = v;
  }
  return safe;
}

function normalizeAutoInject(val) {
  const allowed = new Set(['reflect', 'pages', 'recall', 'none', 'thoughts']);
  if (typeof val === 'string' && allowed.has(val)) return val;
  return 'reflect';
}

function strOr(val, fallback) {
  return typeof val === 'string' && val ? val : fallback;
}

function positiveNumOr(val, fallback) {
  return typeof val === 'number' && val > 0 ? val : fallback;
}

function objOrEmpty(val) {
  return isPlainObject(val) ? { ...val } : {};
}

function buildEffectiveConfig(raw, opts = {}) {
  const env = opts.env ?? process.env;
  const forceDocFalse = env.HINDSIGHT_AGY_ADAPTER_FORCE_DOCUMENT_FALSE === '1';
  const apiUrl = strOr(typeof raw.apiUrl === 'string' ? raw.apiUrl.trim() : '', DEFAULT_API_URL);
  return {
    apiUrl: apiUrl.replace(/\/+$/, ''),
    apiToken: strOr(raw.apiToken, undefined),
    apiHeaders: objOrEmpty(raw.apiHeaders),
    apiHeadersCommand: strOr(raw.apiHeadersCommand, undefined),
    disabled: Boolean(raw.disabled),
    sessionsApi: raw.sessionsApi !== false,
    autoInject: normalizeAutoInject(raw.autoInject),
    retainSessions: forceDocFalse ? false : raw.retainSessions !== false,
    retainActions: raw.retainActions !== false,
    retainTags: Array.isArray(raw.retainTags) ? [...raw.retainTags] : [],
    retainMetadata: objOrEmpty(raw.retainMetadata),
    retainContext: strOr(raw.retainContext, undefined),
    observationScopes: raw.observationScopes,
    injectTimeoutMs: positiveNumOr(raw.injectTimeoutMs, 10000),
    bankIdTemplate: strOr(raw.bankIdTemplate, 'coding-agent::{gitProject}'),
  };
}

function pickBankId(loaded, cwd, opts = {}) {
  const mappedBank = findLongestPrefixEntry(loaded.mapPathToBank, cwd);
  if (typeof mappedBank === 'string' && mappedBank) return mappedBank;
  if (typeof opts.fallbackBank === 'string' && opts.fallbackBank) return opts.fallbackBank;
  const template = strOr(loaded.raw.bankIdTemplate, 'coding-agent::{gitProject}');
  const git = (opts.probeGit ?? probeGitProject)(cwd);
  const vars = {
    ...git,
    project: cwd ? basename(normalizePathKey(cwd)) : 'unknown',
    harness: opts.harness ?? 'antigravity-cli',
  };
  return applyTemplate(template, vars) || `coding-agent::${vars.project}`;
}

function applyOverrides(loaded, resolvedBank, cwd) {
  let effectiveRaw = { ...loaded.raw };
  let bankId = resolvedBank;
  const pathOverride = findLongestPrefixEntry(loaded.paths, cwd);
  if (isPlainObject(pathOverride)) {
    const { bank: _ignore, ...rest } = stripOverrideExcluded(pathOverride);
    effectiveRaw = mergeLayer(effectiveRaw, rest);
  }
  const bankOverride = loaded.banks[resolvedBank];
  if (isPlainObject(bankOverride)) {
    const safe = stripOverrideExcluded(bankOverride);
    if (typeof safe.bank === 'string' && safe.bank) {
      bankId = safe.bank;
      delete safe.bank;
    }
    effectiveRaw = mergeLayer(effectiveRaw, safe);
  }
  return { effectiveRaw, bankId };
}

export function resolveSessionConfig(opts = {}) {
  const cwd = opts.cwd ?? '';
  const loaded = loadRawConfig({ ...opts, harness: opts.harness ?? 'antigravity-cli' });
  const resolvedBank = pickBankId(loaded, cwd, opts);
  const { effectiveRaw, bankId } = applyOverrides(loaded, resolvedBank, cwd);
  const cfg = buildEffectiveConfig(effectiveRaw, opts);
  const optedIn = isOptedIn(loaded, cwd);
  const gitOk = !loaded.requireGitRepo || (opts.checkGit ? opts.checkGit(cwd) : isGitRepo(cwd));
  const active = !cfg.disabled && optedIn && gitOk;
  const useSessions = active && cfg.sessionsApi;
  return {
    configPath: loaded.configPath,
    cfg,
    bankId,
    optedIn,
    gitOk,
    active,
    thoughtsEnabled: useSessions && cfg.autoInject === 'thoughts',
    useSessions,
    forceDocumentFalse: (opts.env ?? process.env).HINDSIGHT_AGY_ADAPTER_FORCE_DOCUMENT_FALSE === '1',
  };
}
