import { execFileSync } from 'node:child_process';
import { readFileSync, statSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';

const DEFAULT_RETAIN_CONTEXT =
  "conversation between the user and you (the coding agent): user turns are the user's words and " +
  'decisions, assistant turns are yours. When an assistant turn says something is fixed, passes or ' +
  'works, record it as the agent\'s claim ("the agent reported X fixed"), not as an established fact.';
const DEFAULT_OBSERVATION_SCOPES = 'shared';
const RESERVED_TAG_PREFIX = /^(source|harness):/;
const LINE_COUNT_CAP = 1_000_000;

function runGit(cwd, args, timeoutMs = 4000) {
  if (!cwd) return '';
  try {
    return execFileSync('git', ['-C', cwd, ...args], {
      timeout: timeoutMs,
      stdio: ['ignore', 'pipe', 'ignore'],
      encoding: 'utf8',
      windowsHide: true,
    });
  } catch {
    return '';
  }
}

export function stripUrlCredentials(rawUrl) {
  if (!rawUrl) return 'unknown';
  try {
    if (rawUrl.includes('://')) {
      const u = new URL(rawUrl);
      u.username = '';
      u.password = '';
      return u.toString().replace(/\.git$/i, '');
    }
    return rawUrl.replace(/^[^@/\s]+@/, '').replace(/\.git$/i, '');
  } catch {
    return 'unknown';
  }
}

export function parseOriginInfo(rawUrl) {
  if (!rawUrl) return { gitOwner: 'unknown', gitRepoFullName: 'unknown', repoUrl: 'unknown' };
  const cleaned = stripUrlCredentials(rawUrl.trim());
  const match =
    cleaned.match(/[:/]([^/:]+)\/([^/]+?)(?:\.git)?\/?$/) ??
    cleaned.match(/([^/]+)\/([^/]+?)$/);
  if (!match) return { gitOwner: 'unknown', gitRepoFullName: 'unknown', repoUrl: cleaned };
  const owner = match[1];
  const repo = match[2];
  return {
    gitOwner: owner,
    gitRepoFullName: `${owner}/${repo}`,
    repoUrl: cleaned,
  };
}

function resolveGitProjectName(commonDir, fallback) {
  if (!commonDir) return fallback;
  const resolvedCommon = resolve(commonDir);
  if (basename(resolvedCommon) === '.git') {
    return basename(dirname(resolvedCommon)).normalize('NFC');
  }
  return basename(resolvedCommon).replace(/\.git$/i, '').normalize('NFC');
}

function normalizeBranch(rawBranch) {
  const trimmed = rawBranch.trim() || 'unknown';
  return trimmed === 'HEAD' ? 'detached' : trimmed;
}

export function probeGitProject(cwd) {
  const fallback = cwd ? basename(cwd).normalize('NFC') : 'unknown';
  const commonDir = runGit(cwd, ['rev-parse', '--path-format=absolute', '--git-common-dir']).trim();
  const branch = normalizeBranch(runGit(cwd, ['rev-parse', '--abbrev-ref', 'HEAD']));
  const origin = parseOriginInfo(runGit(cwd, ['remote', 'get-url', 'origin']).trim());
  return {
    gitProject: resolveGitProjectName(commonDir, fallback),
    project: fallback,
    branch,
    ...origin,
  };
}

export function applyTemplate(template, vars) {
  if (typeof template !== 'string') return '';
  return template.replace(/\{([a-zA-Z0-9_]+)\}/g, (match, key) =>
    Object.prototype.hasOwnProperty.call(vars, key) ? String(vars[key]) : match
  );
}

function buildConversationTags(cfg, vars, harness) {
  const userTags = (cfg.retainTags ?? [])
    .map((t) => applyTemplate(t, vars))
    .filter((t) => t && !RESERVED_TAG_PREFIX.test(t));
  return [...new Set([...userTags, 'source:chat', `harness:${harness}`])];
}

function buildConversationMetadata(cfg, vars, { sessionId, documentId, harness, branch }) {
  const metadata = {};
  for (const [k, v] of Object.entries(cfg.retainMetadata ?? {})) {
    if (typeof v === 'string') metadata[k] = applyTemplate(v, vars);
  }
  metadata.source = 'chat';
  metadata.session_id = sessionId;
  metadata.ref_id = documentId;
  metadata.harness = harness;
  if (branch && branch !== 'unknown') metadata.branch = branch;
  return metadata;
}

export function resolveObservationScopes(tags, configured) {
  const scope = configured ?? DEFAULT_OBSERVATION_SCOPES;
  if (scope !== 'per_source') return scope;
  const sources = [...new Set((tags ?? []).filter((t) => t.startsWith('source:')))].sort();
  return [[], ...sources.map((s) => [s])];
}

export function buildConversationOptions({ cfg, harness, sessionId, bankId, cwd, thoughts }) {
  const git = probeGitProject(cwd);
  const vars = {
    ...git,
    harness,
    bankId,
    sessionId,
    timestamp: new Date().toISOString(),
    channel: process.env.HINDSIGHT_CHANNEL_ID || 'default',
    user: process.env.HINDSIGHT_USER_ID || 'anonymous',
  };
  const documentId = `conversation:${sessionId}`;
  const tags = buildConversationTags(cfg, vars, harness);
  return {
    document_id: documentId,
    thoughts: Boolean(thoughts),
    document: cfg.retainSessions !== false,
    tags,
    metadata: buildConversationMetadata(cfg, vars, { sessionId, documentId, harness, branch: git.branch }),
    context: cfg.retainContext ?? DEFAULT_RETAIN_CONTEXT,
    strategy: 'conversation',
    observation_scopes: resolveObservationScopes(tags, cfg.observationScopes),
  };
}

function countNewFileLines(cwd, relPath) {
  try {
    const full = join(cwd, relPath);
    if (statSync(full).size > LINE_COUNT_CAP) return 0;
    const buf = readFileSync(full);
    if (buf.includes(0)) return 0;
    const lines = buf.toString('utf8').split('\n').length;
    return buf[buf.length - 1] === 0x0a ? lines - 1 : lines;
  } catch {
    return 0;
  }
}

function parseNumstatRecord(rec) {
  const [added, removed, filePath] = rec.split('\t');
  return filePath ? { path: filePath, added: Number(added) || 0, removed: Number(removed) || 0 } : null;
}

export function collectChangedFiles(cwd) {
  const spec = ['--', '.', ':(exclude)tests/**', ':(exclude)test/**', ':(exclude)**/*.test.*'];
  const tracked = runGit(cwd, ['diff', '--numstat', '--no-renames', '-z', 'HEAD', ...spec])
    .split('\0')
    .map(parseNumstatRecord)
    .filter(Boolean);
  const untracked = runGit(cwd, ['ls-files', '--others', '--exclude-standard', '-z', ...spec])
    .split('\0')
    .filter(Boolean)
    .slice(0, 20)
    .map((relPath) => ({ path: relPath, added: countNewFileLines(cwd, relPath), removed: 0 }));
  return [...tracked, ...untracked].slice(0, 500);
}
