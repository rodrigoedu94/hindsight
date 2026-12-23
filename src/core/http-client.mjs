import { execFileSync } from 'node:child_process';

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function needsHeaderRefresh(status, hasCommand) {
  return Boolean(hasCommand) && (status === 401 || status === 403);
}

function parseCommandHeaders(cmd) {
  if (!cmd || typeof cmd !== 'string') return {};
  try {
    const out = execFileSync(cmd, {
      shell: true,
      timeout: 5000,
      stdio: ['ignore', 'pipe', 'ignore'],
      encoding: 'utf8',
      windowsHide: true,
    }).trim();
    if (!out) return {};
    const parsed = JSON.parse(out);
    if (!isPlainObject(parsed)) return {};
    const headers = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (typeof v === 'string') headers[k] = v;
    }
    return headers;
  } catch {
    return {};
  }
}

export class HindsightHttpError extends Error {
  constructor(message, status, retryable) {
    super(message);
    this.name = 'HindsightHttpError';
    this.status = status;
    this.retryable = retryable;
  }
}

export function createHindsightClient(cfg, bankId, opts = {}) {
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  const baseUrl = cfg.apiUrl.replace(/\/+$/, '');
  const bankEnc = encodeURIComponent(bankId);
  let dynamicHeaders = null;

  function buildHeaders(forceRefresh = false) {
    const headers = {
      'Content-Type': 'application/json',
      ...cfg.apiHeaders,
    };
    if (cfg.apiToken) headers.Authorization = `Bearer ${cfg.apiToken}`;
    if (cfg.apiHeadersCommand) {
      if (!dynamicHeaders || forceRefresh) {
        dynamicHeaders = parseCommandHeaders(cfg.apiHeadersCommand);
      }
      Object.assign(headers, dynamicHeaders);
    }
    return headers;
  }

  async function requestWithReader({ method, path, body, timeoutMs }, reader) {
    const url = `${baseUrl}/v1/default/banks/${bankEnc}${path}`;
    const execute = async (refresh) => {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const res = await fetchImpl(url, {
          method,
          headers: buildHeaders(refresh),
          ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
          signal: controller.signal,
        });
        return await reader(res);
      } finally {
        clearTimeout(timer);
      }
    };

    const first = await execute(false);
    if (needsHeaderRefresh(first.status, cfg.apiHeadersCommand)) {
      return execute(true);
    }
    return first;
  }

  async function readAppendResponse(res) {
    if (res.status === 404 || res.status === 405) return { status: res.status, value: { supported: false } };
    if (!res.ok) return { status: res.status, errorText: await res.text().catch(() => '') };
    const data = await res.json();
    return {
      status: res.status,
      value: {
        supported: true,
        thoughts: Array.isArray(data.thoughts) ? data.thoughts : [],
        checking: data.checking === true,
      },
    };
  }

  function isRetryableStatus(status) {
    return status >= 500 || status === 429 || status === 408;
  }

  return {
    bank: bankId,
    async appendSession(sessionId, payload, timeoutMs = 10000) {
      const path = `/sessions/${encodeURIComponent(sessionId)}`;
      const result = await requestWithReader({ method: 'POST', path, body: payload, timeoutMs }, readAppendResponse);
      if (result.value) return result.value;
      throw new HindsightHttpError(
        `appendSession HTTP ${result.status}: ${String(result.errorText ?? '').slice(0, 300)}`,
        result.status,
        isRetryableStatus(result.status)
      );
    },
    async getSession(sessionId, timeoutMs = 10000) {
      const path = `/sessions/${encodeURIComponent(sessionId)}`;
      const result = await requestWithReader({ method: 'GET', path, timeoutMs }, async (res) => {
        if (res.status === 404) return { status: 404, value: null };
        if (!res.ok) return { status: res.status };
        return { status: res.status, value: await res.json() };
      });
      if ('value' in result) return result.value;
      throw new HindsightHttpError(`getSession HTTP ${result.status}`, result.status, result.status >= 500);
    },
    async deleteSession(sessionId, timeoutMs = 10000) {
      const path = `/sessions/${encodeURIComponent(sessionId)}`;
      const result = await requestWithReader({ method: 'DELETE', path, timeoutMs }, async (res) => ({
        status: res.status,
        value: res.ok || res.status === 404,
      }));
      return result.value;
    },
  };
}
