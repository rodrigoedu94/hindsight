// Updated 2026-12-28 16:24 UTC by Codex Astra (LIN-656).
import { execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { opencodeAdapter } from "../harness/opencode";
import { CLINE_HOOK_BUDGET_MS, createClineHooks } from "../cline";
import { resolveConfig, type RawConfig } from "./config";
import { HindsightClient } from "./hindsight";
import { buildHookOutput } from "./hook";
import { RuntimeCore } from "./runtime";
import { conflicts } from "./scope-references";
import { sessionCacheFile } from "./session-cache";

let root: string;
let directory: string;
let cacheFile: string;
const prompt = "Como devo delegar nesta tarefa?";
const data = {
  results: [
    {
      id: "obs",
      type: "observation",
      text: "Usar Goldfish.",
      source_fact_ids: ["123"],
      proof_count: 1,
    },
  ],
  source_facts: {
    "123": {
      id: "123",
      type: "world",
      document_id: "chat:task",
      metadata: {
        project: "ai-hub",
        repository: "example/ai-hub",
        issue: "LIN-494",
        decision_id: "A",
        decision_kind: "decision",
        valid_from: "2020-01-01",
      },
    },
  },
};
function git(...args: string[]) {
  execFileSync("git", args, { cwd: root, stdio: "pipe" });
}

function clientForHook() {
  return {
    bank: "shared",
    reflect: vi.fn(async () => "Unscoped synthesis"),
    searchPages: vi.fn(async () => []),
    listPages: vi.fn(async () => ({ items: [] })),
    recallObservations: vi.fn(async () => ["Unscoped text"]),
    recallEvidence: vi.fn(async () => data),
  };
}

function options(config: RawConfig = {}) {
  return {
    harness: "codex",
    prompt,
    cacheFile,
    directory,
    cfg: resolveConfig({ autoInject: "scoped-recall", pageRefreshEveryTurns: 99, ...config }),
    client: clientForHook(),
  };
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "hs-scope-"));
  directory = join(root, "ai-hub");
  cacheFile = join(root, "cache", "session.json");
  git("init", "--initial-branch=fix/LIN-494-task", directory);
  git("-C", directory, "remote", "add", "origin", "https://github.com/example/ai-hub.git");
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  rmSync(root, { recursive: true, force: true });
});

it("checks the final target of long prompts without truncating the scope evidence", () => {
  const scope = {
    project: "ai-hub",
    repository: "example/ai-hub",
    issue: "LIN-494",
    pull_request: "7",
  };
  const dotted = "PR 7 " + "a.b.c.d.".repeat(4096);
  const list = "PR 7, 7, 7 e 7 com ".repeat(1600) + "PR 7";
  for (const text of [dotted, list]) {
    expect(conflicts({ text }, scope)).toBe(false);
    expect(conflicts({ text: text + " e PR 8" }, scope)).toBe(true);
  }
});

it("checks a real checkout and invalidates the session on a branch change", async () => {
  const args = options();
  const result = await buildHookOutput(args);
  expect(result.context).toContain("Usar Goldfish.");
  expect(result.context).toContain("chat:task#123");
  expect(result.context).toContain("2020-01-01");
  expect(readFileSync(cacheFile, "utf8")).not.toContain("Goldfish");
  expect((await buildHookOutput(args)).context).toBeUndefined();
  expect(args.client.recallEvidence).toHaveBeenCalledTimes(1);
  git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/LIN-594-task");
  const other = await buildHookOutput(args);
  expect(other.context).toBeUndefined();
  expect(args.client.recallEvidence).toHaveBeenCalledTimes(2);
  expect(args.client.recallObservations).not.toHaveBeenCalled();
  expect(args.client.reflect).not.toHaveBeenCalled();
});

it("cannot authorize an issue from the prompt, an inherited project or a conflicting stamp", async () => {
  vi.stubEnv("CLAUDE_PROJECT_DIR", directory);
  for (const args of [
    { ...options(), directory: root },
    { ...options(), prompt: "Delegar na LIN-594" },
    options({ retainMetadata: { issue: "LIN-594" } }),
    options({ retainMetadata: { repository: "example/other" } }),
    options({ recallOptions: { query_timestamp: "ontem" } }),
  ]) {
    const result = await buildHookOutput(args);
    expect(result.context).toBeUndefined();
    expect(args.client.recallEvidence).not.toHaveBeenCalled();
    expect(args.client.reflect).not.toHaveBeenCalled();
  }
});

it("skips contradictory issue names regardless of their spelling or order on the branch", async () => {
  const args = options();
  const mixed = await buildHookOutput({ ...args, prompt: "Como delegar na lin-594?" });
  expect(mixed.context).toBeUndefined();
  git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/LIN-494-and-LIN-594");
  expect((await buildHookOutput(args)).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
  git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/lin-494-task");
  expect(
    (await buildHookOutput({ ...args, prompt: "Como delegar na lin-494?" })).context
  ).toContain("Usar Goldfish.");
});

it.each([
  "Em example/other, como delegar na LIN-494?",
  "Revise a LIN-494 em example/other",
  "Revise a LIN-494 no another/org",
  "Na LIN-494 de other/ai-hub, qual a regra?",
  "In another/org, can I delegate?",
  "example/other: como delegar?",
  "Consulte example/other para a LIN-494",
])("rejects an issue from a different repository in %s", async (text) => {
  const args = options();
  expect((await buildHookOutput({ ...args, prompt: text })).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
});

it.each([
  "fix/PR-8",
  "fix/LIN-494-PR-8",
  "refs/pull/8/merge",
  "refs/merge-requests/8/head",
  "refs/merge_requests/8/merge",
  "fix/mr-8",
  "fix/pr_8",
  "topic/pr-8-work",
])("rejects a different pull request in branch %s", async (branch) => {
  git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/" + branch);
  const args = pullOptions();
  expect((await buildHookOutput(args)).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
});

it.each(["same", "issue", "remote", "expiry", "history"])(
  "checks the scope again after the last await before delivery (%s)",
  async (change) => {
    const clock = vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-12-26T23:59:59Z"));
    const args = options({
      recallOptions: change === "history" ? { query_timestamp: "2026-12-25" } : {},
    });
    const evidence = structuredClone(data);
    Object.assign(evidence.source_facts["123"].metadata, { valid_until: "2026-12-27" });
    let finish!: () => void;
    const evidenceReady = new Promise<void>((resolve) => {
      finish = resolve;
    });
    args.client.recallEvidence.mockImplementation(async () => {
      finish();
      return evidence;
    });
    args.client.listPages.mockImplementation(async () => {
      await evidenceReady;
      await new Promise((resolve) => setImmediate(resolve));
      if (change === "issue")
        git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/LIN-594");
      if (change === "remote")
        git("-C", directory, "remote", "set-url", "origin", "https://github.com/example/other.git");
      if (["expiry", "history"].includes(change))
        clock.mockReturnValue(Date.parse("2026-12-27T00:00:01Z"));
      return { items: [] };
    });
    const result = await buildHookOutput(args);
    expect(args.client.listPages).toHaveBeenCalledOnce();
    expect(args.client.recallEvidence).toHaveBeenCalledOnce();
    expect(result.context?.includes("Goldfish") ?? false).toBe(
      ["same", "history"].includes(change)
    );
  }
);

it.each(["same", "issue", "expiry", "read-late", "tag", "history"])(
  "validates the pinned-page and final OpenCode delivery (%s)",
  async (change) => {
    const clock = vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-12-26T23:59:59Z"));
    const args = options({
      sessionsApi: false,
      sessionContext: ["page:rules"],
      recallOptions: change === "history" ? { query_timestamp: "2026-12-25" } : {},
      recallTags: ["branch:{branch}"],
    });
    const evidence = structuredClone(data);
    Object.assign(evidence.source_facts["123"].metadata, { valid_until: "2026-12-27" });
    args.client.recallEvidence.mockResolvedValue(evidence);
    const expire = () => clock.mockReturnValue(Date.parse("2026-12-27T00:00:01Z"));
    const getPage = vi.fn(async () => {
      if (change === "issue")
        git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/LIN-594");
      if (change === "tag")
        git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/LIN-494-new");
      if (["expiry", "history"].includes(change)) expire();
      return { name: "Rules", body: "Local guidance" };
    });
    const client = { ...args.client, getPage } as unknown as HindsightClient;
    const runtime = new RuntimeCore(client, "shared", args.cfg, "opencode", directory);
    const sessionId = randomUUID();
    try {
      await runtime.onPrompt(sessionId, prompt);
      expect(getPage).toHaveBeenCalledOnce();
      expect(args.client.recallEvidence).toHaveBeenCalledOnce();
      if (change === "read-late") expire();
      const text = runtime.getInjection(sessionId) ?? "";
      expect(text.includes("Goldfish")).toBe(["same", "history"].includes(change));
      if (!["issue", "tag"].includes(change)) expect(text).toContain("Local guidance");
    } finally {
      rmSync(sessionCacheFile("opencode", sessionId), { force: true });
    }
  }
);

it("uses the current branch filter on the wire and keeps the original manual filter", async () => {
  const args = options({
    sessionsApi: false,
    recallTags: ["branch:{branch}"],
    recallTagsMatch: "all_strict",
  });
  const first = "branch:fix/LIN-494-task";
  const next = "branch:fix/LIN-594-task";
  const client = new HindsightClient({
    apiUrl: "http://x",
    bank: "shared",
    recallTags: [first],
    recallTagsMatch: "all_strict",
  });
  const second = structuredClone(data);
  second.results[0].text = "New workflow.";
  second.source_facts["123"].metadata.issue = "LIN-594";
  const requests: Record<string, unknown>[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
      if (!String(url).includes("/memories/recall")) return Response.json({ items: [] });
      const body = JSON.parse(String(init?.body));
      requests.push(body);
      return Response.json(body.tags[0] === next ? second : data);
    })
  );
  const runtime = new RuntimeCore(client, "shared", args.cfg, "opencode", directory);
  const sessionId = randomUUID();
  try {
    await runtime.onPrompt(sessionId, prompt);
    expect(runtime.getInjection(sessionId)).toContain("Goldfish");
    git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/LIN-594-task");
    await runtime.onPrompt(sessionId, prompt);
    const answer = runtime.getInjection(sessionId);
    expect.soft(answer).toContain("New workflow.");
    expect(answer ?? "").not.toContain("Goldfish");
    await client.recallObservations(prompt, { timeoutMs: 5000 });
    expect(requests.map((r) => r.tags)).toEqual([[first], [next], [first]]);
    expect(requests.every((r) => r.tags_match === "all_strict")).toBe(true);
  } finally {
    rmSync(sessionCacheFile("opencode", sessionId), { force: true });
  }
});

it.each([
  'Revise a LIN-494 no repositório "another/org".',
  "Review the repository 'another/org' for LIN-494.",
  "Confira o repositório «another/org»",
  "Na LIN-494, consulte o repo “another/org”",
  "Verifique gh pr view 7 -R another/org",
  "gh pr view 7 --repo=another/org",
  "gh pr -R another/org view 7",
  "gh pr view 7 --repo github.com/another/org",
  "gh pr view 7 --repo gitlab.com/example/ai-hub",
  "Revise a LIN-494 no repo another/org/",
  "Revise a LIN-494 no repo https://gitlab.com/example/ai-hub",
  "Revise a LIN-494 em https://bitbucket.org/example/ai-hub/src/main",
  "No repo ssh://git@gitlab.com/example/ai-hub.git, como delegar?",
  "Em https://github.com/another/org/, reveja a LIN-494",
])("distinguishes checkout and forge in %s", async (text) => {
  const args = options();
  expect((await buildHookOutput({ ...args, prompt: text })).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
});

it.each(["src/main.ts", "./src/main.ts", "src/module", "tests/unit/"])(
  "preserves real local paths in questions (%s)",
  async (path) => {
    mkdirSync(join(directory, "src", "module"), { recursive: true });
    mkdirSync(join(directory, "tests", "unit"), { recursive: true });
    writeFileSync(join(directory, "src/main.ts"), "export {};");
    const args = options();
    const output = await buildHookOutput({ ...args, prompt: "Revise a LIN-494 em " + path });
    expect(output.context).toContain("Goldfish");
  }
);

it.each(["11/12", "CI/CD", "11/12/2026", "2026/12/11", "1/2/26"])(
  "keeps historical questions with %s in scope",
  async (label) => {
    const args = options({ recallOptions: { query_timestamp: "2026-12-11" } });
    const result = await buildHookOutput({
      ...args,
      prompt: "Qual era a regra de " + label + " para a LIN-494?",
    });
    expect(result.context).toContain("Goldfish");
    expect(args.client.recallEvidence).toHaveBeenCalledTimes(1);
  }
);

it.each([
  "another/org!7",
  "another/org !7",
  "another/org#7",
  "https://github.com/example/ai-hub/pull/7",
  "glab mr view 7 -R github.com/example/ai-hub",
])("distinguishes an unrelated repository from the same GitLab number in %s", async (ref) => {
  git("-C", directory, "remote", "set-url", "origin", "https://gitlab.com/example/ai-hub.git");
  const args = pullOptions();
  const evidence = await args.client.recallEvidence();
  evidence.source_facts["123"].metadata.repository = "gitlab.com/example/ai-hub";
  args.client.recallEvidence.mockClear();
  expect((await buildHookOutput({ ...args, prompt: "Confira " + ref })).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
  expect(
    (await buildHookOutput({ ...args, prompt: "Confira example/ai-hub!7" })).context
  ).toContain("Goldfish");
});

it.each([
  ["GITLAB_HOST=gitlab.com glab mr view 7 -R example/ai-hub", true],
  ["GITLAB_URI=https://gitlab.com glab mr view 7 -R example/ai-hub", true],
  ["GL_HOST=gitlab.com glab mr view 7 -R example/ai-hub", true],
  ["GITLAB_HOST=another.example glab mr view 7 -R example/ai-hub", false],
  ["GITLAB_REPO=other/project glab mr view 7", false],
  ["gh pr view 7 -R example/ai-hub", false],
] as const)(
  "matches the explicit client and host to the checked-out GitLab repository in %s",
  async (prompt, allowed) => {
    git("-C", directory, "remote", "set-url", "origin", "https://gitlab.com/example/ai-hub.git");
    const args = pullOptions();
    const evidence = await args.client.recallEvidence();
    evidence.source_facts["123"].metadata.repository = "gitlab.com/example/ai-hub";
    args.client.recallEvidence.mockClear();
    const result = await buildHookOutput({ ...args, prompt });
    if (allowed) expect(result.context).toContain("Goldfish");
    else expect(result.context).toBeUndefined();
    expect(args.client.recallEvidence).toHaveBeenCalledTimes(allowed ? 1 : 0);
  }
);

it.each([
  ["gitlab.example.com:8443", true],
  ["gitlab.example.com:9443", false],
  ["gitlab.example.com", false],
] as const)("matches the checkout port against evidence from %s", async (host, matches) => {
  const remote = "https://gitlab.example.com:8443/team/ai-hub";
  git("-C", directory, "remote", "set-url", "origin", remote + ".git");
  const args = pullOptions();
  const evidence = await args.client.recallEvidence();
  evidence.source_facts["123"].metadata.repository = host + "/team/ai-hub";
  args.client.recallEvidence.mockClear();
  const read = (url: string) =>
    buildHookOutput({ ...args, prompt: "Confira " + url + "/-/merge_requests/7" });
  expect((await read(remote.replace(":8443", ":9443"))).context).toBeUndefined();
  expect((await read(remote.replace(":8443", ""))).context).toBeUndefined();
  const other = remote.replace(":8443", ":9443");
  expect((await read(remote + "/-/merge_requests/7 e " + other)).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
  const result = await read(remote);
  expect(args.client.recallEvidence).toHaveBeenCalledOnce();
  if (matches) expect(result.context).toContain("Goldfish");
  else expect(result.context).toBeUndefined();
});

it.each(["example/dev", "example/dev/api"])(
  "checks the entire GitLab namespace %s",
  async (group) => {
    const repo = group + "/ai-hub";
    const url = "https://gitlab.com/" + repo;
    git("-C", directory, "remote", "set-url", "origin", url + ".git");
    const args = pullOptions();
    const evidence = await args.client.recallEvidence();
    evidence.source_facts["123"].metadata.repository = "gitlab.com/" + repo;
    args.client.recallEvidence.mockClear();
    const read = (ref: string) => buildHookOutput({ ...args, prompt: "Confira " + ref });
    for (const foreign of [
      url.replace("/dev/", "/other/") + "/-/merge_requests/7",
      url + "/-/merge_requests/8",
      repo + "!8",
    ]) {
      expect((await read(foreign)).context).toBeUndefined();
    }
    expect(args.client.recallEvidence).not.toHaveBeenCalled();
    expect((await read(url + "/-/merge_requests/7#note_123")).context).toContain("Goldfish");
  }
);

it.each(["PR 8", "compaction", "notice", "same"])(
  "does not replay a late Cline answer after %s",
  async (next) => {
    vi.useFakeTimers();
    const args = pullOptions();
    const evidence = await args.client.recallEvidence();
    let release!: () => void;
    const pending = new Promise<typeof evidence>((resolve) => {
      release = () => resolve(evidence);
    });
    args.client.recallEvidence.mockReturnValueOnce(pending);
    const id = randomUUID();
    const client = args.client as unknown as HindsightClient;
    const core = new RuntimeCore(client, "shared", args.cfg, "cline", directory);
    const hooks = createClineHooks(core, id);
    const ask = (text: string) => {
      const messages = [
        {
          id: text,
          role: "user" as const,
          content: [{ type: "text" as const, text }],
          createdAt: Date.now(),
        },
      ];
      return hooks.beforeModel({ snapshot: { agentId: "a", messages }, request: { messages } });
    };
    try {
      const first = ask("PR 7");
      await vi.advanceTimersByTimeAsync(CLINE_HOOK_BUDGET_MS);
      expect(await first).toBeUndefined();
      const notice =
        '[T3 Code: the agent in T3 thread "agent" sent this message, not the user.]\n\nResuma a LIN-594';
      const current = next === "notice" ? notice : next;
      if (next === "compaction") core.onCompacted(id);
      else if (next !== "same") await ask(current);
      release();
      await vi.advanceTimersByTimeAsync(0);
      const injection =
        next === "compaction"
          ? core.getInjection(id)
          : await ask(next === "same" ? "PR 7" : current);
      expect(JSON.stringify(injection ?? null).includes("Goldfish")).toBe(next === "same");
    } finally {
      release();
      vi.useRealTimers();
      rmSync(sessionCacheFile("cline", id), { force: true });
    }
  }
);

it.each(["boot", "recall", "empty"])(
  "keeps an overlapping Cline response on its user message (%s)",
  async (stage) => {
    let release!: () => void;
    const pending = new Promise<void>((resolve) => {
      release = resolve;
    });
    let started!: () => void;
    const waiting = new Promise<void>((resolve) => {
      started = resolve;
    });
    let current: string | undefined;
    const core = {
      async onPrompt(_id: string, text: string) {
        if (text === "PR 8" && stage === "recall") {
          started();
          await pending;
          return;
        }
        current = text === "PR 7" ? "Goldfish" : undefined;
      },
      getInjection: () => current,
      onTranscript: vi.fn(async () => {}),
    };
    const hooks = createClineHooks(core, "test", stage === "boot" ? pending : undefined);
    const ask = (id: string, text: string) => {
      const messages = [
        {
          id,
          role: "user" as const,
          content: [{ type: "text" as const, text }],
          createdAt: Date.now(),
        },
      ];
      return hooks.beforeModel({ snapshot: { agentId: "a", messages }, request: { messages } });
    };
    if (stage === "empty") {
      await ask("7", "PR 7");
      expect(await ask("image", "")).toBeUndefined();
      expect(await ask("image", "")).toBeUndefined();
      return;
    }
    const previous = ask("8", "PR 8");
    if (stage === "recall") await waiting;
    const latest = await ask("7", "PR 7");
    release();
    expect(JSON.stringify(latest)).toContain("Goldfish");
    expect(await previous).toBeUndefined();
    expect(JSON.stringify(await ask("7", "PR 7"))).toContain("Goldfish");
    expect(await ask("8", "PR 8")).toBeUndefined();
  }
);

function pullOptions() {
  const args = options({ retainMetadata: { pull_request: "7" } });
  const evidence = structuredClone(data);
  const metadata: Record<string, string> = evidence.source_facts["123"].metadata;
  delete metadata.issue;
  metadata.pull_request = "7";
  args.client.recallEvidence.mockResolvedValue(evidence);
  return args;
}

it.each([
  "https://gitlab.com/example/ai-hub/-/merge_requests/",
  "https://bitbucket.org/example/ai-hub/pull-requests/",
  "https://codeberg.org/example/ai-hub/pulls/",
])("distinguishes numbered requests on %s", async (url) => {
  const host = new URL(url).host;
  git("-C", directory, "remote", "set-url", "origin", "https://" + host + "/example/ai-hub.git");
  const args = pullOptions();
  const evidence = await args.client.recallEvidence();
  evidence.source_facts["123"].metadata.repository = host + "/example/ai-hub";
  args.client.recallEvidence.mockClear();
  expect(
    (await buildHookOutput({ ...args, prompt: "Confira " + url + "8" })).context
  ).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
  expect((await buildHookOutput({ ...args, prompt: "Confira " + url + "7" })).context).toContain(
    "Goldfish"
  );
});

it("does not copy the latest OpenCode injection into an earlier prompt", async () => {
  const args = pullOptions();
  const client = args.client as unknown as HindsightClient;
  const core = new RuntimeCore(client, "shared", args.cfg, "opencode", directory);
  vi.spyOn(core, "toolSpecs").mockReturnValue([]);
  const sessionID = randomUUID();
  type Output = { message: { id: string }; parts: { type: string; text: string }[] };
  const runtime = opencodeAdapter.createRuntime(core) as {
    "chat.message": (input: { sessionID: string }, output: Output) => Promise<void>;
  };
  const send = async (text: string) => {
    const output = { message: { id: text }, parts: [{ type: "text", text }] };
    await runtime["chat.message"]({ sessionID }, output);
    return output.parts.map((part) => part.text);
  };
  let release!: () => void;
  const delay = new Promise<void>((resolve) => {
    release = resolve;
  });
  args.client.listPages.mockImplementationOnce(async () => {
    await delay;
    return { items: [] };
  });
  const earlier = send("PR 8");
  try {
    expect(args.client.listPages).toHaveBeenCalledTimes(1);
    expect((await send("PR 7")).join(" ")).toContain("Goldfish");
  } finally {
    release();
  }
  expect(await earlier).toEqual(["PR 8"]);
  expect(core.getInjection(sessionID)).toContain("Goldfish");
});

it.each([
  "gh api --hostname github.enterprise.test repos/example/ai-hub/pulls/7",
  "gh api --hostname=github.enterprise.test repos/{owner}/{repo}/pulls/7",
  "gh pr view https://github.enterprise.test/example/ai-hub/pull/7",
  "gh api https://github.enterprise.test/api/v3/repos/example/ai-hub/pulls/7",
  "GH_HOST=github.enterprise.test gh api repos/example/ai-hub/pulls/7",
])("keeps a request on the same GitHub Enterprise host in %s", async (prompt) => {
  const host = "github.enterprise.test";
  git("-C", directory, "remote", "set-url", "origin", "https://" + host + "/example/ai-hub.git");
  const args = pullOptions();
  const evidence = await args.client.recallEvidence();
  evidence.source_facts["123"].metadata.repository = host + "/example/ai-hub";
  args.client.recallEvidence.mockClear();
  const read = (prompt: string) => buildHookOutput({ ...args, prompt });
  expect(
    (await read("gh api https://api.github.com/repos/example/ai-hub/pulls/7")).context
  ).toBeUndefined();
  expect(
    (await read("gh pr view https://another.test/example/ai-hub/pull/7")).context
  ).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
  expect((await read(prompt)).context).toContain("Goldfish");
});

it.each(["PR 8", "PR 7", "LIN-594", "LIN-494"])(
  "checks the complete prompt before stripping %s from search",
  async (target) => {
    const args = pullOptions();
    args.cfg.injectQueryStrip = ["^(PR|LIN-).*"];
    const client = args.client as unknown as HindsightClient;
    const runtime = new RuntimeCore(client, "shared", args.cfg, "opencode", directory);
    const text = await runtime.onPrompt(randomUUID(), target + "\nComo devo delegar?");
    const matches = target === "PR 7" || target === "LIN-494";
    expect((text || "").includes("Goldfish")).toBe(matches);
    expect(args.client.recallEvidence).toHaveBeenCalledTimes(matches ? 1 : 0);
    if (matches)
      expect(args.client.recallEvidence).toHaveBeenCalledWith(
        "Como devo delegar?",
        expect.any(Object)
      );
  }
);

const hostedProjects: [string, string, boolean][] = [
  ["billing", "Review PR 7 in the `github` repository on GitHub.", false],
  ["billing", 'Review PR 7 in the "github" repository on GitHub.', false],
  ["github", "Review PR 7 in the `github` project on GitHub.", true],
  ["github", "Review PR 7 in the `github` project on GitLab.", false],
  ["gitlab", "Review PR 7 in the __GitLab__ project: dotfiles.", false],
  ["gitlab", "Revise o PR 7 no **GitLab** projeto=dotfiles.", false],
  ["PR-22", "Review PR 7 in the __GitHub__ project: PR-22.", true],
  ["dotfiles", "Review PR 7 in the __GitHub__ project: dotfiles.", true],
  ["billing", "Review PR 7 in the `ai-hub` repository on GitLab.", false],
  ["billing", "Review PR 7 in the `ai-hub` repository on GitHub.", true],
  ["gitlab", "Review PR 7 in the __GitLab__ project named dotfiles.", false],
  ["gitlab", "Review PR 7 in the **GitLab** project called gitlab.", false],
  ["PR-22", "Review PR 7 in the __GitHub__ project named PR-22.", true],
  ["PR-22", "Review PR 8 in the **GitHub** project called PR-22.", false],
  ["PR-22", "Revise o PR 7 no projeto chamado PR-22 do GitLab.", false],
  ["PR-22", "Revise o PR 7 no GitHub projeto chamado PR-22.", true],
  ["billing", "Update the GitHub repository documentation for PR 7.", true],
  ["billing", "Update the GitHub repository settings for PR 7.", true],
  ["billing", "Update the __GitHub__ repository settings for PR 7.", true],
  ["github", "Review PR of the **github** repository #7.", false],
  ["github", "Review PR of the **github** project #7.", true],
  ["billing", "Update the __GitLab__ repository settings for PR 7.", false],
  ["billing", "Update the GitHub repository named settings for PR 7.", false],
  ["billing", "Does the GitHub project still work with PR 7?", true],
  ["billing", "Does the GitLab project still work with PR 7?", false],
  ["billing", "In the GitHub repository named documentation, review PR 7.", false],
  ["billing", "Review PR 7 in the GitHub repository using the CLI.", true],
  ["billing", "Review PR 7 in the GitLab repository using the CLI.", false],
  ["billing", "In the GitLab **ai-hub repository**, review MR 7.", false],
  ["billing", "In the GitHub **dotfiles repository**, review PR 7.", false],
  ["billing", "In the **GitHub** repository ai-hub, review PR 7.", true],
  ["billing", "No GitHub __ai-hub__ repositório, revise o PR 7.", true],
  ["billing", "No GitLab ai-hub repositório, revise o MR 7.", false],
  ["PR-22", "In the GitHub PR-22 project, review PR 7.", true],
  ["PR-22", "In the GitHub project PR-22, review PR 8.", false],
  ["PR-22", "In the GitHub PR-22 repository, review PR 7.", false],
  ["billing", "In the GitLab **repository \"ai-hub\"**, review MR 7.", false],
  ["billing", "In the GitHub **repository \"ai-hub\"**, review PR 7.", true],
  ["billing", "In the **GitHub** repository \"ai-hub\", review PR 7.", true],
  ["billing", "In the **GitLab** repository \"ai-hub\", review MR 7.", false],
  ["billing", "No GitLab __\"ai-hub\" repositório__, revise o MR 7.", false],
  ["billing", "No GitHub __\"ai-hub\" repositório__, revise o PR 7.", true],
  ["PR-22", "In the GitHub **project** 'PR-22', review PR 7.", true],
  ["PR-22", "In the GitHub **project** 'PR-22', review PR 8.", false],
  ["PR-22", "In the **GitHub** project named \"PR-22\", review PR 7.", true],
  ["billing", "On the GitHub repository \"ai-hub\", run gh pr view `echo 7`.", false],
  ["billing", "No `GitLab` repositório \"ai-hub\", revise o MR 7.", false],
  ["billing", "No **GitLab** repositório \"ai-hub\", revise o MR 7.", false],
  ["billing", "In the GitLab repository \"ai-hub\", review MR 7.", false],
  ["billing", "In the GitHub repository \"ai-hub\", review PR 7.", true],
  ["billing", "In the GitLab \"ai-hub\" repository, review MR 7.", false],
  ["billing", "In the GitLab repo named \"ai-hub\", review MR 7.", false],
  ["billing", "No GitLab repositório \"ai-hub\", revise o MR 7.", false],
  ["billing", "No GitHub repositório \"ai-hub\", revise o PR 7.", true],
  ["gitlab-runner", "In the GitHub project named \"gitlab-runner\", review PR 7.", true],
  ["gitlab-runner", "In the GitLab project named \"gitlab-runner\", review MR 7.", false],
  ["PR-22", "In the GitHub \"PR-22\" project, review PR 8.", false],
];

it.each([
  ["billing", "Review PR 7 in the \"project-manager\" repository.", false],
  ["billing", "Review PR 7 in the 'repo-tools' repository.", false],
  ["billing", "Review PR 7 in the \"git\" repository.", false],
  ["billing", "Revise o PR 7 do repositório de \"git\".", false],
  ["gitlab-runner", "Review PR 7 in the project named \"gitlab-runner\".", true],
  ["gitlab-runner", "Revise o PR 7 no projeto chamado \"gitlab-runner\".", true],
  ["PR-22", "Review PR 7 in the \"PR-22\" project.", true],
  ["glab", "Review PR 7 in the `glab` project.", true],
  ["gitlab-runner", "Review PR 7 in the `gitlab-runner` project on GitLab.", false],
  ["PR-22", "Review PR 8 in the \"PR-22\" project.", false],
  ["PR-22", "Review PR 7 in the \"PR-22\" project and in the \"git\" repo.", false],
  ["glab", "Review PR 7 in the `glab` project. Run `glab mr view 7`.", false],
  ["ai-hub", "Review PR 7 in the \"example/ai-hub\" repository.", true],
  ["ai-hub", "Review PR 7 in the \"other/ai-hub\" repository.", false],
  ...hostedProjects,
  ["atlas-9", "Review PR 7 in the project named 'atlas-9'.", true],
  ["PR-22", "Review PR 7 in the project named 'PR-22'.", true],
  ["PR-22", "Review PR 7 in the repository named 'PR-22'.", false],
  ["PR-22", "Confira o PR do projeto: 'PR-22' nº 8.", false],
  ["billing", "Review PR 7 in the project named billing.", true],
  ["billing", "Revise o PR 7 no projeto billing.", true],
  ["billing", "Revise o PR 7 no repositório billing.", false],
  ["billing", "Review PR 7 in the repository named billing.", false],
  ["billing", "Review PR 7 in the project named billing and in the repository other.", false],
  ["billing", "Review PR 7 in the project named billing and in the repository ai-hub.", true],
  ["billing", "Review PR 7 in the project named billing with other/ai-hub.", false],
  ["7-eleven", "Review PR 7 in the project named '7-eleven'.", true],
  ["7-eleven", "Revise o PR do projeto chamado 7-eleven nº 7.", true],
  ["7-eleven", "Review PR 7 in the repository '7-eleven'.", false],
  ["7-eleven", "Review PR 7 in the repository \"42-dotfiles\".", false],
  ["7-eleven", "Revise o PR 7 no repositório \"42-dotfiles\".", false],
  ["7-eleven", "Review PR 7 in the project named 7.18.0.", false],
  ["7-eleven", "Review PR 7 in the repository named 42.", false],
  ["7-eleven", "Review PR 7 in the repository 7-eleven.", false],
  ["7-eleven", "Revise o PR do projeto 7-eleven nº 8.", false],
])("distinguishes the configured project from a Git repository for %s in %s", async (project, prompt, match) => {
  const args = pullOptions();
  args.cfg.retainMetadata.project = project;
  const evidence = await args.client.recallEvidence();
  evidence.source_facts["123"].metadata.project = project;
  args.client.recallEvidence.mockClear();
  const { context } = await buildHookOutput({ ...args, prompt });
  expect(args.client.recallEvidence).toHaveBeenCalledTimes(match ? 1 : 0);
  if (match) expect(context).toContain("Goldfish");
  else expect(context).toBeUndefined();
});

const otherDestinations = [
  "Review PR 7 in the repository named \"git\".",
  "Revise o PR 7 do projeto chamado \"local\".",
  "Review PR 7 in the repository called \"current\".",
  "Revise o PR 7 no projeto denominado \"com\".",
  "Review PR 7 in the repository \"local\".",
  "Revise o PR 7 do projeto chamado \"repo\".",
  "Does the project fail still build with PR 7?",
  "O projeto falha ainda compila com o PR 7?",
  "O projeto billing ainda compila com o PR 7?",
  "Does the project family work with PR 7?",
  "Review PR 7 in the repository marketing using the CLI.",
  "Does the project docs still build with PR 7?",
  "O projeto dotfiles ainda compila com o PR 7?",
  "Does the project dotfiles still build with PR 7?",
  "O projeto dotfiles já funciona com o PR 7?",
  "Review PR 7 in the repository on GitHub named using.",
  "Revise o PR 7 no repositório do GitHub chamado dotfiles.",
  "Revise o PR do repositório do GitHub ai-hub nº 8.",
  "Confira o PR 7 do projeto no GitLab chamado ai-hub.",
  "Revise o PR do repositório do projeto do GitHub example/ai-hub nº 8.",
  "Review PR 7 in the GitHub repository dotfiles.",
  "Review PR 7 in the repository on Codeberg named ai-hub.",
  "Does the project dotfiles build with PR 7?",
  "O projeto dotfiles compila com o PR 7?",
  "Abra o repositório dotfiles e revise o PR 7.",
  "Confira o PR do projeto chamado example/ai-hub número 8.",
  "Use o repositório dotfiles para revisar o PR 7.",
  "Abra o projeto dotfiles. Revise o PR 7.",
  "Open the repository dotfiles and review PR 7.",
  "Switch to the project dotfiles before reviewing PR 7.",
  "Revise o PR 7 e abra o repositório dotfiles.",
  "Revise o PR do repositório do projeto ai-hub nº 8.",
  "Revise o PR do repositório do projeto example/ai-hub número 8.",
  "Review the PR in the repository of the project ai-hub number 8.",
  "Confira o PR do repositório do projeto dotfiles nº 7.",
  "Verifique o PR do projeto do repositório ai-hub no GitLab nº 7.",
  "Checkout the project dotfiles, then review PR 7.",
  "Revise o PR do projeto example/ai-hub com o número 8.",
  "Revise o PR 7 no projeto example/ai-hub no GitLab.",
  "Review the PR in the example/ai-hub project (number 8).",
  "Review PR 7 in the project example/ai-hub (Bitbucket).",
  "Confira o PR deste projeto número 8.",
  "Confira o PR 7 do projeto https://other.example/org/work.",
  "GITLAB_HOST=gitlab.com glab mr view 7 -R example/ai-hub",
  "GITLAB_URI=https://gitlab.com glab mr view 7",
  "GL_HOST=gitlab.com glab mr view 7 -R example/ai-hub",
  "GITLAB_REPO=other/project glab mr view 7",
  "glab mr view 7 -R example/ai-hub",
  "glab.exe mr view 7",
  "Revise o PR 7 do repositório async/await",
  "Revise o PR 7 no projeto application/json",
  "Revise o PR de try/catch#7.",
  "Veja a issue 7 no repositório `application/problem+json`",
  "Revise a issue 7 do projeto text/plain.",
  "Revise o PR 7 em outro/projeto",
  "Revise o PR 7 e use o exemplo de outro/repo.",
  "Confira a issue do projeto example/ai-hub (GitLab) #7",
  "Revise o PR 7 no repositório do dotfiles.",
  "Revise o PR 7 no repositório do projeto dotfiles.",
  "Revise o PR do repositório do dotfiles com o número 7.",
  "Revise o PR 7 e verifique se o projeto dotfiles compila.",
  "Review PR 7 and update the project named dotfiles.",
  "Review PR 7 and update the repository: dotfiles.",
  "Review PR 7 in the project dotfiles.",
  "Review PR 7 and update the dotfiles repository.",
  "Review PR 7 in the repository tools.",
  "Revise o PR 7 e verifique o repositório `dotfiles`.",
  "Confira o PR 7 no repositório da biblioteca-fixtures.",
  "Confira o PR 7 do projeto dashboard.",
  "Revise o PR 7 e use o projeto outro-app.",
  "Revise o PR 7 no repositório dotfiles.",
  "Revise o PR 7 do repo dotfiles.",
  "Confira o PR 7 no projeto dotfiles.",
  "Review PR 7 in the dotfiles repository.",
  "Review PR 7 in repository dotfiles.",
  "Revise o PR 7 no repositório: dotfiles.",
  "Revise o PR 7 no repositório `dotfiles`.",
  'Revise o PR 7 no repositório "dotfiles".',
  "Review PR 7 in project 'other-app'.",
  "Revise o PR 7 no repositório dotfiles e confirme CI/CD.",
  "Revise o PR do projeto ai-hub com o número 8.",
  "Revise o PR do projeto dotfiles com o número 7.",
  "Revise o PR 7 no repositório try/catch/finally.",
  "Revisar repositório dotfiles",
  "Confira o PR no repo: my_tool",
  "Revisar repositório outra.ferramenta",
  "Review the PR in the other-app repository number 7.",
  "Confira o PR do repositório dotfiles.git.",
  "Revise o PR 7 no repositório 'x'.",
  "Review the current PR in the repository named dotfiles.",
  "Revise o PR 7 do repositório chamado dotfiles.",
  "Revise o PR 7 na plataforma GitLab.",
  "Revise o PR com o número 8.",
  "Revise o PR com o número: 8 na plataforma GitHub.",
  "Confira o PR com o nº 7 na plataforma GitLab.",
  "Revise o PR de número 7 hospedado no GitLab.",
  "Confira a issue na plataforma Gitea nº 7.",
  "Revise o PR 7 no servidor GitLab.",
  "Review PR 7 on the GitLab platform.",
  "Review PR 7 on the Bitbucket server.",
  "Review the PR with the number 8.",
  "Compare the pull request with number 8 to the prior change.",
  "Revise o PR do repositório example/ai-hub com o número 8.",
  "Revise o PR no projeto TCP/IP",
  "Revise o PR 7 no repositório TCP/IP.",
  "Revise o PR 7 no repositório TLS/1.3.",
  "Revise o PR 7 de TCP/IP#7.",
  "Confira o MR identificado pelo número 8.",
  "Confira a issue sob o nº 8.",
  "Revise a issue na instância GitLab com o número 7.",
  "Veja a issue 7 na plataforma Codeberg.",
  "Revise a issue com ID 8.",
  "Revise o PR 7 no serviço Bitbucket.",
  "Confira o PR com número 8 e o TCP/IP.",
  "Revise o PR 7 no repositório example/ai-hub (GitLab).",
  "Confira o PR do repositório example/ai-hub (GitHub) nº 8.",
  "Revise a issue deste repositório no GitLab (nº 7).",
  "Confira o PR do repositório example/ai-hub (GitLab) nº 7.",
  "No GitLab, revise o PR 7.",
  "Revise o PR 7 (GitLab).",
  "Revise o PR do repositório example/ai-hub (nº 8).",
  "Revise o PR do repositório example/ai-hub [número 8].",
  "On GitLab, review PR 7.",
  "Confira o PR (#7) no GitLab",
  "No **Bitbucket**, poderia revisar a issue nº 7?",
  "GitLab: verifique o merge request 7",
  "Confira o PR (GitLab) número 7",
  "Revise o PR do GitLab (#7)",
  "Revise o PR de example/ai-hub (nº 8)",
  "Revise a issue neste repositório (8)",
  "Review the PR in the example/ai-hub repository (number 8).",
  "Revise o PR 7 no repo HTTP/2",
  "Revise o PR em HTTP/2#7",
  "Na plataforma GitLab, reveja a issue #7.",
  "Revise o PR do repositório example/ai-hub nº 7 no **GitLab**.",
  "Revise o PR do repositório **example/ai-hub** nº **8**",
  "Revise o PR no repositório example/ai-hub, número 8",
  "Revise a issue do repositório example/ai-hub: 8",
  "Confira o PR no repositório `other/repo` nº 7",
  "Revise o PR __7__ deste repositório e o **PR do GitHub nº 8**",
  "Revise o PR do GitHub no repositório example/ai-hub nº 8",
  "Review the PR in this repository number 8",
  "Review the PR in repository example/ai-hub, number 8",
  "Revise o PR 7 no repositório <https://host.example/other/project>",
  "Revise o PR 7 do repositório [https://host.example/other/project]",
  "Revise o PR 7 em git@host.example:other/project",
  "Revise o PR 7 do repositório example/ai-hub e compare https://host.example/other/project/pull/8",
  "Revise o PR do repositório example/ai-hub nº 8.",
  "Revise o PR do repo example/ai-hub n. 8",
  "Confira o PR do repositório `example/ai-hub` de número 8",
  "Revise a issue do repositório example/ai-hub número 8",
  "Revise a pull request no repositório example/ai-hub 8",
  "Revise o PR do repositório other/new nº 7",
  "Compare o PR do repositório example/ai-hub nº 7 e 8",
  "Review PR from repository example/ai-hub number 8",
  "Review the PR in the example/ai-hub repository number 8",
  "Revise o PR de example/ai-hub nº 8.",
  "Revise o PR example/ai-hub nº 8",
  "Revise o PR deste repositório nº 8",
  "Revise o PR 7 no **GitLab**.",
  "Revise o PR nº 7 no _GitLab_.",
  "Revise o PR do `GitLab` nº 7.",
  "Review **PR 7** on **Bitbucket**",
  "Revise a issue de número __7__ no *Codeberg*.",
  "Revise o PR 7 do repositório https://host.example/other/project",
  "Revise o PR 7 com https://example.test/outro/repo.git",
  "Revise o PR 7 em ssh://host.example/other/project",
  "Revise o PR 7 deste repositório com C# 12 https://learn.microsoft.com/pt-br/dotnet/csharp/whats-new/csharp-12 e confira o PR 8",
  "Confira a **issue** do repositório example/ai-hub nº **8**",
  "Revise o PR 7 do GitLab",
  "Review PR #7 on Bitbucket",
  "Revise a issue nº 7 no Codeberg",
  "Confira o merge request do GitLab nº 7",
  "Revise o PR do GitLab número 7",
  "Revise o PR do Codeberg nº 7",
  "Confira o MR no GitLab 7",
  "Confira o GitLab MR 7",
  "Review GitLab PR #7",
  "Revise https://linear.app/dotnet/csharp/issue/CSHARP-12 no PR 7",
  "Revise o PR 7 em `f# 8` e LIN-595",
  "Confira o PR 7 em c# 12 e https://learn.microsoft.com/pt-br/dotnet/csharp/whats-new/csharp-12 e PR 8",
  "Revise o PR do GitHub nº 8.",
  "Revise a issue do GitHub n. 8",
  "Revise o PR do GitHub de número 8",
  "Revise o PR no GitHub 8",
  "Confira a pull request do GitHub #8",
  "Revise a MR do GitLab 8",
  "Confira o pull request no GitHub número 8",
  "Review the PR on GitHub number 8",
  "Review the PR from GitHub No. 8",
  "Review the GitHub PR 8",
  "Review PR GitHub 8",
  "Confira o PR do GitHub.com 8",
  "Compare o PR 7 e 8 pelos mesmos critérios.",
  "Compare o PR 7 e 8 pelas mesmas regras.",
  "Compare o PR 7 e 8 pela cobertura de testes.",
  "Compare o PR 7 e 8 às claras",
  "Compare o PR 7 e 8 nos dois casos",
  "Compare o PR 7 e 8 sob os mesmos critérios",
  "Compare o PR 7 e 8 independentemente dos autores",
  "Compare o PR 7 e 8 ambos no GitHub",
  "Compare o PR 7 e 8 juntos",
  "Compare o PR do GitHub 7 e 8 em detalhe",
  "Compare o PR 7 do GitHub e 8",
  "Compare PR 7 on GitHub and 8",
  "Revise o PR 7 em c# 12, depois o PR 8",
  "Revise o PR 7 em c# 12 e owner/c# 8",
  "Revise o PR 7 relatado na issue CSHARP-12",
  "Compare o PR 7 com https://linear.app/test/issue/csharp-12",
  "Compare https://learn.microsoft.com/pt-br/dotnet/csharp/whats-new/csharp-12 e LIN-495 no PR 7",
  "Revise o PR n. 8 do repositório example/ai-hub.",
  "Revise o PR n.8, por favor",
  "Review PR 7 and No. 8",
  "Review PR 7 and n. 8 from the list",
  "Revise o PR 7 e o n. 8 da mesma branch",
  "Confira o MR de n. 8",
  "Revise a issue n. 8",
  "Revise o PR 8 que corrige https://github.com/advisories/GHSA-2345-6789-cfgh",
  "Revise o PR 7 em https://github.com/other/repo/security/advisories/GHSA-2345-6789-cfgh",
  "Review PR 7 for https://github.com/advisories/GHSA-2345-6789-cfgh and https://github.com/other/repo/pull/7",
  "Review PR 7 from https://github.com/advisories/GHSA-2345-6789-cfgh/pull/8",
  "Review PR 7 in https://github.com/advisories/example",
  "Review PR 7 from https://gitlab.com/advisories/GHSA-2345-6789-cfgh",
  "Compare o PR 7 e o n. 8",
  "Compare o PR 7 e o n.º 8",
  "Compare o PR 7 e o N° 8",
  "Compare o PR 7 e o n.º. 8",
  "Compare o PR 7 e o no. 8",
  "Compare o PR 7 e o num. 8",
  "Compare o PR 7 e o núm. 8",
  "Compare o PR 7 e o nr. 8",
  "Compare o PR 7 e o nro. 8",
  "Compare o PR 7 e o № 8",
  "Compare o PR 7 e o número: 8",
  "Compare o PR 7 e o number: 8",
  "Compare o PR 7 e o n.º: 8",
  "Compare o PR 7 e o n.° 8",
  "Compare o PR 7 e o n. º 8",
  "Compare o PR 7 e o n. ° 8",
  "Review PR 7 and the issue CVE-2026",
  "Revise a tarefa CVE-2026-12345 no PR 7",
  "Review PR 7 and the ticket GHSA-2345-6789-cfgh",
  "Na LIN-594, revise o PR 7 com C# 12.",
  "Revise o PR 7 com C# 12 e o PR 8",
  "Revise o PR 7 com C# 12 e #8",
  "Confira o PR 7 com C# 12 e outro/C# 8",
  "Review PR 7 and other/F# 12",
  "Review PR 7 with CVE-2026-12345 from TEAM-33",
  "Revise o PR 8 em C# 12",
  "Compare PR 7 and 8 with C# 12",
  "Review PR 7 and C#12",
  "Revise o PR 7 de F#8",
  "Review PR 7 and gh pr view 8 for CVE-2026-12345",
  "Review PR 7 and https://linear.app/test/issue/CVE-2026-12345",
  "Review PR 7 and https://linear.app/test/issue/ABC-123",
  "Review PR 7 for CVE-2026",
  "Review PR 7 for CVE-2026-123",
  "Review PR 7 for ABC-2026-12345",
  "Compare PR 7 and 8 given recent changes",
  "Compare PR 7 and 1 given the results",
  "Compare PR 7 to 8 given CI/CD failures",
  "Compare PR 7 with 8 given new tests",
  "Compare PR 7 and 8 each listing differences",
  "Compare PR 7 and 8 both showing changes",
  "Compare PR 7 and 8 according to our guidelines",
  "Compare PR 7 and 8 even if CI fails",
  "Review PR 7 and 8 respectively for regressions",
  "Compare PR 7 and 8 together using separate reports",
  "Compare PR 7 and 8 taking account of recent changes",
  "Compare PR 7 and 8 given two new comments",
  "Compare PR 7 and 8 per the guidelines",
  "Compare PR 7 and 8 highlighting code scanning alerts",
  "Compare PR 7 and 8 once tests are passing",
  "Compare PR 7 and 8 following recent changes",
  "Compare o PR 7 e 8 dado o resultado dos testes",
  "Compare o PR 7 e 8 dadas as mudanças",
  "Compare o PR 7 e 8 caso os testes passem",
  "Compare https://github.com/example/ai-hub/pull/7?w=1&diff=split, 8",
  "Compare https://github.com/example/ai-hub/pull/7?a=1&b=&c=two%20words and 8",
  "gh pr view https://github.com/example/ai-hub/pull/7?w=1&diff=split;gh pr view 8",
  "Compare https://github.com/example/ai-hub/pull/7?a=foo&b[c]=bar with 8",
  "Compare https://github.com/example/ai-hub/pull/7#issuecomment-42, 8 and 9",
  "gh pr view https://github.com/example/ai-hub/pull/7#issuecomment-42;gh pr view 8",
  "gh pr view https://github.com/example/ai-hub/pull/7#issuecomment-42&&gh pr view 8",
  "Compare https://github.com/example/ai-hub/pull/7/files?diff=split#discussion_r1234,8",
  "Compare https://github.com/example/ai-hub/pull/7?plain=1, 8 and 9",
  "Compare https://github.com/example/ai-hub/pull/7#discussion_r1234,8",
  "Compare PR 7 and 8 highlighting differences",
  "Compare PR 7 and 8 listing differences",
  "Compare PR 7 and 8 discussing differences",
  "Compare PR 7 and 8 explaining tradeoffs",
  "Compare PR 7 and 8 comparing results",
  "Compare PR 7 and 8 noting omissions",
  "Compare PR 7 with 8 outlining possible changes",
  "Compare PR 7 and 8 documenting changes",
  "Compare PR 7 and 8 analyzing regressions",
  "Compare PR 7 with 8 highlighting differences",
  "Compare PR 7 to 8 listing failures",
  "Compare PR 7 and 8 providing examples",
  "Compare PR 7 and 1 highlighting changes",
  "Compare PR 7 and 8 ignoring CI/CD failures",
  "Compare PR 7 and 8 once CI passes",
  "Compare o PR 7 e 8 assim que os testes passarem",
  "Compare https://github.com/example/ai-hub/pull/7#discussion_r1234 and 8",
  "Compare https://github.com/example/ai-hub/pull/7/files#diff-1ac004R47 and 8",
  "Compare https://github.com/example/ai-hub/pull/7?diff=unified#discussion_r1234 and 8",
  "Compare https://github.com/example/ai-hub/pull/7#issuecomment-42 and 8",
  "Compare https://github.com/example/ai-hub/issues/7#issue-1234 and 8",
  "Compare https://github.com/example/ai-hub/pull/7/files?view=split and 8",
  "Confira o PR 7 e 8 quando os testes terminarem",
  "Compare PR 7 and 8 before CI starts",
  "Compare PR 7 and 8 provided CI passes",
  "Compare PR 7 and 8 whenever CI fails",
  "Compare PR 7 and 8 subject to passing tests",
  "Compare PR 7 and 8 once the deployment completes",
  "Compare PR 7 and 1 once CI passes",
  "Compare PR 7 and 8 as soon as possible",
  "Compare PR 7 and 8 after tests pass",
  "Compare PR 7 and 8 until CI finishes",
  "Compare PR 7 and 1 until CI finishes",
  "Compare PR 7 and 8 since the last changes",
  "Compare o PR 7 e 8 logo que os testes passarem",
  "Compare PR 7 e 8 depois que os testes passarem",
  "Compare PR 7 e 8 se a CI passar",
  "Compare o PR 7 e 8 enquanto os testes rodam",
  "Compare PR 7 and 8 including tests",
  "Compare PR 7 and 8 excluding files",
  "Compare PR 7 and 8 looking for issues",
  "Compare o PR 7 contra 8 quanto aos testes",
  "Compare PR 7 contra 8 usando as mesmas regras",
  "Compare o PR 7 contra 8 em outra branch",
  "Compare PR 7 and 1 following the instructions",
  "Review PR 7 with 8 regardless of the tests",
  "Compare PR 7 and 1 against main",
  "Compare PR 7 and 8 as requested",
  "Compare PR 7 and 1 with main",
  "Compare PR 7 and 1 as requested",
  "Compare PR 7 and 1 against the default branch",
  "Compare PR 7 with 8 as discussed",
  "Compare PR 7 and 8 across two branches",
  "Compare PR 7 and 8 before merging",
  "Compare PR 7 and 8 after the update",
  "Compare PR 7 and 8 on the default branch",
  "Compare PR 7 and 8 in the latest release",
  "Compare PR 7 and 8 unless told otherwise",
  "Compare PR 7 and 8 versus main",
  "Revise o PR 7 e 1 contra a branch principal",
  "Compare PR 7 e 8 após os testes",
  "Compare PR 7 e 8 sem os comentários",
  "Compare o PR 7 e 8 nos ambientes de produção",
  "Compare PR 7 and 8 for security fixes",
  "Compare PR 7 and 8 against security fixes",
  "Compare PR 7 and 8 without additional tests",
  "Compare PR 7 and 8 ignoring failed tests",
  "Compare PR 7 and 8 considering security fixes",
  "Compare PR 7 and 8 focusing on coverage",
  "Compare PR 7 with 8 using the same criteria",
  "Compare PR 7 to 8 ignoring whitespace",
  "Compare PR 7 and 8 regarding performance",
  "Compare os PRs 7 e 8 da lista de PRs abertos",
  "Review pull requests 7 and 8 in the list of open changes",
  "Review PR 7 and 8 using only the new tests",
  "Check PR 7 and 8 independently for regressions",
  "Compare PR 7 and 8 concerning reliability",
  "Compare PR 7 with 8 based on the changed files",
  "Compare PR 7 and 8 without running tests",
  "Compare PR 7 and 8 using tests from this repository",
  "Compare PR 7 and 8 considering errors",
  "Compare PR 7 with 8 ignoring test results",
  "Compare o PR 7 e 8 usando casos reais",
  "Revise os PRs 7 e 8 na tabela de alterações",
  "Compare PR 7 and 8 from the list",
  "Review PR 7 vs 8 in the list",
  "Compare PRs 7 vs 8 quanto à cobertura",
  "Compare PRs 7 versus 8 regarding coverage",
  "Compare PRs 7 vs. 8 considering performance",
  "Compare os PRs 7 x 8 quanto aos testes",
  "Compare os PRs 7 contra 8 quanto ao contrato",
  "Compare os PRs 7 com 8 quanto à documentação",
  "Compare PRs 7 against 8 regarding scope",
  "Compare PRs 7 to 8 regarding reliability",
  "Compare MR 7 vs 8 quanto aos testes",
  "Compare PRs 7 with 8 regarding latency",
  "Confira os PRs 7 com 8 abertos",
  "Revise PR 7 vs 8 independentemente",
  "Revise PR 7 vs 8 quanto aos testes",
  "Compare PR 7 with the 8 in this repository",
  "Review PR 7 and the 8 for regressions",
  "Compare PR 7 and the 8 side by side",
  "Review PR 7 with #8 open",
  "Compare PR 7 with number 8 assigned to me",
  "Compare o PR 7 com o 8 em revisão",
  "Compare PR 7 with the 8 from example/ai-hub",
  "Compare PRs 7, 7 vs 8 quanto às mudanças",
  "Compare PRs 7 e 8 abertos",
  "Revise o PR 7 e 8 juntos",
  "Compare os PRs 7 e 8 considerando o changelog",
  "Revise os PRs 7 e 8 simultaneamente",
  "Compare PR 7 e 8 procurando quebras",
  "Compare PR 7 e 8 linha por linha",
  "Compare PR 7 with 8 side by side",
  "Check issues 7 and 8 reported last week",
  "Review issues 7 through 8 for regressions",
  "Compare os PRs 7, 7 e 8 pendentes",
  "Verifique as issues 7 e 8 relacionadas",
  "Compare os MRs 7, 8 locais",
  "Review pull requests 7 and 8 together",
  "Revise o PR 7 e 8 individualmente",
  "Compare o PR 7 com 8 levando em conta os testes",
  "Revise o PR 7 e 8 lado a lado",
  "Compare 7 e 8 no PR 8",
  "Revise o PR 7 em example/ai-hub e compare também com o 8",
  "Revise o PR 7 na branch hotfix-PR-8",
  "Verifique o PR 7 na branch `hotfix-PR-8`",
  "Revise o PR 7 na branch review.pr.8",
  "Revise o PR 7 na branch release_pr_8",
  "Compare o PR 7 e a branch fix-pull-request-8",
  "Confira o PR 7 na branch PR8",
  "Confira o PR 7 na branch feature-MR8",
  "Revise o PR 7 na branch hotfix-LIN-594",
  "Revise o PR 7 e confira refs/heads/hotfix-PR-8",
  "Revise o PR 7 em example/ai-hub e compare também com o de número 8",
  "Review PR 7 in example/ai-hub and compare it carefully with 8",
  "Revise o PR 7 em example/ai-hub e compare depois com o 8",
  "Confira o PR 7, compare-o novamente com o 8",
  "Revise o PR 7 e confronte também com o 8",
  "Confira o PR 7 e compare agora com 8",
  "Confira `gh pr view 7` e compare também com 8",
  "Revise o PR 7 e compare com 8 em example/ai-hub",
  "Compare o PR 7 com o 8 da mesma organização",
  "Revise o PR 7 e 8 também",
  "Revise o PR 7 e 8 novamente",
  "Revise PR 7 e 8 hoje",
  "Compare PRs 7 and 8 for regressions",
  "Compare PRs 7 e 8 por favor",
  "Revise o PR 7 e o 8 pendente",
  "Revise o PR 7 e o 8 antes do merge",
  "Revise o PR 7 e #8 com 2 bugs",
  "Revise o PR 7 e compare também com 8 e 9",
  "Revise o PR 7 e compare também com 8 e 9 testes",
  "Revise o PR 7, 8 e 9",
  "Confira `gh issue edit 7 --add-label bug` e o 8",
  "Revise `gh pr view 7` e depois o 8",
  "Veja `gh issue edit 7` em example/ai-hub contra 8",
  "Revise o PR 8 no repo example/ai-hub. E o 7?",
  "Revise o PR 7 no repo example/ai-hub. E o 8?",
  "Confira o PR 7 em example/ai-hub e o PR 8 em example/outro",
  "Revise o PR 7 em example/ai-hub e o de número 8",
  "Revise o PR 7 em example/ai-hub e depois `gh issue edit 8 --title algo`",
  "Valide `gh pr edit 7 --title x` e depois confira o de número 8",
  "Revise o PR 7 em example/ai-hub e compare com o 8",
  "Revise o PR 7 em example/ai-hub e o 8",
  "Revise #7 no repositório example/ai-hub e compare com o 8",
  "Compare PR 7 (example/ai-hub) e o 8",
  "Review PR 7 in example/ai-hub and compare it with 8",
  "Revise o PR 7 que está em revisão e compare com o 8",
  "Revise o PR 7 em example/ai-hub e depois confira o 8",
  "Revise o PR 7 na branch refs/heads/fix/PR-8",
  "Revise o PR 7 na branch refs/heads/fix/review-pr-8",
  "Revise o PR 7 na branch refs/heads/fix/LIN-494-other",
  "Revise o PR 7 na branch fix/tasks/PR-8",
  "Confira o PR 7 na branch `refs/heads/fix/PR-8`",
  "Revise o PR 7 na branch refs/heads/fix/LIN-494-task e compare com o 8",
  "Revise o PR 7 e confira refs/heads/team/PR-8",
  "Confira `gh issue edit 7 8 --add-label bug` na LIN-494",
  "Confira `gh issue edit 7 --add-label bug` na LIN-594",
  "Confira `gh issue edit 7 --add-label bug` e compare com o 8",
  "Confira `gh issue edit 7 --add-label bug` e `gh issue view 8`",
  "Confira `gh issue edit 7 --add-label bug` no repo example/outro",
  "Confira `gh pr view 7` e compare com 8",
  "`gh issue edit 7 --add-label bug` no PR 8",
  "Confira `gh issue edit 7 --add-label bug` na branch refs/heads/fix/PR-8",
  "Revise o PR 7 em example/ai-hub, compare-o com o 8",
  "Revise o PR 7 no repo example/ai-hub contra 8",
  "Revise a LIN-494 no PR 7 em example/ai-hub ou o 8",
  "Revise o PR 7 e compare com o 8",
  "Revise o PR 7 e depois compare com o de número 8",
  "Revise o PR 7, compare-o com o 8",
  "Review PR 7 and compare it with 8",
  "Review PR 7 and compare against the 8",
  "Review #7 and then compare it to #8",
  "Compare PR 7 com o 7 e depois compare com o 8",
  "Verifique o PR 7 e compare com o 8 e o 9",
  "Revise a issue 7 e compare contra a 8",
  "Revise o PR 7 e faça uma comparação com o 8",
  "Revise o PR 7 e confronte com o 8",
  "Compare PR 7 e também compare com 8",
  "gh issue edit 7 8 --add-label bug",
  "gh issue edit 7 7 8 --add-label bug",
  "gh issue edit --add-label bug 7 8",
  "gh issue edit 7 --add-label bug 8",
  "gh issue edit 7 --milestone 7 8 --add-label bug",
  "gh issue edit 7 --title '8 e o 7' 8",
  "gh issue edit --milestone=7 7 8 --remove-type",
  "gh -R example/ai-hub issue edit 7 8 --add-label bug",
  "gh issue edit -R example/ai-hub 7 8 --add-label bug",
  "gh issue edit 7 -- 8",
  "gh issue edit https://github.com/example/ai-hub/issues/7 8 --add-label bug",
  "gh issue edit 7 https://github.com/example/ai-hub/issues/8 --add-label bug",
  "gh issue edit 7 --add-sub-issue 8",
  "gh issue edit 7 --add-blocked-by 8",
  "gh issue edit 7 --parent 8",
  "Revise o PR 7 na branch fix/LIN-594-task",
  "Revise o PR 7 na branch fix/LIN-494-other",
  "Revise o PR 7 no repositório fix/LIN-494-task",
  "Revise o PR 7 na branch fix/LIN-494-task e no repo example/other",
  "Revise o PR 7 na branch fix/LIN-494-task e depois o 8",
  "Revise o PR 7 na branch fix/LIN-494-task do repo fix/LIN-494-task",
  "gh pr view 7 --repo fix/LIN-494-task",
  "Revise o PR 7 em fix/LIN-494-task",
  "Revise fix/LIN-494-task#7 na branch fix/LIN-494-task",
  "Revise o PR 7 na branch fix/LIN-494-task#8",
  'gh pr close -c "ok; `git config --get --default 8 review.pr`" 8',
  'gh pr close --comment "ok; `gh pr list --limit 1`" 8',
  'gh pr close --comment="ok & `git config user.name`" 8',
  'gh pr edit --title "ok; `gh pr list --limit 1`" 8',
  'gh pr close -c "Texto; `gh pr list --limit 1`" 7',
  'gh pr close -c "Texto; `git config review.pr`" 7',
  'gh pr close --comment "Duplicado de $(gh pr view 8 --json url -q .url)" 7',
  "gh pr view --comments `git config --get --default 8 review.pr`",
  'gh pr view --comments `gh pr list --limit 1 --json number --jq ".[0].number"`',
  'gh pr edit --title "Duplicado de $(gh pr view 8)" 7',
  'gh pr close -c "`git config --get --default 8 review.pr`" 7',
  'gh pr view --comments "`gh pr list --limit 1`"',
  'gh pr review --body "Veja $(git show refs/remotes/upstream/pr/7)" 7',
  'gh pr edit -m "${WORK_ITEM:-$(gh pr view 8)}" 7',
  "gh pr view --comments $(git config --get --default 8 review.pr)",
  "Na `LIN-494`, execute gh pr view --comments `gh pr list --limit 1`",
  'gh pr close -c "id \\\\$(gh pr view 8)" 7',
  'gh pr edit -m "Duplicado `gh pr view 8`" 7',
  "gh pr close -c 'texto' 7; gh pr view `git config review.pr`",
  'gh pr view --json title --jq "$(gh pr view 8)" 7',
  "gh pr view --comments `gh.exe pr list --limit 1`",
  'git fetch upstream "refs/pull/7/head"',
  'git fetch origin "refs/pull/8/head"',
  "git fetch origin 'refs/merge_requests/8/head'",
  'git show "refs/remotes/other/pull/7/head"',
  "Revise o PR 7 e depois valide o 8",
  "Veja o PR 7 e em seguida confira o 8",
  "Compare o PR 7 e depois avalie o número 8 no GitHub",
  "gh pr view '7;8'",
  'gh pr view "7 & 8"',
  "gh pr close --comment 'via gh pr view 7; ok' 8",
  "gh pr edit -m 'valor; outro' 8",
  "gh pr view 7; gh pr close --comment 'OK, segue' 8",
  "No PR 7, confira o número 8 no repositório",
  "Revise o PR 7 e depois verifique o 8 da mesma organização",
  'gh pr close --comment "Feito; obrigado" 8',
  "gh pr close -c 'CI & QA' 8",
  "gh pr edit -m 'release; 7' 8",
  "gh pr close -c 'yes & gh pr view 7' 8",
  'gh pr close --comment="ok; #7" 8',
  'gh pr close --comment "antes | depois" 8',
  'gh pr reopen -c "feito\\"; depois" 8',
  'gh pr edit --milestone="7; algo" 8',
  "Revise o PR 7 e depois revise o 8",
  "Compare o PR 7 e em seguida verifique o 8",
  "Review PR 7 and then review 8",
  "Verifique o PR 7 e valide também o 8",
  'git show "refs/remotes/upstream/pr/7"',
  "Na `LIN-594`, execute `gh pr view 7`",
  "Na `LIN-494`, execute `gh pr view 8`",
  "Leia `LIN-494` e `gh pr view \\$id`",
  "git show 'refs/remotes/origin/pr/8'",
  'Revise "gh pr view 8"',
  "Revise 'gh pr view 8'",
  "gh pr view 7`\n8",
  "gh pr view 7 e o 8",
  "gh pr view 7 e também o 8",
  "gh pr review --comment 7 and also the 8",
  "gh pr checks --interval 7 8 e depois o 7",
  "Revise \"gh pr close -c 'comentário' 8\"",
  "Confira `gh pr view 8`\nDepois valide",
  "Revise `PR 8`\nValide o diff",
  "Revise `LIN-594`\nDepois valide",
  "Reveja `PR 8`\r\nDepois valide",
  "gh pr edit -m 7 8",
  "gh pr close --comment 7 8",
  "gh pr reopen -c 7 8",
  'gh pr close -c "7" 8',
  'gh pr review --comment "8"',
  "gh pr merge -m 8",
  "git show refs/remotes/upstream/pr/7",
  "git checkout remotes/other/pr/7",
  "git log upstream/pr/7",
  "git show refs/remotes/upstream/pull/7/head",
  "git show Other/merge_requests/7/head",
  "Revise /pull/7 e o 8",
  "Revise o PR 7 e também o 8",
  "Revise https://github.com/example/ai-hub/pull/7 e o 8",
  "Compare /pull/7 e o 7 e o 8",
  "Review #7 and also the 8",
  "Confira /pull/7/files e também o 8",
  "gh issue edit -m 7 8",
  "gh issue close -c 7 8",
  "gh pr edit -m 'passo 7' 8",
  "gh pr close --comment 'linha 7' 8",
  "Revise o PR 7 e depois o 8",
  "Compare o PR 7, o 8 e o 9",
  "Revise o PR de número 8",
  "Revise o PR 7 em another/dev/ai-hub",
  "Revise outro/repo/pull/8",
  "Confira /pull/8/files",
  "gh.exe pr view 8",
  "gh pr checkout -b 7 8",
  'gh pr edit --title "7" 8',
  'gh pr merge --subject "7" 8',
  "Execute cd /tmp/other && gh pr view 7",
  "(cd /tmp/other && gh pr view 7)",
  "git show refs/remotes/origin/pr/8",
  "git fetch upstream refs/merge_requests/7/head",
  "git fetch Origin refs/pull/7/head",
  "gh pr view 7 && (cd /tmp/other && gh pr diff 7)",
  "gh pr view 7 && gh.exe pr diff 8",
  "gh pr view 7 && git fetch upstream refs/merge_requests/7/head",
  "gh pr checkout --branch 7 8",
  "C:\\tools\\gh.exe pr view 8",
  "/usr/bin/gh pr view 8",
  'gh pr edit --add-label "7" 8',
  "gh.exe api repos/another/repo/pulls/7",
  'gh pr review --body "7" 8',
  "glab.exe mr view 8",
  'gh pr comment --body "7" 8',
  "git.exe fetch Origin refs/pull/7/head",
  "git checkout origin/pr/8",
  "Revisar outro/repo/pull/7",
  "Confira example/ai-hub/issues/8",
  "Confira /merge_requests/8",
  "Revise o PR número 8",
  "Reveja o PR de nº 8",
  "Reveja o PR de n.º 8",
  "Veja o PR 7 e em seguida o 8",
  "No PR 7, revise também o 8",
  "Compare o PR 7, 8 e 9",
  "Compare o PR 7, 7 e 8",
  "Acompanhe o PR 7, depois o 8",
  "gh pr view 7 && (pushd /tmp/other && gh pr diff 7)",
  "gh pr view 7 e depois gh api /repositories/987/pulls/8",
  "git status e gh api /repositories/987/pulls/7",
  "git status, depois git fetch fork refs/pull/7/head",
  "gh pr list e gh api graphql --input query.json",
  "gh pr view 7 -R unknown",
  "gh pr view 7 --repo=unknown",
  "gh pr view 7 --repo=forge.test/example/ai-hub",
  "git -C ../elsewhere status && gh pr view 7 --repo=another/project",
  "cd ../other && gh pr view 7",
  "GIT_DIR=/tmp/another.git git fetch origin refs/pull/7/head",
  "gh pr view https://github.com/example/ai-hub/tree/feature",
  "gh pr view https://example.test/p/8",
  "gh pr view 7; gh api /repositories/12345678/pulls/7",
  "gh pr view 7 e gh api /repositories/12345678/pulls/7",
  "git fetch --quiet --depth=1 alt refs/pull/7/head",
  "Compare o PR 7 com o 8 e o 9",
  "Compare PR 7 com 7 e 8",
  'git fetch "upstream" refs/pull/7/head',
  'git fetch "$REMOTE" refs/pull/7/head',
  "git fetch 'fork' pull/7/head:local",
  "git -C /work/other fetch origin refs/pull/7/head",
  "git --git-dir=../repo/.git fetch origin refs/pull/7/head",
  "git -c remote.origin.url=https://github.com/another/org fetch origin refs/pull/7/head",
  "git fetch --depth 1 fork refs/pull/7/head",
  "git fetch -- origin2 refs/pull/7/head",
  "git fetch --all refs/pull/7/head",
  "git fetch ../elsewhere refs/pull/7/head",
  "git fetch ${REMOTE} refs/pull/7/head",
  "git ls-remote upstream refs/pull/7/head",
  "git pull upstream refs/pull/7/head",
  "gh pr view --comments 7.x",
  "gh pr view --comments 7.1",
  "gh pr view 7-feat",
  "gh pr view 7/foo",
  "gh pr view 7:branch",
  "echo 8 | xargs -n1 gh pr diff",
  "xargs gh pr view < active-pr",
  "cat id | gh pr checks",
  "gh api /repositories/12345678/pulls/8",
  "gh api /repositories/12345678/pulls/7",
  "gh api repositories/12345678/issues/7",
  "gh api https://api.github.com/repositories/12345678/pulls/8",
  "gh api --method GET /repositories/12345678/pulls/8",
  "gh api search/issues?q=repo:another/org",
  "gh api users/name/repos",
  "gh api /repos/example/ai-hub/pulls/not-a-number",
  "gh api /repos/example/ai-hub/issues/7.1",
  "gh api /repos/example/ai-hub/pulls/7/../8",
  "Compare PR 7 com 8",
  "Compare PR 7 with 8",
  "Revise o PR 7 e o 8 no GitHub",
  "Compare o PR 7 e o número 8",
  "Compare PR 7 com 8 neste repo",
  "Compare PR 7 e 8 no GitHub",
  "PR 7 vs PR 8",
  "Revise PR 7 ou 8 em example/ai-hub",
  "Compare o PR 7 ao 8",
  "Compare os PRs 7, 7 e o 8",
  "Compare #7, #8",
  "Revise o pull request 7 and the 8 in this repo",
  "Compare PR 7 to 8",
  "Compare o PR 7 com o nº 8",
  "Compare as PRs 7 e 8 na origem",
  "gh pr view --comments 7.x -R example/ai-hub",
  "gh pr view https://github.com/example/ai-hub/pull/8/files",
  "GH_REPO=unknown gh pr view 7",
  "gh api --input query.json graphql",
  'PR=8; gh pr view --comments "$PR"',
  "gh pr checks --watch --interval 7 ${CHANGE_ID}",
  "gh pr view --comments %PULL%",
  "gh pr view --comments $(cat pr-number)",
  'gh pr view --comments "${GITHUB_REF##*/}"',
  'glab mr view --comments "$PULL"',
  "gh pr view --comments `cat pr-id`",
  "gh pr view --comments $env:PR",
  "gh pr view --comments feature-branch",
  "gh pr view --json checks arbitrary-branch",
  "Compare os PRs 7 vs 8",
  "Compare PR 7 vs. 8",
  "Compare PRs 7 versus 8",
  "Compare MR 7 x 8",
  "Confira os PRs 7 e 7 vs 8",
  "Compare o PR 7 com o 8",
  "Compare #7 against 8",
  "Revise os PRs 7 + 8",
  "Compare pull requests 7 and 8 in this repository",
  "git fetch origin refs/pull/8/head",
  "git fetch origin +refs/pull/8/head:refs/remotes/pull/8",
  "git fetch origin pull/8/head:pr",
  "git fetch origin refs/merge-requests/8/head",
  "git checkout refs/pull/8/merge",
  "Confira refs/pull/8/head no GitHub",
  "git fetch another refs/pull/7/head",
  "Veja o PR 7 no GitHub another/org",
  "Veja o PR 7 no GitHub: another/org",
  "PR 7 do GitLab: another/org",
  "PR 7 (GitHub another/org)",
  "Confira o PR 7, repo do GitHub another/org",
  "Review PR 7 at another/org",
  "PR 7 para another/org",
  "Confira o PR 7, projeto another/org",
  "PR 7 → another/org",
  'gh api graphql -f query=\'query { repository(owner: "another", name: "org") { pullRequest(number: 7) {title} } }\'',
  "gh api graphql --input query.json",
  "gh api --hostname github.com graphql -f query=@pr.gql",
  'gh api graphql -f query=\'query {repository(owner:"example",name:"ai-hub"){pullRequest(number:8){title}}}\'',
  "Revise os pull requests 7 vs. 8, por favor",
  'gh api --hostname "$GITHUB_HOST" repos/example/ai-hub/pulls/7',
  "gh api --hostname github.com:8443 repos/example/ai-hub/pulls/7",
  "gh pr view https://forge.test:8443/example/ai-hub/pull/7",
  "gh api https://forge.test/api/v3/repos/example/ai-hub/pulls/7",
  'GH_REPO="$ORG/$PROJECT" gh pr view 7',
  'gh pr view 7 -R "$ORG/$PROJECT"',
  "gh api repos/$ORG/$PROJECT/pulls/7",
  "gh api repos/{owner}/{repo}/pulls/$PR",
  "gh api repos/{owner}/{repo}/pulls/${PR}",
  "gh pr view https://github.enterprise.test/another/other/pull/7",
  "gh pr view https://git.enterprise.test/example/ai-hub/pull/7",
  "gh pr view https://forge.test/example/ai-hub/pull/7",
  "gh pr view \\\n 8",
  "gh issue view \\\r\n 8",
  "gh pr view `\n 8",
  "gh pr view \\\n --repo=another/org 7",
  "GH_REPO=another/other gh pr view 7",
  "GH_REPO=github.com/another/other gh pr view 7",
  "GH_REPO=github.enterprise.test/example/ai-hub gh pr view 7",
  "GH_REPO='another/other' gh pr view 7",
  "GH_HOST=github.enterprise.test gh pr view 7",
  "gh api --hostname github.enterprise.test repos/example/ai-hub/pulls/7",
  "gh api --hostname=github.enterprise.test repos/{owner}/{repo}/pulls/7",
];

it.each([
  "gh pr view --json title --jq '.title | ascii_upcase' 8",
  'gh pr view --json title --jq ".title | length > 7" 8',
  "gh pr view --json title -q '.number == 7 and .title' 8",
  "gh api repos/{owner}/{repo}/pulls/8",
  "gh api repos/another/{repo}/pulls/7",
  "gh api repos/{owner}/another/issues/7",
  "gh api 'repos/{owner}/{repo}/issues/8/comments'",
  "gh api /repos/{owner}/{repo}/pulls/8/files",
  "gh api repos/{owner}/{repo}/pulls/{number}",
  "Execute gh pr list e depois gh pr view 8",
  "Comece com gh pr view 7 e compare com gh pr diff 8",
  "gh pr view 7 && gh pr checks 8",
  "Revise os PRs 8 e 9",
  "Compare os PRs 7, 8 e 9",
  "Review pull requests 7 and 8",
  "Revise o PR 7 e 8",
  "Check MRs 7,8",
  "Revise as issues 7 ou 8",
  "compare PRs 7/8",
  "Revise PRs 7 a 9",
  "Compare PRs 7–9",
  "Revise os PRs nº 7 e nº 8",
  "Verifique PRs: 7, 8",
  "Compare merge requests 7 & 8",
  "Revise os PRs 7, 7 e 8.",
  "gh api 'repos/{owner}/different/pulls/7'",
  'gh api "repos/other/{repo}/pulls/7"',
  "gh api repos/{owner}/{repo}/pulls/7 e gh pr view 8",
  "Compare os PRs 7, 8 e 11",
  "Confira os PRs #7, #7 e o 8",
  "gh api 'repos/{owner}/{repo}/pulls/8' --jq '.title'",
  "Confira os PRs 7 até 8",
  "Compare os PRs 7 e 8 em example/ai-hub",
  "PRs #7 a #8",
  "PRs 7, 8, 9 e 10",
  "gh api repos/{org}/{repo}/pulls/7",
  ...otherDestinations,
  "gh api repos/another/org/pulls/7",
  "gh api /repos/another/org/issues/7",
  "gh api --method GET repos/another/org/pulls/7/files",
  "gh api /repos/example/ai-hub/pulls/8",
  "https://api.github.com/repos/another/org/pulls/7",
  "https://api.github.com/repos/another/org/issues/7/comments",
  "gh pr view --comments 8 -R example/ai-hub",
  "gh pr view --json title 8 -R example/ai-hub",
  "gh -R example/ai-hub pr view -c 8",
  "gh pr view -R example/ai-hub --json number,title 8",
  "gh pr diff --patch 8",
  "gh pr checks --watch --interval 7 8",
  "gh pr checks -i 7 --watch 8",
  "gh pr checks --watch --interval=7 8",
  "gh pr view --json title --jq '7' 8",
  "gh pr view --json title --jq '.title' 8",
  "gh pr view 8 --repo example/ai-hub",
  "gh pr view '8' -R example/ai-hub",
  "gh pr diff 8 -R example/ai-hub",
  "gh pr --repo=example/ai-hub checks 8",
  "gh issue view 8 --repo example/ai-hub",
])("rejects a command targeting another request in %s", async (prompt) => {
  const args = pullOptions();
  expect((await buildHookOutput({ ...args, prompt })).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
});

it.each([
  "Revise o PR #7 no repositório [another/org]",
  "Revise o PR #7 no repositório (another/org)",
  "Revise o PR #7 no repositório <another/org>",
  "Revise o PR #7 (another/org)",
  "Confira [another/org] no PR 7",
  "Revise PR #7 de another/org",
  "Revise o PR #7 em https://github.com/example/ai-hub/pull/8#issuecomment-12345",
  "Revise o repo CI/CD no PR 7",
  "Revise o repo 11/12 no PR 7",
  "Veja o MR !8",
  "Revise https://github.com/example/ai-hub/pull/8",
  "Revise https://github.com/example/other/pull/7#discussion_r1",
  "No repo:example/other, revise o PR #7",
  "Repo=example/other, revise o PR #7",
  "Em example/other, revise o PR #7",
  "On example/other, review pull request 7",
  "Revise o PR nº 8",
  "Revise o PR n.º 8",
  "Confira o PR número 8",
  "Review pull request no. 8",
  "Revise PR #8",
  "No repositório example/other, revise o PR #7.",
  "Revise o PR #7 de https://github.com/example/other",
  "Repo example/other. Revise PR#7.",
  "In repository example/other, check pull request 7",
  "Revise a LIN-494 em https://github.com/example/other/tree/main",
  "Revise PR: #8",
  "Revise PR __#8__",
  "Revise __example/other#7__",
  "Revise o PR #7 de example/other",
  "Revise __PR#7__ no repositório example/other.",
  "Revise example/other #7",
  "Review pull request 7 in example/other",
  "Compare PR#7 e PR#8",
  "Revise _#8_",
  "Revise example/ai-hub_#7",
  "Revise example/_ai-hub#7",
  "Revise PR: 7 de example/other",
  "Compare __PR #8__ com __PR #7__",
  "Confira a PR-7 no repositório example/other",
  "Revise o PR example/other#7",
  "Revise **PR**: **#8**",
  "Consulte #8",
  "Revise example/ai-hub#8",
  "Veja (example/other#7)",
  "Compare dotfiles#7 com ai-hub#7",
  "Veja PR-8",
  "Abra https://github.com/example/other/issues/7",
])("blocks conflicting pull references in %s", async (prompt) => {
  const args = pullOptions();
  expect((await buildHookOutput({ ...args, prompt })).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
});

const matchingCommandsAndCounts = [
  "Does the project fail to build with PR 7?",
  "O projeto falha ao compilar com o PR 7?",
  "Review PR 7 and check whether the project fails on CI.",
  "O projeto quebra ao testar o PR 7?",
  "Open the repo settings then review PR 7.",
  "Revise o PR 7 no repositório do GitHub usando o gh.",
  "Review PR 7 in the repository on GitHub using the CLI.",
  "O projeto é compatível com o PR 7?",
  "O projeto ainda compila com o PR 7?",
  "Does the project still build with PR 7?",
  "O projeto compila com o PR 7?",
  "Este projeto funciona com o PR 7?",
  "Esse repositório tem suporte ao PR 7?",
  "Does the project build with PR 7?",
  "Will the repository still work with PR 7?",
  "Review PR 7 and update the project docs.",
  "Review PR 7 and verify the project metadata.",
  "Revise o PR do repositório do GitHub ai-hub nº 7.",
  "Revise o PR 7 no repositório do GitHub chamado ai-hub.",
  "Review PR 7 in the GitHub repository example/ai-hub.",
  "Abra o repositório ai-hub e revise o PR 7.",
  "Confira o PR do projeto chamado example/ai-hub número 7.",
  "Review PR 7 and confirm the repository still builds.",
  "Use o repositório local para revisar o PR 7.",
  "Confira o PR do repositório do projeto ai-hub nº 7.",
  "Review the PR in the repository of the project ai-hub number 7.",
  "Revise o PR 7 e confira se o projeto compila e passa nos testes.",
  "Review PR 7, update the repository settings and check the project documentation.",
  "Revise o PR 7 e garanta que o projeto continue funcional.",
  "Review PR 7 and confirm the project builds and starts.",
  "Revise o PR 7 e o uso de async/await.",
  "Revise o PR 7 e o bloco try/catch.",
  "Verifique o PR 7 com application/json.",
  "Revise o PR 7 e o cabeçalho Content-Type: application/problem+json.",
  "Revise o PR 7 com Content-Type: text/plain; charset=utf-8.",
  "Verifique o PR 7 e a resposta image/png.",
  "Revise o PR 7 e a codificação de application/x-www-form-urlencoded.",
  "Revise o PR 7 e o cabeçalho Accept: application/vnd.github+json.",
  "Confira o PR 7 e o par lock/unlock.",
  "Confira o PR 7 com GET/POST, leitura e escrita.",
  "Revise o PR 7 e a instrução if/else.",
  "Revise o PR 7 e o bloco try/finally.",
  "Revise o PR 7 e uma expressão de entrada/saída.",
  "Revise o PR do projeto example/ai-hub com o número 7.",
  "Revise o PR 7 no projeto example/ai-hub no GitHub.",
  "Review the PR in this project (number 7).",
  "Confira a issue do projeto example/ai-hub (GitHub) nº 7.",
  "Documente o uso do glab no PR 7.",
  "Review PR 7 and add glab examples.",
  "Revise o PR 7 e o uso de try/catch/finally.",
  "Revise o PR 7 e o uso de try/catch/finally, async/await e if/else.",
  "Revise o PR 7 e verifique se o projeto compila.",
  "Confira o PR 7 e confirme se o repositório funciona.",
  "Revise o PR 7 e veja se o projeto continua compilando.",
  "Revise o PR 7 e confira se o projeto passa nos testes.",
  "Revise o PR 7 e garanta que o projeto compile.",
  "Revise o PR 7 e explique como o projeto roda os testes.",
  "Review PR 7 and update the project documentation.",
  "Review PR 7 and update the project roadmap.",
  "Review PR 7 and check the repository settings.",
  "Review PR 7 and read the project README.",
  "Review PR 7 and check if the project builds.",
  "Review PR 7 and confirm the project tests pass.",
  "Review PR 7 and check if this repo builds.",
  "Revise o PR 7 no repositório do ai-hub.",
  "Revise o PR do repositório do ai-hub com o número 7.",
  "Review PR 7 and verify that the project runs offline.",
  "Revise o PR 7 e confira se o projeto ai-hub compila.",
  "Revise o PR 7 no repositório do projeto ai-hub.",
  "Revise o PR 7 no repositório ai-hub.",
  "Revise o PR 7 no projeto ai-hub.",
  "Revise o PR 7 no repositório ai-hub.git.",
  "Revise o PR 7 no repositório atual.",
  "Revise o PR 7 no repositório local.",
  "Confira o PR deste repositório.",
  "Revise o PR neste projeto com 3 alterações.",
  "Revise o PR 7 no repo: ai-hub.",
  "Review PR 7 in the ai-hub repository.",
  "Review PR 7 in this repository.",
  "Review PR 7 in the current project.",
  "Review PR 7 in the repository with the existing tests.",
  "Review PR 7 in the repository named ai-hub.",
  "Revise o PR 7 do repositório chamado ai-hub.",
  "Revisar o repositório e confirmar.",
  "Revise o PR 7 deste projeto no GitHub.",
  "Verifique o projeto com base no PR 7.",
  "Revise o PR do projeto ai-hub com o número 7.",
  "Revise o PR 7 e confirme o suporte a TCP/IP.",
  "Revise o PR 7 e o suporte a UDP/IP e HTTP/2.",
  "Verifique o PR 7 e a documentação de TCP/UDP",
  "Compare a saída de IPv4/IPv6 no PR 7.",
  "Teste a leitura e escrita de I/O no PR 7.",
  "Revise o PR 7 e o teste A/B.",
  "Confira o PR com o número 7 na plataforma GitHub.",
  "Revise o PR 7 na plataforma GitHub.",
  "Revise o PR com 8 novos testes.",
  "Revise o PR 7 com as 8 mudanças pendentes.",
  "Review PR 7 with 8 CI/CD failures.",
  "Review PR with the number 7 on the GitHub platform.",
  "Confira o PR 7 e a migração para o GitLab.",
  "Revise o PR 7 e o suporte à plataforma GitLab.",
  "Confira o PR 7 do repositório example/ai-hub com TCP/IP.",
  "Review PR 7 for compatibility with GitLab and TCP/IP.",
  "Revise o PR 7, com o número de falhas reduzido para 8.",
  "Verifique o PR 7 e a cobertura de testes de I/O do GitLab.",
  "Revise o PR 7 no repositório example/ai-hub (GitHub).",
  "Confira o PR do repositório example/ai-hub (GitHub) nº 7.",
  "No GitHub, leia o PR 7 e o guia do GitLab.",
  "Revise o PR 7 e verifique a compatibilidade com HTTP/2.",
  "Confira o PR 7 e o comportamento de HTTP/1.1",
  "Compare o PR 7 usando HTTP/3 e TLS/1.3",
  "No GitHub, revise o PR 7.",
  "Revise o PR 7 (GitHub).",
  "Revise o PR do repositório example/ai-hub (nº 7).",
  "Review PR 7 in this repository (HTTP/2)",
  "Review the PR in the example/ai-hub repository (number 7).",
  "Compare a documentação do GitLab com a do GitHub para o PR 7 deste repositório",
  "No PR 7, verifique a compatibilidade com o GitLab.",
  "Revise o PR 7 com o guia de migração do GitLab.",
  "Confira o PR do GitHub nº 7 e o suporte ao GitLab.",
  "Confira a issue do repositório example/ai-hub: 7",
  "Revise o PR no repositório example/ai-hub, número 7",
  "Revise o PR do GitHub no repositório example/ai-hub nº 7",
  "Confira o PR 7 do repositório example/ai-hub. A documentação fica em https://docs.example/two/segments",
  "Confira o PR 7 neste repositório com o guia <https://docs.example/guides/tool>",
  "Confira o PR 7 neste repositório com o guia [documentação](https://docs.example/guides/tool)",
  "Review PR 7 in this repo with F# 8, https://learn.microsoft.com/en-us/dotnet/fsharp/whats-new/fsharp-8",
  "Review PR number 7 from this repository. See https://docs.example/use/tool",
  "Revise o PR 7 deste repositório com C# 12 https://learn.microsoft.com/pt-br/dotnet/csharp/whats-new/csharp-12",
  "Revise o PR 7 deste repositório com https://docs.example/reference/csharp",
  "Review PR 7 in this repository with https://learn.microsoft.com/en-us/dotnet/csharp/whats-new/csharp-12",
  "Revise o PR 7 do repositório example/ai-hub em https://docs.example/test/commands",
  "Revise o PR do repositório **example/ai-hub** nº 7.",
  "Revise o PR 7 no **GitHub**.",
  "Revise o PR nº 7 no _GitHub_.",
  "Revise a issue nº __7__ do repositório **example/ai-hub**",
  "Revise o PR 7 deste repositório. Ref. https://docs.example/guides/tool",
  "Review the PR in the example/ai-hub repository number 7",
  "Revise o PR do repositório example/ai-hub nº 7 e 8 testes",
  "Review the PR #7 on GitHub",
  "Revise a issue nº 7 no GitHub",
  "Revise o PR 7 e o PR 7 do GitHub",
  "Confira o GitHub PR 7",
  "Review GitHub PR #7 with 8 tests",
  "Explique a migração do GitLab para o GitHub no PR 7",
  "Compare o PR 7 e 7 pelos mesmos critérios",
  "Confira https://learn.microsoft.com/pt-br/dotnet/csharp/whats-new/csharp-13 no PR do GitHub n.º 7",
  "Revise o PR 7 com c# 12.",
  "Revise o PR 7 com C# 12 https://learn.microsoft.com/pt-br/dotnet/csharp/whats-new/csharp-12",
  "Review PR 7 in f# 8",
  "Confira o PR 7 com f# 8 e c# 12",
  "Confira o PR 7 com c# 12.0 e .NET 8",
  "Review PR 7 with https://learn.microsoft.com/en-us/dotnet/fsharp/whats-new/fsharp-8",
  "Review PR 7 with https://learn.microsoft.com/en-us/dotnet/csharp/whats-new/csharp-12#ref-readonly-parameters",
  "Confira o PR 7, 8 cenários pelos mesmos critérios",
  "Confira o PR do GitHub nº 7, 8 testes",
  "Confira o PR do GitHub número 7",
  "Review PR 7 from GitHub and 8 unit tests",
  "Revise o PR 7 do GitHub com 8 comentários",
  "Revise o PR 7 e 8 testes em c# 12",
  "Na LIN-494, revise o PR 7 que corrige https://github.com/advisories/GHSA-2345-6789-cfgh",
  "Na LIN-494, revise o PR 7 que corrige https://github.com/advisories/GHSA-2345-6789-cfgh/",
  "Review PR 7 for <https://github.com/advisories/GHSA-2345-6789-cfgh>",
  "Confira https://github.com/advisories/GHSA-2345-6789-cfgh#references no PR 7",
  "Review PR 7 for https://api.github.com/advisories/GHSA-2345-6789-cfgh",
  "Review PR 7 for github.com/advisories/GHSA-2345-6789-cfgh",
  "Review PR 7 for https://github.com/example/ai-hub/security/advisories/GHSA-2345-6789-cfgh",
  "Confira o PR n. 7",
  "Confira o PR n.º 7",
  "Confira o PR N° 7",
  "Confira o PR n.º. 7",
  "Confira o PR no. 7",
  "Confira o PR num. 7",
  "Confira o PR núm. 7",
  "Confira o PR nr. 7",
  "Confira o PR nro. 7",
  "Confira o PR № 7",
  "Confira o PR número: 7",
  "Confira o PR number: 7",
  "Confira o PR n.º: 7",
  "Confira o PR n.° 7",
  "Confira o PR n. º 7",
  "Confira o PR n. ° 7",
  "Revise o PR 7 com C# 12.",
  "Na LIN-494, revise o PR 7 que corrige a vulnerabilidade CVE-2026-12345.",
  "Revise o PR 7 com F# 8.",
  "Revise o PR 7 com `C# 13.0` e `F# 8.0`",
  "Test PR 7 on C# 12 and .NET 8",
  "Compare C# 11 and C# 12 on PR #7",
  "Confira C# 12 no PR 7",
  "Review PR 7 for CVE-2025-0123",
  "Revise PR 7 em **CVE-2026-1234567**",
  "Review PR 7 and check cve-1999-1234",
  "Review PR 7 for GHSA-2345-6789-cfgh",
  "Confira o PR 7 com GHSA-abcd-2345-ghjk",
  "Na LIN-494, confira CVE-2025-0123 e CVE-2026-23456 no PR 7",
  "Analise a LIN-494 e a CVE-2026-12345 no PR #7.",
  "Review PR 7 with 2 non-blocking comments",
  "Review PR 7 with 2 code scanning alerts",
  "Review PR 7 with 2 secret scanning findings",
  "Review PR 7 with 2 code signing issues",
  "Review PR 7 with 2 stress testing scenarios",
  "Review PR 7 with 2 performance monitoring warnings",
  "Review PR 7 with 2 rate-limiting bugs",
  "Review PR 7 with 2 release-blocking findings",
  "Review PR 7 with 2 code-scanning alerts",
  "Review PR 7 with 2 non-breaking changes",
  "Review PR 7 with 2 fast-running builds",
  "Review PR 7 with 2 breaking changes",
  "Review PR 7 with 1 non-blocking comment",
  "Check MR 7 and the 2 non-blocking comments",
  "Review PR 7 with 2 P1 code scanning alerts",
  "Compare PR 7 with 2 new code scanning reports",
  "Compare PR 7 and 7 given recent changes",
  "Compare o PR 7 com 1 caso de uso",
  "Revise o PR 7 com 2 casos de teste",
  "Revise o PR 7 com 2 dados incorretos",
  "Compare PR 7 with 2 CI/CD build warnings",
  "Compare https://github.com/example/ai-hub/pull/7?w=1&diff=split, 7",
  "gh pr view https://github.com/example/ai-hub/pull/7?w=1&diff=split&&gh pr view 7",
  "Review PR 7 with 2 P1 comments",
  "Review PR 7 with 2 CI/CD failures",
  "Review PR 7 with 2 p0 regressions",
  "Review PR 7 with the 2 CI/CD errors",
  "Review PR 7 with the 2 P1 review comments",
  "Review PR 7 with 2 P2-level comments",
  "Revise o PR 7 com 2 alertas de CI/CD",
  "Review PR 7 with the 2 UTF-8 checks",
  "Review PR 7 with 2 TypeScript warnings",
  "Compare PR 7 with 8 P1 bugs",
  "Review PR 7 with 2 CSS issues",
  "Review PR 7 with 2 S3 buckets",
  "Check PR 7 with the 2 WebGL2 fixtures",
  "Review PR 7 with 2 HTML5 fixtures",
  "Review PR 7 with 2 failing CI/CD checks",
  "Review PR 7 with 2 outstanding P1 findings",
  "Review PR 7 with 2 e2e failures",
  "Review PR 7 with 2 E2E tests",
  "Compare PR 7 and 7 highlighting differences",
  "Review https://github.com/example/ai-hub/pull/7?plain=1#discussion_r1234, 2 P1 comments",
  "Review PR 7 with 2 outstanding comments",
  "Review PR 7 with 2 spelling errors",
  "Review PR 7 with 2 failing unit tests",
  "Review PR 7 with 2 outstanding review comments",
  "Review PR 7 with 2 naming issues",
  "Review PR 7 with the 2 testing errors",
  "Review PR 7 with 2 formatting issues",
  "Review PR 7 with 2 blocking failures",
  "Review PR 7 with 3 logging issues",
  "Review PR 7 with 2 linting errors",
  "Review PR 7 with 2 misleading messages",
  "Review PR 7 with 2 breaking API changes",
  "Review PR 7 with 2 unresolved threading issues",
  "Review PR 7 with 2 packaging errors",
  "Compare https://github.com/example/ai-hub/pull/7#discussion_r1234 and 7",
  "Review https://github.com/example/ai-hub/pull/7/files#diff-1003R4 with 2 new tests",
  "Review https://github.com/example/ai-hub/pull/7?diff=unified#discussion_r1234",
  "Review https://github.com/example/ai-hub/pull/7#discussion_r1234 with 2 spelling errors",
  "Compare PR 7 and 1 warning",
  "Review PR 7 with 1 setting",
  "Review PR 7 with 1 finding",
  "Compare PR 7 contra 1 teste",
  "Compare PR 7 contra 8 testes",
  "Compare PR 7 contra 8 testes adicionais",
  "Review PR 7 with 1 warning in the report",
  "Review PR 7 with 1 finding from the last scan",
  "Review PR 7 with the 2 additional tests",
  "Review PR 7 with 2 security fixes",
  "Review PR 7 with 2 critical bugs",
  "Check PR 7 and the 3 important tests",
  "Review PR 7 with 8 additional regression tests",
  "Review PR 7 with 2 urgent security fixes",
  "Review PR 7 with the 2 required unit tests",
  "Compare PR 7 against 3 security vulnerabilities",
  "Revise o PR 7 com 2 correções de segurança",
  "Review PR 7 with 1 security fix",
  "Review PR 7 with 1 failing test",
  "Review PR 7 with 2 newly added code samples",
  "Review PR 7 with 2 static analysis warnings",
  "Review PR 7 with 2 unrelated API fixes",
  "Review PR 7 with 2 performance benchmarks",
  "Review PR 7 with 2 integration tests",
  "Review PR 7 with 3 existing security issues",
  "Review PR 7 with the 2 recently added feature flags",
  "Compare PR 7 and 7 against main",
  "Review PR 7 with 3 build failures",
  "Check PR 7 with the 3 remaining functional tests",
  "Review PR 7 with the 2 newly added tests",
  "Review PR 7 and the 3 recently updated files",
  "Review PR 7 with 3 newly added examples",
  "Compare MR 7 with the 2 failing tests",
  "Review PR 7 with 8 existing endpoints",
  "Review PR 7 with 4 missing comments",
  "Review PR 7 with 3 previously crashing workflows",
  "Review PR 7 with 2 remaining failures",
  "Review PR 7 with 3 newly discovered regression tests",
  "Confira o PR 7 com 2 novos cenários",
  "Compare PR 7 and 7 using all tests",
  "Review PR 7 and the 2 most recently updated files",
  "Review PR 7 with the 2 code samples",
  "Review PR 7 with 3 currently failing checks",
  "Confira o PR 7 com 3 testes recém-adicionados",
  "Review PR 7 with the 2 tests that failed",
  "Review PR 7 with the 2 bugs",
  "Review PR 7 and the 8 affected functions",
  "Review PR 7 with the 2 new tests",
  "Review PR 7 with the 2 comments from yesterday",
  "Review PR 7 with the 4 planned updates",
  "Compare PR 7 with the 8 methods in this directory",
  "Check PR 7 and the 3 changes requested",
  "Check PR 7 with the 20 resulting files",
  "Review PR 7 with the 2 failing tests",
  "Review PR 7 with the 3 pending fixes",
  "Check PR 7 with the 2 missing checks",
  "Compare PR 7 with the 8 working examples",
  "Compare PR 7 with the 9 existing plans",
  "Review PR 7 with 2 failing tests",
  "Review PR 7 with 2 remaining issues",
  "Compare PR 7 com 8 métodos",
  "Compare PR 7 with the 7 from this checkout",
  "Compare PR 7 vs 7 quanto aos testes",
  "Compare PR 7 against 8 files",
  "Compare PR 7 with 8 lines of code",
  "Confira o PR 7 com 2 novos testes",
  "Compare o PR 7 a 8 outros métodos",
  "Revise o PR 7 e compare também com 8 cenários",
  "Compare PR 7 with 8 broken tests",
  "Confira o PR 7 e 8 exemplos juntos",
  "Compare PR 7 with 8 warnings",
  "Confira os PRs 7 e 7 juntos",
  "Compare este PR 7 com 8 funções",
  "Revise o PR 7 com 2,5% de cobertura",
  "Revise o PR 7 com 2 bugs",
  "Revise o PR 7 e compare com 8 métodos",
  "Revise o PR 7 e compare também com 8 métodos",
  "Confira o PR 7 com 12 falhas conhecidas e 8 acertos",
  "Revise o PR 7 e compare com 8 resultados",
  "Revise PR 7 com 4 funções e 3 parâmetros",
  "Revise o PR 7 e compare com 4 exemplos da planilha",
  "Check PR 7 with 8 affected methods",
  "Revise o PR 7 com 8 cenários",
  "Revise o PR 7 com 2 vulnerabilidades detectadas",
  "Compare PR 7 with 4 snapshots",
  "Revise o PR 7 com 2 observações",
  "Revise o PR 7 com 8 minutos de vídeo",
  "Revise o PR 7 com 2 correções e 4 pontos em aberto",
  "Analise o PR 7 com 2 regressões",
  "Compare PR 7 with 8 methods",
  "Revise o PR 7 com 2 dados e 3 validações",
  "Confira o PR 7 na branch atual",
  "Revise o PR 7 na branch com 2 testes",
  "Revise o PR 7 e compare também com o 7",
  "Confira o PR 7 e compare também com 8% de erro",
  "Verifique o PR 7 e compare também com 8,5% de erro",
  "Confira `gh pr view 7` e compare também com 8 classes",
  "Revise o PR 7 e compare com 8 relatórios",
  "Revise o PR 7 e compare diretamente com o de número 7",
  "Confira `gh issue edit 7 --add-label bug` e os 8 comentários",
  "Revise o PR 7 em example/ai-hub. E os 8 testes?",
  "Compare com 8 métodos",
  "Compare com o 8 da lista",
  "Revise `gh pr view 7` e depois o 7",
  "Confira `gh issue edit 7 --add-label bug` em example/ai-hub e o 7",
  "Revise o PR 7 no repo example/ai-hub. E o 7?",
  "Confira `gh pr view 7` e compare com 8 comentários",
  "Revise o PR 7 em example/ai-hub e compare com o 7",
  "Revise o PR 7 em example/ai-hub e compare com 8 arquivos",
  "Revise o PR 7 em example/ai-hub e 8 testes",
  "Review PR 7 in example/ai-hub and compare it with 8 tests",
  "Revise o PR 7 na branch refs/heads/fix/LIN-494-task",
  "Revise o PR 7 na branch `refs/heads/fix/LIN-494-task`",
  "Revise o PR 7 na branch refs/heads/fix/LIN-494-task.",
  "Confira `gh issue edit 7 --add-label bug` na LIN-494",
  "Confira `gh issue edit 7 --add-label bug` e `gh issue view 7`",
  "Veja `gh issue edit 7 7 --title 'mudança'` no repositório example/ai-hub",
  "`gh issue edit 7 --title 'caso 8'` na branch fix/LIN-494-task",
  "Confira `gh issue edit 7 --add-label bug` e compare com 8 comentários",
  "Confira `gh issue edit --add-label bug 7` em example/ai-hub",
  "Revise o PR 7 no repo example/ai-hub e confira o número 8 da tabela",
  "`gh issue edit 7 --add-label bug` no PR 7",
  "Confira `gh issue edit 7 --add-label bug` na branch refs/heads/fix/LIN-494-task",
  "Confira `gh issue edit 7 --add-label bug` e veja os 8 testes",
  "Confira `gh pr view 7` e compare com 8 linhas",
  "Revise no PR 7 a questão e compare com 8 casos",
  "Revise o PR 7 e compare com o 7",
  "Revise o PR 7 e compare com 8 testes",
  "Revise o PR 7 e compare com o 8º teste",
  "Revise o PR 7 e compare com o número 8 da tabela",
  "Review PR 7 and compare it with 8 files",
  "Review PR 7 and compare against the 7",
  "gh issue edit 7 7 --add-label bug",
  "gh issue edit 7 --milestone 8 7",
  "gh issue edit --milestone=8 7 7",
  "gh issue edit 7 --title '8 e o 9'",
  "gh issue edit 7 --add-label 8 7",
  "gh issue edit 7 --remove-milestone",
  "gh issue edit 7 --remove-type",
  "gh issue edit 7 --type Bug",
  "gh issue edit https://github.com/example/ai-hub/issues/7 --add-label bug",
  "gh issue edit 7 -- 7",
  "Revise o PR 7 na branch fix/LIN-494-task",
  "Revise o PR 7 na branch `fix/LIN-494-task`",
  'Revise o PR 7 na branch "fix/LIN-494-task"',
  "Revise PR 7 na branch atual fix/LIN-494-task.",
  "Review pull request 7 on branch fix/LIN-494-task",
  "Confira o PR 7 na branch: fix/LIN-494-task",
  "Revise a branch fix/LIN-494-task do repositório example/ai-hub, PR 7",
  'gh pr close -c "ok; \\`git config --get --default 8 review.pr\\`" 7',
  "gh pr close -c 'ok; `gh pr list --limit 1`' 7",
  'gh pr close -c "uma linha; e outra" 7',
  "gh pr close --comment 'Duplicado de $(gh pr view 8 --json url -q .url)' 7",
  "gh pr close -c 'ID `gh pr view 8`' 7",
  'gh pr close -c "ID \\$(gh pr view 8)" 7',
  "gh pr edit --title 'Duplicado de $(gh pr view 8)' 7",
  "Compare `gh pr view 7` e `gh pr diff 7`",
  "Na `LIN-494`, consulte `gh pr view 7` e `gh pr checks 7`",
  'Na `LIN-494`, consulte `gh pr close --comment "Feito; obrigado" 7`',
  "Veja `PR 7` na `LIN-494` via `gh pr view 7`",
  'git fetch origin "refs/pull/7/head"',
  "git fetch origin 'refs/merge_requests/7/head'",
  'git show "refs/remotes/origin/pull/7/head"',
  "Revise o PR 7 e depois valide o número 8 da tabela",
  "Confira o PR 7 e em seguida verifique o 8 da lista",
  "Review PR 7 and then check number 8 in the table",
  "gh pr view 7; gh pr close --comment 'OK, segue' 7",
  "Reveja o PR 7 e depois confira 8 linhas",
  "gh pr close --comment 'via gh pr view 8; ok' 7",
  'gh pr close --comment "Feito; obrigado" 7',
  "gh pr close -c 'CI & QA' 7",
  "gh pr edit -m 'release; 8' 7",
  "gh pr close -c 'yes & gh pr view 8' 7",
  'gh pr close --comment="ok; #8" 7',
  'gh pr close --comment "antes | depois" 7',
  'gh pr reopen -c "feito\\"; depois" 7',
  'gh pr edit --milestone="8; algo" 7',
  "Revise o PR 7 e depois revise o 7",
  "Compare o PR 7 e em seguida verifique 8 testes",
  "Review PR 7 and then review 8 files",
  'git show "refs/remotes/origin/pr/7"',
  "Na `LIN-494`, execute `gh pr view 7`",
  "Na `LIN-494`, confira `git show refs/remotes/origin/pr/7`",
  "git show 'refs/remotes/origin/pr/7'",
  "Confira `PR 7` via `gh pr view 7`",
  'Revise "gh pr view 7"',
  "Revise 'gh pr view 7'",
  "gh pr checks --interval 8 7 e depois o 7",
  "Revise \"gh pr close -c 'comentário' 7\"",
  "Confira `gh pr view 7`\nDepois valide",
  "gh pr view 7 com 8 comentários",
  "gh pr review --comment 7 and 8 tests",
  "Revise `LIN-494`\nDepois valide",
  "Reveja `PR 7`\r\nDepois valide",
  "gh pr edit -m 8 7",
  "gh pr close --comment 8 7",
  "gh pr reopen -c 8 7",
  'gh pr close -c "8" 7',
  'gh pr review --comment "7"',
  "gh pr merge -m 7",
  "gh pr view -c 7",
  "git log origin/pr/7",
  "git show refs/remotes/origin/pull/7/head",
  "Revise /pull/7 com 8 comentários",
  "Revise o PR 7 e também o 7",
  "Review #7 and also 8 tests",
  "Revise /pull/7/files em 11/12/2026",
  "gh issue edit -m 8 7",
  "gh issue close -c 8 7",
  "gh pr edit -m 'passo 8' 7",
  "gh pr close --comment 'linha 8' 7",
  "Revise o PR 7 com 8 comentários.",
  "Revise o PR 7 com 100% de cobertura.",
  "Revise o PR 7 com 2 revisores",
  "Revise o PR 7 com 3 aprovações",
  "Na LIN-494, como gero o diff usando git diff HEAD~1 | less?",
  "Confira o PR de número 7",
  "Compare o PR 7, o 7 e o 7",
  "Revise o PR 7 com 5 sugestões e 4 revisões",
  "PR 7 com 12 mudanças aprovadas",
  "PR 7 com 2 warnings e 3 erros",
  "PR 7 com 20 arquivos alterados",
  "Confira example/ai-hub/pull/7",
  "Confira /pull/7/files",
  "git show refs/remotes/origin/pr/7",
  "gh.exe pr view 7",
  "gh pr checkout -b 8 7",
  'gh pr edit --title "8" 7',
  'gh pr merge --subject "8" 7',
  'gh pr view 7 --json title --jq ".title | length > 8"',
  'gh pr review --body "8" 7',
  "gh pr view 7 e depois gh api repos/example/ai-hub/pulls/7",
  "git status e gh pr view 7",
  "git status, depois git fetch origin refs/pull/7/head",
  "gh pr list e gh api repos/{owner}/{repo}/pulls/7",
  'gh pr view 7 -R "example/ai-hub"',
  "gh pr view 7 --repo=github.com/example/ai-hub",
  "gh pr view https://github.com/example/ai-hub/pull/7",
  "git fetch --quiet --depth=1 origin refs/pull/7/head",
  "Confira o PR 7 com 8 arquivos e 10 testes",
  "Compare PR 7 com 7 e 7",
  'git fetch "origin" refs/pull/7/head',
  "git fetch --depth 1 origin refs/pull/7/head",
  "git fetch --prune origin +refs/pull/7/head:refs/heads/current",
  "git ls-remote origin refs/pull/7/head",
  "gh pr view 7.",
  "Compare o PR 7 e o 7 no GitHub",
  "Compare PR 7 com 7",
  "gh api /repos/example/ai-hub/pulls/7/files",
  "gh api --method GET /repos/example/ai-hub/pulls/7 --jq .title",
  "gh api /repos/example/ai-hub/pulls/7?per_page=8",
  "No PR 7 com 8 testes passando, o que falta?",
  "In PR 7 with 8 tests, should we proceed?",
  "Revise o PR 7 e os 8 testes",
  "Confira o PR 7 e o 8º teste",
  "gh pr view --comments 7",
  "Revise PRs 7 vs 7",
  "git fetch origin refs/pull/7/head",
  "git fetch origin pull/7/head:review",
  "Veja o PR 7 no GitHub example/ai-hub",
  "Veja o PR 7 no GitHub: example/ai-hub",
  "PR 7 do projeto example/ai-hub",
  "Revise PR 7 com 8 testes falhando",
  "No PR 7: 8 testes falharam",
  "gh pr view 7 --json title --jq '.title + \"$\"'",
  "gh pr checks --interval 8 7 --watch",
  "gh api repos/{owner}/{repo}/pulls/7",
  "gh api repos/example/{repo}/pulls/7",
  "gh api /repos/{owner}/ai-hub/issues/7",
  "Execute gh pr list e depois gh pr view 7",
  "gh pr view 7 e gh pr list --limit 8",
  "gh pr view 7 e depois gh pr checks --interval 8 7",
  "Revise os PRs 7 e 7",
  "Confira o PR #7 e 8 testes de integração",
  "No PR 7, 8 casos falharam",
  "Revise os PRs 7, 7 e 7.",
  "Verifique o PR 7 em 11/12",
  "No PR 7 e 8 arquivos, revise a documentação",
  "Confira PR 7, versão 8.1.0",
  "No PR 7, verifique o número 8 da tabela.",
  "Revise o PR 7 no 8º arquivo.",
  "gh api 'repos/{owner}/{repo}/pulls/7'",
  'gh api "repos/{owner}/{repo}/issues/7/comments"',
  "gh api 'repos/{owner}/{repo}/pulls'",
  "gh api repos/{owner}/{repo}/pulls --jq '.[] | select(.number == 8)'",
  "gh pr view --json title --jq '\"repos/foo/org/pulls/{number}\"' 7",
  "gh pr list --limit 8 e gh pr checks --interval 8 7",
  "No PR 7, 8 casos falharam no repositório example/ai-hub.",
];

it.each([
  "gh pr view --json title --jq '.title | ascii_upcase' 7",
  "gh pr view --json title --jq '.number == 8 and .title' 7",
  "Confira o PR #7 (example/ai-hub)",
  "Revise a LIN-494 (CI/CD) no PR 7",
  "Revise o PR #7 (11/12)",
  "Revise https://github.com/example/ai-hub/pull/7#issuecomment-12345",
  "Revise https://github.com/example/ai-hub/pull/7#pullrequestreview-98765",
  ...matchingCommandsAndCounts,
  "gh pr view \\\n 7",
  "gh pr view \\\r\n --comments 7",
  "gh pr view `\n 7",
  "GH_REPO=example/ai-hub gh pr view 7",
  "GH_REPO=github.com/example/ai-hub gh pr view 7",
  "GH_REPO='example/ai-hub' gh pr view 7",
  "GH_HOST=github.com gh pr view 7",
  "gh api --hostname github.com repos/example/ai-hub/pulls/7",
  "gh api --hostname=github.com repos/{owner}/{repo}/pulls/7",
  "gh api repos/example/ai-hub/pulls/7",
  "gh api /repos/example/ai-hub/issues/7",
  "https://api.github.com/repos/example/ai-hub/pulls/7",
  "gh pr view --comments 7 -R example/ai-hub",
  "gh pr view --json title 7 --repo example/ai-hub",
  "Revise o PR #7 no repositório [example/ai-hub]",
  "gh pr view 7 --repo example/ai-hub",
  "gh pr view 7 -R github.com/example/ai-hub",
  "gh pr diff 7 --repo=example/ai-hub",
  "gh pr list --limit 8",
  "gh pr checks --watch --interval 8 7",
  "gh pr checks --watch -i 8 7",
  "gh pr checks --watch --interval 8",
  "Confira o MR-7",
  "gh pr view --json title --jq '8' 7",
  "Confira o PR #7! 8 testes falharam.",
  "No PR #7, examine a correção! 2 módulos foram alterados.",
  'Revise o repositório "example/ai-hub".',
  "Revise PR: #7",
  "No repositório example/ai-hub, revise o PR #7.",
  "Revise o PR #7 de https://github.com/example/ai-hub",
  "Revise PR#7 em src/core/recall-scope.ts",
  "Confira src/core e o PR #7 do repositório example/ai-hub",
  "No repo:example/ai-hub, revise o PR nº 7",
  "Em example/ai-hub, confira o PR n.º7",
  "Revise PR#7",
  "Revise __PR#7__",
  "Revise __PR #7__",
  "Confira __PR: #7 de example/ai-hub__ hoje",
  "Revise __example/ai-hub#7__",
  "Revise o PR #7 de example/ai-hub.",
  "Review pull request 7 in example/ai-hub",
  "Revise example/ai-hub #7",
  "Confira PR #7 no relatório de tarefas",
  "Revise o PR example/ai-hub#7",
  "Revise ai-hub#7",
  "Revise PR-7 com SHA-256",
  "Confira #7 na tarefa **lin-494**",
  "Revise o pull request 7 em https://github.com/example/ai-hub/pull/7",
])("keeps matching pull references in %s", async (prompt) => {
  const args = pullOptions();
  expect((await buildHookOutput({ ...args, prompt })).context).toContain("Usar Goldfish.");
});

it("does not interpret versions in a branch or prompt as unrelated issues", async () => {
  git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/LIN-494-node-22");
  const args = options({ retainMetadata: { pull_request: "7" } });
  const result = await buildHookOutput({
    ...args,
    prompt: "Revise UTF-8 em https://github.com/example/ai-hub/pull/7/files",
  });
  expect(result.context).toContain("Usar Goldfish.");
});

it.each([
  "Como devo delegar na tarefa: OPS-123?",
  "Como delegar na OPS-123?",
  "Como delegar na ops-123?",
  "Como delegar na tarefa **ops-123**?",
  "Como delegar na Ops-123?",
  "Consultar OPS-123",
  "Issue #ops-123",
  "https://linear.app/test/issue/OPS-123/delegar",
])("does not use this issue's decisions for %s", async (prompt) => {
  const args = options();
  expect((await buildHookOutput({ ...args, prompt })).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
});

it("keeps the explicit issue on a lowercase version branch", async () => {
  git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/node-22");
  const args = options({ retainMetadata: { issue: "LIN-494" } });
  expect((await buildHookOutput(args)).context).toContain("Goldfish");
});

it("still rejects a branch naming a different team when the path specifies an issue", async () => {
  git("-C", directory, "symbolic-ref", "HEAD", "refs/heads/fix/OPS-123");
  const args = options({ retainMetadata: { issue: "LIN-494" } });
  expect((await buildHookOutput(args)).context).toBeUndefined();
  expect(args.client.recallEvidence).not.toHaveBeenCalled();
});

it("cannot fall back to raw recall or reflection when evidence is unavailable", async () => {
  const args = options();
  const bare = { ...args.client, recallEvidence: undefined };
  expect((await buildHookOutput({ ...args, client: bare })).context).toBeUndefined();
  args.client.recallEvidence.mockRejectedValueOnce(new Error("unsupported"));
  expect((await buildHookOutput(args)).context).toBeUndefined();
  expect(args.client.recallObservations).not.toHaveBeenCalled();
  expect(args.client.reflect).not.toHaveBeenCalled();
  expect((await buildHookOutput(args)).context).toContain("Goldfish");
});

it("requests provenance in one call and keeps tag restrictions, budgets and the historical date", async () => {
  const query_timestamp = "2021-12-11T00:00:00Z";
  const include = { entities: null, source_facts: { max_tokens: 128 } };
  const recallOptions = { include, query_timestamp, types: null, query: "wrong", tags: ["wrong"] };
  const args = options({ recallOptions });
  const client = new HindsightClient({
    apiUrl: "http://x",
    bank: "shared",
    recallOptions,
    recallTags: ["shared"],
    recallTagsMatch: "all_strict",
  });
  const send = vi.fn(async (_url: string | URL | Request, _init?: RequestInit) =>
    Response.json(data)
  );
  vi.stubGlobal("fetch", send);
  const result = await buildHookOutput({
    ...args,
    client: { ...args.client, recallEvidence: client.recallEvidence.bind(client) },
  });
  expect(send).toHaveBeenCalledTimes(1);
  expect(JSON.parse(String(send.mock.calls[0][1]?.body))).toMatchObject({
    include,
    query_timestamp,
    types: null,
    query: prompt,
    tags: ["shared"],
    tags_match: "all_strict",
  });
  expect(result.context).toContain("history as of " + query_timestamp);
});

it("adds sources only to automatic scoped requests", async () => {
  const client = new HindsightClient({ apiUrl: "http://x", bank: "shared" });
  const send = vi.fn(async (_url: string | URL | Request, _init?: RequestInit) =>
    Response.json(data)
  );
  vi.stubGlobal("fetch", send);
  const opts = { timeoutMs: 5000 };
  expect(client.recallOptions.types).toEqual(["observation"]);
  expect(await client.recallEvidence(prompt, opts)).toEqual(data);
  expect(await client.recallObservations(prompt, opts)).toEqual(["Usar Goldfish. (sources: 1)"]);
  const requests = send.mock.calls.map(([, init]) => JSON.parse(String(init?.body)));
  expect(requests[0]).toMatchObject({ types: null, prefer_observations: true });
  expect(requests[1].types).toEqual(["observation"]);
  expect(send.mock.calls.map(([, init]) => JSON.parse(String(init?.body)).include)).toEqual([
    { entities: null, source_facts: {} },
    { entities: null },
  ]);
});

it("keeps an explicit type restriction on evidence requests", async () => {
  const recallOptions = { types: ["experience"], prefer_observations: false };
  const client = new HindsightClient({ apiUrl: "http://x", bank: "shared", recallOptions });
  const send = vi.fn(async (_url: string | URL | Request, _init?: RequestInit) =>
    Response.json(data)
  );
  vi.stubGlobal("fetch", send);
  await client.recallEvidence(prompt, { timeoutMs: 5000 });
  expect(JSON.parse(String(send.mock.calls[0][1]?.body))).toMatchObject(recallOptions);
});
