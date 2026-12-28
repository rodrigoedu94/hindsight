import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("./git-layout", () => ({ probeGitLayout: vi.fn() }));

import {
  BankResolutionError,
  deriveBankId,
  deriveBankIdOrSkip,
  isOptedIn,
  meetsGitRepoRequirement,
} from "./bank";
import { probeGitLayout } from "./git-layout";
import { resolveConfig, resolveSessionBank } from "./config";
import { canResumeTranscript } from "./session-destination";
import { HindsightClient } from "./hindsight";
import { syncHarnessSession } from "./live-entry";

const mockProbe = vi.mocked(probeGitLayout);

function resolvedLayout(main: string, worktreeRoot = main) {
  return { status: "resolved", commonDir: join(main, ".git"), worktreeRoot, bare: false } as const;
}

/**
 * #3950: a probe that FAILS is not a probe that says "no repository here". Reading the two the
 * same way is what silently retained a linked worktree's session into `coding-agent::<repo>-wt1`,
 * a bank nobody ever reads back, permanently and with no log line.
 */
describe("a git probe that could not complete", () => {
  const WORKTREE = "/home/me/dev/myrepo-wt1";
  let diagDir: string;

  beforeEach(() => {
    mockProbe.mockReturnValue({ status: "failed", reason: "EAGAIN" });
    diagDir = mkdtempSync(join(tmpdir(), "hs-diag-"));
    process.env.HINDSIGHT_DIAG_FILE = join(diagDir, "diag.jsonl");
  });

  afterEach(() => {
    rmSync(diagDir, { recursive: true, force: true });
    delete process.env.HINDSIGHT_DIAG_FILE;
    vi.unstubAllEnvs();
    vi.clearAllMocks();
  });

  it("does not borrow another checkout's identity after a failed probe", () => {
    const first = join(diagDir, "approved");
    mockProbe.mockImplementation((cwd) =>
      cwd === first ? resolvedLayout(first) : { status: "failed", reason: "EIO" }
    );
    const config = { optInOnly: true, mapPathToBank: { [first]: "private" } };
    expect(deriveBankIdOrSkip(config, diagDir, "codex", first)).toBeNull();
  });

  it("never drops a checkout's path policy when its config is unreadable", () => {
    vi.stubEnv("TMPDIR", diagDir);
    const main = join(diagDir, "main");
    const cfg = resolveConfig({
      bankId: "pinned",
      apiUrl: "https://local.invalid",
      paths: { [main]: { disabled: true } },
    });
    const location = { harness: "codex", cwd: WORKTREE, sessionId: "linked" };
    mockProbe.mockReturnValue({ status: "failed", reason: "EACCES" });
    expect(resolveSessionBank(cfg, location)).toBeNull();
    mockProbe.mockReturnValue(resolvedLayout(main, WORKTREE));
    expect(resolveSessionBank(cfg, location)?.cfg.disabled).toBe(true);
  });

  it("keeps a worktree out of the default bank if its checkout mapping cannot be determined", () => {
    vi.stubEnv("TMPDIR", diagDir);
    const main = join(diagDir, "main");
    const cfg = resolveConfig({
      bankId: "default",
      apiUrl: "https://local.invalid",
      mapPathToBank: { [main]: "project" },
    });
    const location = { harness: "codex", cwd: WORKTREE, sessionId: "mapped" };
    expect(resolveSessionBank(cfg, location)).toBeNull();
    mockProbe.mockReturnValue(resolvedLayout(main, WORKTREE));
    expect(resolveSessionBank(cfg, location)?.bankId).toBe("project");
  });

  it("retries an inherited opt-in after a temporary probe failure with a fixed bank", () => {
    vi.stubEnv("TMPDIR", diagDir);
    const main = join(diagDir, "main");
    const cfg = resolveConfig({
      apiUrl: "https://local.invalid",
      bankId: "pinned",
      optInOnly: true,
      optInPaths: [main],
    });
    const location = { harness: "codex", cwd: WORKTREE, sessionId: "retry-opt-in" };
    mockProbe.mockReturnValue({ status: "failed", reason: "EIO" });
    const skipped = resolveSessionBank(cfg, location);
    expect(skipped?.cfg.disabled ?? true).toBe(true);
    mockProbe.mockReturnValue(resolvedLayout(main, WORKTREE));
    expect(resolveSessionBank(cfg, location)?.cfg.disabled).toBe(false);
  });

  it.each(["approved", "other", "no-retain"])(
    "rechecks a directory after a failed probe instead of replaying unverified turns (%s)",
    (policy) => {
      vi.stubEnv("TMPDIR", diagDir);
      const main = join(diagDir, "main");
      const child = join(WORKTREE, "src");
      const cfg = resolveConfig({
        apiUrl: "https://local.invalid",
        bankId: "pinned",
        optInOnly: true,
        optInPaths: [main],
        paths: policy === "no-retain" ? { [child]: { retainSessions: false } } : {},
      });
      const ref = { harness: "codex", cwd: WORKTREE, sessionId: "retry-child" };
      let pending = true;
      mockProbe.mockImplementation((cwd) => {
        if (cwd === child && pending) return { status: "failed", reason: "EIO" };
        const checkout = cwd === child && policy === "other" ? join(diagDir, "foreign") : main;
        return resolvedLayout(checkout);
      });
      const initial = resolveSessionBank(cfg, ref)!;
      expect(initial.cfg.disabled).toBe(false);
      expect(resolveSessionBank(cfg, { ...ref, cwd: child })).toBeNull();
      expect(canResumeTranscript(ref, initial)).toBe(false);
      expect(resolveSessionBank(cfg, ref)?.cfg.disabled ?? true).toBe(true);
      pending = false;
      const next = resolveSessionBank(cfg, ref)!;
      expect(next.cfg.disabled).toBe(policy === "other");
      expect(canResumeTranscript(ref, initial)).toBe(policy === "approved");
      if (policy === "no-retain") expect(next.cfg.retainSessions).toBe(false);
    }
  );

  it("preserves a confirmed denial even if the original checkout is temporarily unavailable", () => {
    vi.stubEnv("TMPDIR", diagDir);
    const child = join(WORKTREE, "private");
    const ref = { harness: "codex", cwd: WORKTREE, sessionId: "denied-child" };
    const cfg = resolveConfig({
      apiUrl: "https://local.invalid",
      bankId: "pinned",
      requireGitRepo: true,
      paths: { [child]: { disabled: true } },
    });
    const project = resolvedLayout(WORKTREE);
    mockProbe.mockReturnValue(project);
    const initial = resolveSessionBank(cfg, ref)!;
    expect(initial.cfg.disabled).toBe(false);
    mockProbe.mockImplementation((cwd) =>
      cwd === child ? project : { status: "failed", reason: "EIO" }
    );
    expect(resolveSessionBank(cfg, { ...ref, cwd: child })?.cfg.disabled).toBe(true);
    mockProbe.mockReturnValue(project);
    cfg.paths = {};
    expect(resolveSessionBank(cfg, ref)?.cfg.disabled).toBe(true);
    expect(canResumeTranscript(ref, initial)).toBe(false);
  });

  it("never drops a fallback policy when checking its bank fails", () => {
    vi.stubEnv("TMPDIR", diagDir);
    vi.stubEnv("CLAUDE_PROJECT_DIR", WORKTREE);
    const cfg = resolveConfig({
      apiUrl: "https://local.invalid",
      paths: { [WORKTREE]: { disabled: true } },
    });
    const ref = { harness: "claude-code", cwd: diagDir, sessionId: "retry-fallback" };
    let probes = 0;
    mockProbe.mockImplementation((cwd) => {
      if (cwd !== WORKTREE) return { status: "absent" };
      if (++probes === 3) return { status: "failed", reason: "EIO" };
      return resolvedLayout(WORKTREE);
    });
    expect(resolveSessionBank(cfg, ref)?.cfg.disabled ?? true).toBe(true);
    expect(resolveSessionBank(cfg, ref)?.cfg.disabled ?? true).toBe(true);
  });

  it("resumes live thoughts without document storage after a temporary Git failure", async () => {
    vi.stubEnv("TMPDIR", diagDir);
    const harness = "claude-code";
    const cfg = resolveConfig({
      harness,
      apiUrl: "https://local.invalid",
      bankId: "pinned",
      requireGitRepo: true,
      autoInject: "thoughts",
      retainSessions: false,
    });
    const transcriptPath = join(diagDir, "transcript.jsonl");
    const ref = { harness, cwd: WORKTREE, sessionId: "live-only", transcriptPath };
    const project = resolvedLayout(WORKTREE);
    mockProbe.mockReturnValue(project);
    expect(resolveSessionBank(cfg, ref)?.cfg.disabled).toBe(false);
    mockProbe.mockImplementation((cwd) =>
      cwd === WORKTREE ? project : { status: "failed", reason: "EIO" }
    );
    expect(resolveSessionBank(cfg, { ...ref, cwd: join(WORKTREE, "src") })).toBeNull();
    mockProbe.mockReturnValue(project);
    const active = resolveSessionBank(cfg, ref)!;
    expect(active.cfg.disabled).toBe(false);
    const send = vi
      .spyOn(HindsightClient.prototype, "appendSession")
      .mockResolvedValue({ supported: true, thoughts: [] });
    try {
      const user = { type: "user", uuid: "turn", message: { role: "user", content: "Hello" } };
      writeFileSync(transcriptPath, JSON.stringify(user) + "\n");
      await syncHarnessSession(
        harness,
        {
          session_id: ref.sessionId,
          transcript_path: transcriptPath,
          cwd: WORKTREE,
        },
        active
      );
      expect(send).toHaveBeenCalledOnce();
      expect(send.mock.calls[0][1].session?.document).toBe(false);
    } finally {
      send.mockRestore();
    }
  });

  it("resumes the same directory after a temporary probe failure", () => {
    vi.stubEnv("TMPDIR", diagDir);
    const cfg = resolveConfig({ apiUrl: "https://local.invalid" });
    const location = { harness: "codex", cwd: WORKTREE, sessionId: "recover" };
    expect(resolveSessionBank(cfg, location)).toBeNull();
    mockProbe.mockReturnValue(resolvedLayout(WORKTREE));
    expect(resolveSessionBank(cfg, location)?.cfg.disabled).toBe(false);
  });

  it("never falls back to the worktree's own basename", () => {
    expect(() => deriveBankId({}, WORKTREE)).toThrow(BankResolutionError);
  });

  it("skips the session instead, and says so in the diagnostics", () => {
    expect(deriveBankIdOrSkip({}, WORKTREE, "claude-code")).toBeNull();
    const events = readFileSync(process.env.HINDSIGHT_DIAG_FILE as string, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line) as Record<string, unknown>);
    expect(events).toHaveLength(1);
    expect(events[0]).toMatchObject({ event: "bank_unresolved", directory: WORKTREE });
  });

  it("still honours a static bank id — nothing was guessed there", () => {
    expect(deriveBankIdOrSkip({ bankId: "pinned" }, WORKTREE)).toBe("pinned");
  });

  it("still honours an explicit mapPathToBank entry for the directory itself", () => {
    expect(deriveBankIdOrSkip({ mapPathToBank: { [WORKTREE]: "mapped" } }, WORKTREE)).toBe(
      "mapped"
    );
  });

  it("leaves opt-in approval fail-closed rather than throwing", () => {
    expect(isOptedIn({ optInOnly: true, optInPaths: ["/home/me/dev"] }, WORKTREE)).toBe(true);
    expect(isOptedIn({ optInOnly: true, optInPaths: ["/elsewhere"] }, WORKTREE)).toBe(false);
  });

  it("keeps today's behaviour under requireGitRepo — only a clear 'no repository' turns it off", () => {
    expect(meetsGitRepoRequirement({ requireGitRepo: true }, WORKTREE)).toBe(true);
  });
});

/**
 * The family guard. Bank resolution happens once per entrypoint, and #3950 was one entrypoint's
 * worth of a wrong answer becoming permanent — so the rule has to hold for ALL of them, including
 * the next harness added. A per-entrypoint test cannot catch this: the entrypoint that forgets is
 * by definition the one whose test nobody wrote.
 */
describe("every entrypoint resolves banks through the skip path", () => {
  const SRC = fileURLToPath(new URL("..", import.meta.url));

  /** The only module allowed to call the throwing form: it IS the throwing form's home. */
  const OWNER = "core/bank.ts";

  function sourceFiles(dir: string, prefix = ""): string[] {
    return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
      const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
      if (entry.isDirectory())
        return entry.name === "e2e" ? [] : sourceFiles(join(dir, entry.name), rel);
      return entry.name.endsWith(".ts") && !entry.name.includes(".test.") ? [rel] : [];
    });
  }

  /** Comment lines are excluded: prose naming the function is documentation, not a call. */
  const callsDirectly = (src: string): boolean =>
    src
      .split("\n")
      .filter((line) => !/^\s*(\/\/|\*|\/\*)/.test(line))
      .some((line) => /\bderiveBankId\s*\(/.test(line));

  it("has no module calling deriveBankId( directly", () => {
    const direct = sourceFiles(SRC).filter(
      (rel) => rel !== OWNER && callsDirectly(readFileSync(join(SRC, rel), "utf8"))
    );
    expect(direct).toEqual([]);
  });
});
