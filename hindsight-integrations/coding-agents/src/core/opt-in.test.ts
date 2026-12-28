// Updated 2026-12-27 15:28 UTC by Codex Astra (LIN-788).
import { execFileSync } from "node:child_process";
import { mkdtempSync, mkdirSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { deriveBankId, isOptedIn } from "./bank";
import { applyBankConfig, resolveConfig, resolveSessionBank } from "./config";

/**
 * Opt-in-only: memory runs in declared projects and nowhere else. Real directories, because the
 * question is entirely about how a working directory relates to what was configured.
 */
describe("optInOnly", () => {
  let root: string;
  let approved: string;
  let other: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "hs-optin-"));
    vi.stubEnv("TMPDIR", root);
    approved = join(root, "work", "client-x");
    other = join(root, "scratch", "throwaway");
    for (const d of [approved, other]) {
      mkdirSync(d, { recursive: true });
      execFileSync("git", ["init", "-q"], { cwd: d });
    }
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    rmSync(root, { recursive: true, force: true });
    delete process.env.CLAUDE_PROJECT_DIR;
  });

  it("allows everything when it is off — the zero-setup default is unchanged", () => {
    const cfg = resolveConfig({});
    expect(isOptedIn(cfg, approved)).toBe(true);
    expect(isOptedIn(cfg, other)).toBe(true);
  });

  it("approves a listed directory and the repos beneath it", () => {
    const cfg = resolveConfig({ optInOnly: true, optInPaths: [join(root, "work")] });
    expect(isOptedIn(cfg, approved)).toBe(true);
    expect(isOptedIn(cfg, join(approved, "src", "deep"))).toBe(true);
    expect(isOptedIn(cfg, other)).toBe(false);
  });

  it("leaves an approved project its own dynamic bank — approving names nothing", () => {
    // The whole point of not reusing mapPathToBank: you approve a tree, each repo still gets its
    // own bank rather than being merged into one.
    const cfg = resolveConfig({ optInOnly: true, optInPaths: [join(root, "work")] });
    expect(deriveBankId(cfg, approved, "codex")).toBe("coding-agent::client-x");
  });

  it("treats a mapPathToBank entry as opted in", () => {
    // Routing a path to a named bank is already a deliberate declaration of that project.
    const cfg = resolveConfig({ optInOnly: true, mapPathToBank: { [approved]: "client-x" } });
    expect(isOptedIn(cfg, approved)).toBe(true);
    expect(isOptedIn(cfg, other)).toBe(false);
  });

  it.each([
    { requireGitRepo: true, optInOnly: false },
    { requireGitRepo: false, optInOnly: true },
    { requireGitRepo: true, optInOnly: true },
  ])("does not grant a live external directory the session's approval (%o)", (gates) => {
    const cwd = join(root, "scratch");
    const cfg = resolveConfig({
      apiToken: "fixture",
      ...gates,
      optInPaths: [approved],
      mapPathToBank: { [approved]: "client-x" },
    });
    for (const harness of ["codex", "claude-code"]) {
      if (harness === "claude-code") vi.stubEnv("CLAUDE_PROJECT_DIR", approved);
      const ref = { harness, sessionId: "moving" };
      expect(resolveSessionBank(cfg, { ...ref, cwd: approved })?.cfg.disabled).toBe(false);
      expect(resolveSessionBank(cfg, { ...ref, cwd })?.cfg.disabled).toBe(true);
      expect(resolveSessionBank(cfg, { ...ref, cwd: approved })?.cfg.disabled).toBe(true);
      expect(
        applyBankConfig(cfg, deriveBankId(cfg, cwd, harness, approved), cwd).cfg.disabled
      ).toBe(true);
    }
  });

  it("rescues the original bank and restrictions when a worktree disappears", () => {
    const scratch = join(root, "removed");
    const cfg = resolveConfig({
      apiUrl: "http://localhost:8888",
      optInOnly: true,
      requireGitRepo: true,
      mapPathToBank: { [approved]: "client-x" },
      paths: { [approved]: { apiUrl: "http://localhost:8881" } },
    });
    const session = `s-policy-${Math.random().toString(36).slice(2)}`;
    const move = (cwd: string) =>
      resolveSessionBank(cfg, { harness: "codex", sessionId: session, cwd })!;
    expect(move(approved).cfg.disabled).toBe(false);
    const moved = move(scratch);
    expect(moved.cfg.disabled).toBe(false);
    expect(moved.cfg.apiUrl).toBe("http://localhost:8881");
    expect(moved.bankId).toBe("client-x");
    expect(move(approved).cfg.disabled).toBe(false);
    expect(move(other).cfg.disabled).toBe(true);
    cfg.paths[scratch] = { disabled: true };
    expect(move(scratch).cfg.disabled).toBe(true);
    expect(move(approved).cfg.disabled).toBe(true);
  });

  it.each([
    { disabled: true, endpoint: "https://original.invalid", deny: true },
    { disabled: true, endpoint: "https://other.invalid", deny: true },
    { disabled: false, endpoint: "https://other.invalid", deny: true },
    { disabled: false, endpoint: "https://original.invalid", deny: false },
  ])(
    "checks the fallback's own policy on the first hook ($disabled, $endpoint)",
    ({ disabled, endpoint, deny }) => {
      const start = join(approved, "hidden");
      const scratch = join(root, "scratch");
      mkdirSync(start);
      process.env.CLAUDE_PROJECT_DIR = start;
      const cfg = resolveConfig({
        apiUrl: "https://original.invalid",
        optInOnly: true,
        optInPaths: [approved, scratch],
        paths: { [start]: { disabled }, [scratch]: { apiUrl: endpoint } },
      });
      const location = { harness: "claude-code", cwd: scratch, sessionId: "first" };
      expect(resolveSessionBank(cfg, location)?.cfg.disabled).toBe(deny);
      expect(resolveSessionBank(cfg, { ...location, sessionId: undefined })?.cfg.disabled).toBe(
        deny
      );
    }
  );

  it.each(["{project}", "{gitProject}-{project}", "{gitProject}"])(
    "does not lose a fallback denial when the bank template includes another directory (%s)",
    (bankIdTemplate) => {
      const scratch = join(root, "outside");
      mkdirSync(scratch);
      process.env.CLAUDE_PROJECT_DIR = approved;
      const cfg = resolveConfig({
        apiUrl: "https://original.invalid",
        autoInject: "thoughts",
        bankIdTemplate,
        paths: { [approved]: { disabled: true } },
      });
      const location = { harness: "claude-code", cwd: scratch, sessionId: "first" };
      expect(resolveSessionBank(cfg, location)?.cfg.disabled).toBe(true);
      expect(resolveSessionBank(cfg, { ...location, sessionId: undefined })?.cfg.disabled).toBe(
        true
      );
    }
  );

  it.each([
    { disabled: true, retainSessions: true },
    { disabled: false, retainSessions: false },
  ])("keeps a bank-only fallback restriction without path overrides (%o)", (policy) => {
    const cwd = join(root, "scratch");
    vi.stubEnv("CLAUDE_PROJECT_DIR", approved);
    const cfg = resolveConfig({
      apiToken: "fixture",
      bankIdTemplate: "{project}",
      banks: { "client-x": policy },
    });
    const ref = { harness: "claude-code", cwd, sessionId: "bank-policy" };
    expect(resolveSessionBank(cfg, ref)).toMatchObject({ bankId: "scratch", cfg: policy });
  });

  it("ignores policies for unrelated checkouts when naming a bank after the live directory", () => {
    const scratch = join(root, "outside");
    mkdirSync(scratch);
    process.env.CLAUDE_PROJECT_DIR = approved;
    const cfg = resolveConfig({
      apiUrl: "https://original.invalid",
      bankIdTemplate: "{project}",
      paths: { [other]: { disabled: true } },
    });
    const resolved = resolveSessionBank(cfg, { harness: "claude-code", cwd: scratch });
    expect(resolved?.cfg.disabled).toBe(false);
    expect(resolved?.bankId).toBe("outside");
  });

  it.each([
    { requireGitRepo: true, optInOnly: false },
    { requireGitRepo: false, optInOnly: true },
    { requireGitRepo: true, optInOnly: true },
  ])("allows a mapped scratch directory on its own merits (%o)", (approval) => {
    const scratch = join(root, "scratch");
    const cwd = join(scratch, "notes");
    mkdirSync(cwd);
    vi.stubEnv("CLAUDE_PROJECT_DIR", approved);
    const cfg = resolveConfig({
      ...approval,
      apiToken: "fixture",
      optInPaths: [approved],
      mapPathToBank: { [scratch]: "notes" },
    });
    const ref = { harness: "claude-code", sessionId: "mapped", cwd };
    expect(resolveSessionBank(cfg, ref)).toMatchObject({
      bankId: "notes",
      cfg: { disabled: false },
    });

    const started = { ...ref, sessionId: "moved", cwd: approved };
    expect(resolveSessionBank(cfg, started)?.cfg.disabled).toBe(false);
    expect(resolveSessionBank(cfg, { ...started, cwd })?.cfg.disabled).toBe(true);
    cfg.paths[approved] = { disabled: true };
    expect(resolveSessionBank(cfg, { ...ref, sessionId: "denied" })?.cfg.disabled).toBe(true);
  });

  it.each(["mapping", "optInPaths"])(
    "accepts a shared bank approved by %s when the project hint is not listed",
    (approval) => {
      const cwd = join(root, "scratch");
      vi.stubEnv("CLAUDE_PROJECT_DIR", approved);
      const cfg = resolveConfig({
        apiToken: "fixture",
        optInOnly: true,
        bankId: "shared",
        ...(approval === "mapping"
          ? { mapPathToBank: { [cwd]: "shared" } }
          : { optInPaths: [cwd] }),
      });
      const ref = { harness: "claude-code", sessionId: "shared", cwd };
      expect(resolveSessionBank(cfg, ref)).toMatchObject({
        bankId: "shared",
        cfg: { disabled: false },
      });
      cfg.paths[approved] = { disabled: true };
      expect(resolveSessionBank(cfg, ref)?.cfg.disabled).toBe(true);
    }
  );

  it.each([
    { policy: { logLevel: "debug" as const }, disabled: false, retainSessions: true },
    { policy: { retainSessions: false }, disabled: false, retainSessions: false },
    { policy: { apiToken: "different" }, disabled: true, retainSessions: true },
    { policy: { disabled: true }, disabled: true, retainSessions: true },
  ])(
    "checks a fallback override without binding to its bank ($policy)",
    ({ policy, disabled, retainSessions }) => {
      const cwd = join(root, "scratch");
      vi.stubEnv("CLAUDE_PROJECT_DIR", approved);
      const cfg = resolveConfig({
        apiToken: "fixture",
        requireGitRepo: true,
        mapPathToBank: { [cwd]: "notes" },
        paths: { [approved]: policy },
      });
      const ref = { harness: "claude-code", sessionId: "explicit", cwd };
      expect(resolveSessionBank(cfg, ref)).toMatchObject({
        bankId: "notes",
        cfg: { disabled, retainSessions },
      });
    }
  );

  it.each(["shared", "distinct"])(
    "retains the explicitly mapped directory's own overrides with %s banks",
    (bank) => {
      const cwd = join(root, "scratch");
      vi.stubEnv("CLAUDE_PROJECT_DIR", approved);
      const cfg = resolveConfig({
        bankId: bank === "shared" ? "shared" : "another",
        apiUrl: "https://base.invalid",
        retainSessions: false,
        optInOnly: true,
        mapPathToBank: { [cwd]: "shared" },
        paths: {
          [approved]: { logLevel: "debug" },
          [cwd]: { apiUrl: "https://notes.invalid", retainSessions: true },
        },
      });
      const ref = { harness: "claude-code", sessionId: "local", cwd };
      expect(resolveSessionBank(cfg, ref)).toMatchObject({
        bankId: "shared",
        cfg: { disabled: false, retainSessions: true, apiUrl: "https://notes.invalid" },
      });
      cfg.paths[approved] = { retainSessions: false };
      expect(resolveSessionBank(cfg, ref)?.cfg.retainSessions).toBe(false);
      cfg.paths[approved] = { apiUrl: "https://restricted.invalid" };
      expect(resolveSessionBank(cfg, ref)?.cfg.disabled).toBe(true);
    }
  );

  it.each([false, true])(
    "never imports a hinted subdirectory's permissions into a mapped bank (new account: %s)",
    (differentAccount) => {
      const cwd = join(root, "scratch");
      const hint = join(approved, "private");
      mkdirSync(hint);
      vi.stubEnv("CLAUDE_PROJECT_DIR", hint);
      const cfg = resolveConfig({
        bankId: "shared",
        apiUrl: "https://local.invalid",
        apiToken: "fixture",
        retainSessions: false,
        optInOnly: true,
        mapPathToBank: { [cwd]: "shared" },
        paths: {
          [hint]: {
            retainSessions: true,
            ...(differentAccount ? { apiUrl: "https://hint.invalid", apiToken: "other" } : {}),
          },
        },
      });
      const ref = { harness: "claude-code", sessionId: "mapped-local", cwd };
      expect(resolveSessionBank(cfg, ref)).toMatchObject({
        bankId: "shared",
        cfg: {
          disabled: differentAccount,
          retainSessions: false,
          apiUrl: "https://local.invalid",
          apiToken: "fixture",
        },
      });
    }
  );

  it("resolves the same hinted subdirectory for manual imports and hooks", () => {
    const cwd = join(root, "scratch");
    const hint = join(approved, "sub");
    mkdirSync(hint);
    vi.stubEnv("CLAUDE_PROJECT_DIR", hint);
    const cfg = resolveConfig({
      apiUrl: "https://base.invalid",
      optInOnly: true,
      optInPaths: [approved, cwd],
      mapPathToBank: { [hint]: "team" },
      paths: { [hint]: { apiUrl: "https://sub.invalid", retainSessions: false } },
    });
    const manual = applyBankConfig(cfg, deriveBankId(cfg, cwd, cfg.harness), cwd);
    const hook = resolveSessionBank(cfg, { harness: cfg.harness, cwd, sessionId: "hinted" });
    for (const result of [hook, manual]) {
      expect(result).toMatchObject({
        bankId: "team",
        cfg: { disabled: false, apiUrl: "https://sub.invalid", retainSessions: false },
      });
    }
  });

  it("keeps a separately approved directory local when the project hint is unapproved", () => {
    const cwd = join(root, "scratch");
    const hint = join(approved, "sub");
    mkdirSync(hint);
    vi.stubEnv("CLAUDE_PROJECT_DIR", hint);
    const cfg = resolveConfig({
      apiUrl: "https://local.invalid",
      bankId: "shared",
      optInOnly: true,
      optInPaths: [cwd],
      retainSessions: false,
      paths: { [hint]: { retainSessions: true } },
    });
    const manual = applyBankConfig(cfg, deriveBankId(cfg, cwd, cfg.harness), cwd);
    const hook = resolveSessionBank(cfg, { harness: cfg.harness, cwd, sessionId: "separate" });
    for (const result of [hook, manual]) {
      expect(result?.cfg).toMatchObject({ disabled: false, retainSessions: false });
    }
  });

  it("ignores inactive opt-in paths when applying project settings", () => {
    const cwd = join(root, "scratch");
    vi.stubEnv("CLAUDE_PROJECT_DIR", approved);
    const cfg = resolveConfig({
      apiUrl: "https://base.invalid",
      optInOnly: false,
      optInPaths: [cwd],
      paths: { [approved]: { apiUrl: "https://project.invalid", autoSeed: false } },
    });
    const hook = resolveSessionBank(cfg, { harness: cfg.harness, cwd, sessionId: "inactive" });
    expect(hook?.cfg).toMatchObject({
      disabled: false,
      apiUrl: "https://project.invalid",
      autoSeed: false,
    });
  });

  it("keeps the session's disabled subdirectory when falling back to its checkout", () => {
    const hidden = join(approved, "hidden");
    const scratch = join(root, "outside");
    mkdirSync(hidden);
    mkdirSync(scratch);
    const cfg = resolveConfig({
      apiUrl: "http://localhost:8888",
      optInOnly: true,
      optInPaths: [approved],
      paths: {
        [approved]: { apiUrl: "http://localhost:8881" },
        [hidden]: { disabled: true },
        [scratch]: { apiUrl: "http://localhost:8882" },
      },
    });
    const sessionId = `s-hidden-${Math.random().toString(36).slice(2)}`;
    for (const cwd of [hidden, scratch]) {
      expect(resolveSessionBank(cfg, { harness: "codex", sessionId, cwd })?.cfg.disabled).toBe(
        true
      );
    }
  });

  it.each([false, true])(
    "does not approve a new directory bank just because the session began in an approved repo (env %s)",
    (env) => {
      if (env) process.env.CLAUDE_PROJECT_DIR = approved;
      const scratch = join(root, "outside");
      mkdirSync(scratch);
      const cfg = resolveConfig({
        apiUrl: "http://localhost:8888",
        bankIdTemplate: "{project}",
        optInOnly: true,
        optInPaths: [approved],
      });
      const session = `s-cwd-${Math.random().toString(36).slice(2)}`;
      expect(
        resolveSessionBank(cfg, { harness: "codex", sessionId: session, cwd: approved })?.cfg
          .disabled
      ).toBe(false);
      const moved = resolveSessionBank(cfg, { harness: "codex", sessionId: session, cwd: scratch });
      expect(moved?.bankId).toBe("outside");
      expect(moved?.cfg.disabled).toBe(true);
    }
  );

  it("carries path approval and bank mapping from a checkout to its linked worktree", () => {
    const worktree = join(root, "external-worktrees", "client-x");
    execFileSync(
      "git",
      [
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        "seed",
      ],
      { cwd: approved }
    );
    mkdirSync(join(root, "external-worktrees"), { recursive: true });
    execFileSync("git", ["worktree", "add", "-q", "-b", "linked", worktree], { cwd: approved });

    const checkoutParent = join(realpathSync(root), "work");
    const byPath = resolveConfig({ optInOnly: true, optInPaths: [checkoutParent] });
    expect(isOptedIn(byPath, worktree)).toBe(true);

    const byMap = resolveConfig({
      optInOnly: true,
      mapPathToBank: { [checkoutParent]: "client-x" },
    });
    expect(isOptedIn(byMap, worktree)).toBe(true);
    expect(deriveBankId(byMap, worktree, "codex")).toBe("client-x");

    const nested = join(worktree, "src", "deep");
    mkdirSync(nested, { recursive: true });
    expect(isOptedIn(byMap, nested)).toBe(true);
    expect(deriveBankId(byMap, nested, "codex")).toBe("client-x");

    rmSync(nested, { recursive: true });
    expect(isOptedIn(byMap, nested)).toBe(true);
    expect(deriveBankId(byMap, nested, "codex")).toBe("client-x");

    const worktreeOverride = resolveConfig({
      optInOnly: true,
      mapPathToBank: {
        [checkoutParent]: "client-x",
        [worktree]: "client-x-experiment",
      },
    });
    expect(deriveBankId(worktreeOverride, worktree, "codex")).toBe("client-x-experiment");

    execFileSync("git", ["worktree", "remove", "--force", worktree], { cwd: approved });
    process.env.CLAUDE_PROJECT_DIR = approved;
    expect(isOptedIn(byPath, worktree)).toBe(true);
    expect(isOptedIn(byMap, worktree)).toBe(true);
    expect(deriveBankId(byMap, worktree, "claude-code")).toBe("client-x");
  });

  it("carries hub approval and mapping to bare-hub worktrees", () => {
    const hub = join(root, "bare-hub");
    const bare = join(hub, ".bare");
    const seed = join(root, "bare-seed");
    mkdirSync(hub, { recursive: true });
    execFileSync("git", ["init", "--bare", "-q", bare]);
    execFileSync("git", ["init", "-q", "-b", "main", seed]);
    execFileSync("git", ["-C", seed, "config", "user.email", "test@example.invalid"]);
    execFileSync("git", ["-C", seed, "config", "user.name", "Test"]);
    execFileSync("git", ["-C", seed, "commit", "--allow-empty", "-qm", "seed"]);
    execFileSync("git", ["-C", seed, "push", "-q", bare, "HEAD:refs/heads/main"]);
    writeFileSync(join(hub, ".git"), "gitdir: ./.bare\n");
    const worktree = join(root, "bare-worktree");
    execFileSync("git", ["--git-dir", bare, "worktree", "add", "-q", worktree, "main"]);

    const canonicalHub = realpathSync(hub);
    const byPath = resolveConfig({ optInOnly: true, optInPaths: [canonicalHub] });
    expect(isOptedIn(byPath, worktree)).toBe(true);

    const byMap = resolveConfig({
      optInOnly: true,
      mapPathToBank: { [canonicalHub]: "bare-project" },
    });
    expect(isOptedIn(byMap, worktree)).toBe(true);
    expect(deriveBankId(byMap, worktree, "codex")).toBe("bare-project");
  });

  // The session root reaches the removed worktree for EVERY harness; CLAUDE_PROJECT_DIR only
  // rescues Claude Code. The bank name has always resolved through it — the mapping used to drop
  // it, so a Codex session in a removed worktree fell off its mapped bank while the same session
  // under Claude Code kept it.
  it("resolves a removed worktree's mapping from the session root, with no harness env var", () => {
    const worktree = join(root, "external-worktrees", "session-rooted");
    execFileSync(
      "git",
      [
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        "seed",
      ],
      { cwd: approved }
    );
    mkdirSync(join(root, "external-worktrees"), { recursive: true });
    execFileSync("git", ["worktree", "add", "-q", "-b", "session-rooted", worktree], {
      cwd: approved,
    });
    execFileSync("git", ["worktree", "remove", "--force", worktree], { cwd: approved });

    const cfg = resolveConfig({
      optInOnly: true,
      mapPathToBank: { [join(realpathSync(root), "work")]: "client-x" },
    });
    expect(process.env.CLAUDE_PROJECT_DIR).toBeUndefined();
    expect(deriveBankId(cfg, worktree, "codex", approved)).toBe("client-x");
    // Without the session root there is nothing left to resolve the vanished path by.
    expect(deriveBankId(cfg, worktree, "codex")).not.toBe("client-x");
  });

  it("keeps a linked worktree denied when its checkout is outside every approved path", () => {
    const worktree = join(root, "external-worktrees", "throwaway");
    execFileSync(
      "git",
      [
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        "seed",
      ],
      { cwd: other }
    );
    mkdirSync(join(root, "external-worktrees"), { recursive: true });
    execFileSync("git", ["worktree", "add", "-q", "-b", "linked", worktree], { cwd: other });

    const cfg = resolveConfig({
      optInOnly: true,
      mapPathToBank: { [join(realpathSync(root), "work")]: "client-x" },
    });
    expect(isOptedIn(cfg, worktree)).toBe(false);
  });

  it("does not carry checkout approval to linked worktrees when resolution is disabled", () => {
    const worktree = join(root, "external-worktrees", "client-x");
    execFileSync(
      "git",
      [
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        "seed",
      ],
      { cwd: approved }
    );
    mkdirSync(join(root, "external-worktrees"), { recursive: true });
    execFileSync("git", ["worktree", "add", "-q", "-b", "linked", worktree], { cwd: approved });

    const cfg = resolveConfig({
      optInOnly: true,
      optInPaths: [join(realpathSync(root), "work")],
      mapPathToBank: { [join(realpathSync(root), "work")]: "client-x" },
      resolveWorktrees: false,
    });
    expect(isOptedIn(cfg, worktree)).toBe(false);
    expect(deriveBankId(cfg, worktree, "codex")).toBe("coding-agent::client-x");
  });

  it("does not let a bare bankId approve anything", () => {
    // It names a bank, not a project, so it cannot say which work may be remembered. A privacy
    // switch fails closed.
    const cfg = resolveConfig({ optInOnly: true, bankId: "shared" });
    expect(isOptedIn(cfg, approved)).toBe(false);
  });

  it("renders an unlisted project inert through the gate every entry point already checks", () => {
    const cfg = resolveConfig({ optInOnly: true, optInPaths: [approved], apiToken: "test-key" });
    const inert = applyBankConfig(cfg, deriveBankId(cfg, other, "codex"), other);
    expect(inert.cfg.disabled).toBe(true);

    const live = applyBankConfig(cfg, deriveBankId(cfg, approved, "codex"), approved);
    expect(live.cfg.disabled).toBe(false);
    expect(live.bankId).toBe("coding-agent::client-x");
  });

  it("stays inert when no directory is known and the switch is on", () => {
    const cfg = resolveConfig({ optInOnly: true, optInPaths: [approved], apiToken: "test-key" });
    expect(isOptedIn(cfg, "")).toBe(false);
  });

  it("ignores a banks.<id> section trying to set it — approval is decided before that runs", () => {
    const cfg = resolveConfig({
      optInOnly: true,
      optInPaths: [approved],
      banks: { "coding-agent::throwaway": { optInOnly: false } as never },
    });
    expect(applyBankConfig(cfg, deriveBankId(cfg, other, "codex"), other).cfg.disabled).toBe(true);
  });
});

/** #7452: memory only in git repositories, so a tool's scratch folder does not become a bank. */
describe("requireGitRepo", () => {
  let root: string;
  let repo: string;
  let scratch: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "hs-requiregit-"));
    repo = join(root, "repo");
    scratch = join(root, "scratch");
    mkdirSync(join(repo, "src"), { recursive: true });
    mkdirSync(scratch, { recursive: true });
    execFileSync("git", ["init", "-q"], { cwd: repo });
  });

  afterEach(() => rmSync(root, { recursive: true, force: true }));

  const disabledAt = (raw: Parameters<typeof resolveConfig>[0], dir: string): boolean => {
    const cfg = resolveConfig({ apiToken: "test-key", ...raw });
    return applyBankConfig(cfg, deriveBankId(cfg, dir, "codex"), dir).cfg.disabled;
  };

  it("changes nothing when off — a non-git folder still gets memory", () => {
    expect(disabledAt({}, scratch)).toBe(false);
  });

  it("makes a non-git folder inert and leaves a repo (and its subfolders) alone", () => {
    expect(disabledAt({ requireGitRepo: true }, scratch)).toBe(true);
    expect(disabledAt({ requireGitRepo: true }, repo)).toBe(false);
    expect(disabledAt({ requireGitRepo: true }, join(repo, "src"))).toBe(false);
  });

  it("probes git itself, even when resolveWorktrees is off", () => {
    expect(disabledAt({ requireGitRepo: true, resolveWorktrees: false }, scratch)).toBe(true);
    expect(disabledAt({ requireGitRepo: true, resolveWorktrees: false }, repo)).toBe(false);
  });

  it("lets a mapPathToBank entry give a non-git folder memory", () => {
    expect(disabledAt({ requireGitRepo: true, mapPathToBank: { [root]: "mine" } }, scratch)).toBe(
      false
    );
  });

  it("ignores a banks.<id> or paths section trying to turn it off", () => {
    const sections = {
      banks: { "coding-agent::scratch": { requireGitRepo: false } as never },
      paths: { [scratch]: { requireGitRepo: false } as never },
    };
    expect(disabledAt({ requireGitRepo: true, ...sections }, scratch)).toBe(true);
  });
});
