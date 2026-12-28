import type { Stats } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";

const lstatSync = vi.fn();
const readFileSync = vi.fn();
vi.mock("node:fs", async () => ({
  ...(await vi.importActual<typeof import("node:fs")>("node:fs")),
  lstatSync,
  readFileSync,
}));

const { probeGitLayout } = await import("./git-layout");
const { mainWorktreeRoot } = await import("./bank");

function probeError(code: string): Error {
  return Object.assign(new Error(code), { code });
}

describe("Git probe failures", () => {
  afterEach(() => vi.resetAllMocks());

  it.each(["lstat", "read"])("never treats an inaccessible .git pointer as absent (%s)", (step) => {
    const deny = () => {
      throw probeError("EACCES");
    };
    lstatSync.mockImplementation(step === "lstat" ? deny : () => ({ isDirectory: () => false }));
    readFileSync.mockImplementation(deny);
    expect(probeGitLayout("/home/me/worktree")).toEqual({ status: "failed", reason: "EACCES" });
    expect(lstatSync).toHaveBeenCalledTimes(1);
    expect(mainWorktreeRoot("/home/me/worktree", "/home/me/approved")).toEqual({
      status: "failed",
      reason: "EACCES",
    });
    expect(lstatSync).toHaveBeenLastCalledWith(expect.stringMatching(/worktree[/\\]\.git$/));
  });

  it("retries, then answers normally once the pressure clears", () => {
    lstatSync
      .mockImplementationOnce(() => {
        throw probeError("EAGAIN"); // spawn-pressure's filesystem twin — the #3950 condition
      })
      .mockImplementation(() => ({ isDirectory: () => true }) as Stats);

    const layout = probeGitLayout("/home/me/dev/myrepo-wt1");
    expect(layout.status).toBe("resolved");
  });

  it("reports failure — never absence — when every attempt is starved", () => {
    lstatSync.mockImplementation(() => {
      throw probeError("EMFILE");
    });

    expect(probeGitLayout("/home/me/dev/myrepo-wt1")).toEqual({
      status: "failed",
      reason: "EMFILE",
    });
  });

  it("treats an ordinary missing path as absence, with no retry", () => {
    lstatSync.mockImplementation(() => {
      throw probeError("ENOENT");
    });

    expect(probeGitLayout("/nowhere/at/all")).toEqual({ status: "absent" });
  });
});
