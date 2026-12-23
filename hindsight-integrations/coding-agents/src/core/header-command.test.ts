import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, expect, it } from "vitest";
import { commandHeaders } from "./header-command";

describe("commandHeaders", () => {
  const dir = mkdtempSync(join(tmpdir(), "hdrcmd-"));
  const readToken = (file: string) =>
    process.platform === "win32" ? `type "${file}"` : `cat '${file}'`;
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  it("is off when no command is configured", () => {
    expect(commandHeaders(undefined)).toBeUndefined();
    expect(commandHeaders({})).toBeUndefined();
  });

  it("runs each command once, then again only on refresh", async () => {
    const file = join(dir, "token-a");
    writeFileSync(file, "first\n");
    const provider = commandHeaders({ "cf-access-token": readToken(file) })!;
    expect(await provider(false)).toEqual({ "cf-access-token": "first" });
    writeFileSync(file, "second\n");
    expect(await provider(false)).toEqual({ "cf-access-token": "first" }); // cached
    expect(await provider(true)).toEqual({ "cf-access-token": "second" });
  });

  it("keeps the last good value when the command starts failing", async () => {
    const file = join(dir, "token-b");
    writeFileSync(file, "good\n");
    const provider = commandHeaders({ "cf-access-token": readToken(file) })!;
    expect(await provider(false)).toEqual({ "cf-access-token": "good" });
    rmSync(file);
    expect(await provider(true)).toEqual({ "cf-access-token": "good" });
  });

  it("skips the command when the Windows hook budget is exhausted", async () => {
    const provider = commandHeaders({ "x-test": "echo stale" }, Date.now() - 1)!;
    expect(await provider(false)).toEqual({});
  });

  it("leaves the header out when the command never worked", async () => {
    const provider = commandHeaders({ "cf-access-token": "exit 1", "x-other": "node -e \"process.exit(0)\"" })!;
    expect(await provider(false)).toEqual({});
  });
});

// Every entry point builds its own client, so a new one could pass `apiHeaders` and forget the
// command headers: on that host an expired SSO token would just fail. Checked over the source tree.
describe("every client builder", () => {
  it("passes apiHeadersCommand wherever it passes apiHeaders", () => {
    const src = fileURLToPath(new URL("..", import.meta.url));
    const files = readdirSync(src, { recursive: true, encoding: "utf8" }).filter(
      (f) => f.endsWith(".ts") && !f.endsWith(".test.ts")
    );
    const builders = files.filter((f) =>
      readFileSync(join(src, f), "utf8").includes("headers: cfg.apiHeaders,")
    );
    expect(builders.length).toBeGreaterThan(5);
    for (const f of builders) {
      const text = readFileSync(join(src, f), "utf8");
      const provider = /headersProvider: commandHeaders\(cfg\.apiHeadersCommand(?:, windowsDeadline)?\)/;
      expect(text.split(provider).length, f).toBe(text.split("headers: cfg.apiHeaders,").length);
    }
  });
});
