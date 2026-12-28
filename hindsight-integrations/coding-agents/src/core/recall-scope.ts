// Updated 2026-12-28 05:36 UTC by Codex Astra (LIN-656).
import { createHash } from "node:crypto";
import { branchConflicts, conflicts, fromBranch } from "./scope-references";
import type { Config } from "./config";
import { probeGitLayout } from "./git-layout";
import { gitOrigin, type RepoRemote } from "./git-remote";
import { buildRetainStamp } from "./retain-stamp";
import { validScope, type RecallScope } from "./scoped-memories";

type Context = {
  cfg: Config;
  directory?: string;
  harness: string;
  prompt: string;
  client: { bank?: string };
};

type Checkout = Context & { directory: string };

function repoName(remote: RepoRemote) {
  const host = remote.url.includes("://") ? new URL(remote.url).host : remote.url.split(":")[0];
  return host.toLowerCase() === "github.com" ? remote.fullName : host + "/" + remote.fullName;
}

// Session defaults can legitimately select a shared bank, but they cannot
// establish the identity of a missing checkout or a different forge.
function repositoryAt(directory: string) {
  const layout = probeGitLayout(directory);
  if (layout.status !== "resolved" || layout.bare) return;
  const remote = gitOrigin(layout.commonDir);
  if (remote) return repoName(remote);
}

function scopeMetadata({ cfg, harness, client, directory }: Checkout) {
  const retainMetadata: Record<string, string> = { project: "{gitProject}" };
  for (const key of ["project", "repository", "issue", "pull_request"]) {
    const value = cfg.retainMetadata[key];
    if (value !== undefined) retainMetadata[key] = value;
  }
  const stamp = buildRetainStamp(
    { retainMetadata },
    { directory, harness, bankId: client.bank ?? "unknown" }
  );
  return stamp.metadata;
}

function matchesCheckout(meta: Record<string, string>, scope: RecallScope) {
  if (meta.repository !== undefined && meta.repository !== scope.repository) return false;
  return meta.issue === undefined || meta.issue === scope.issue;
}

function checkoutIdentity(ctx: Checkout, repository: string, meta: Record<string, string>) {
  const asOf = ctx.cfg.recallOptions.query_timestamp;
  if (asOf !== undefined && typeof asOf !== "string") return;
  return {
    project: meta.project,
    repository,
    issue: fromBranch(meta) ?? meta.issue,
    pull_request: meta.pull_request,
    asOf,
  };
}

function checkoutScope(ctx: Checkout): RecallScope | undefined {
  const repository = repositoryAt(ctx.directory);
  if (!repository) return;
  const meta = scopeMetadata(ctx);
  const scope = checkoutIdentity(ctx, repository, meta);
  if (!scope) return;
  if (!matchesCheckout(meta, scope) || !validScope(scope)) return;
  if (branchConflicts(meta.branch ?? "", scope)) return;
  if (!conflicts({ text: ctx.prompt, directory: ctx.directory, branch: meta.branch }, scope))
    return scope;
}

export function recallScope(ctx: Context): RecallScope | undefined {
  if (ctx.cfg.autoInject !== "scoped-recall" || !ctx.directory) return;
  if (process.env.GIT_DIR || process.env.GIT_WORK_TREE) return;
  try {
    return checkoutScope({ ...ctx, directory: ctx.directory });
  } catch {
    return;
  }
}

export function scopeKey(
  cfg: Config,
  bank: string | undefined,
  scope: RecallScope | undefined,
  { recallTags, epoch }: { recallTags?: string[]; epoch?: string }
) {
  if (!scope) return;
  const filters = [
    cfg.apiUrl,
    bank,
    scope,
    cfg.recallOptions,
    recallTags,
    cfg.recallTagsMatch,
    epoch,
  ];
  return createHash("sha256").update(JSON.stringify(filters)).digest("base64url");
}
