# hindsight-agy-adapter

Standalone, zero-dependency Node ESM proof-of-concept adapter bringing Hindsight 1.4 Sessions tool streaming and `autoInject: "thoughts"` mid-turn delivery to Antigravity CLI (`agy`) using only public interfaces (`hooks.json`, the Hindsight HTTP Sessions API, and `~/.hindsight/coding-agent.json`).

Shared as a reference implementation for evaluating native support inside `@vectorize-io/hindsight-coding-agents`.

## Architecture

- `src/core/`: agent-agnostic session engine (`config.mjs`, `bank.mjs`, `http-client.mjs`, `state-store.mjs`, `thoughts.mjs`, `session-engine.mjs`, `dispatcher.mjs`).
- `src/adapters/antigravity.mjs`: Antigravity CLI adapter (camelCase payload parsing, `transcript_full.jsonl` fallback for truncated entries, subagent filtering, `injectSteps.systemMessage` output, and idempotent `hooks.json` installation/restoration).
- `src/cli.mjs`: CLI entry point (`install`, `uninstall`, `enable`, `disable`, `status`, `hook`, `worker`).

To support another agent, add a module under `src/adapters/<agent>.mjs` implementing `parseEvent`, `isSubagent`, `parseTranscriptLine`, `formatToolEvent`, `emitInject`, and `resolveOfficialCommand`.

## Usage

Requires Node `>=20.19.0`.

```sh
node src/cli.mjs install
node src/cli.mjs status
node src/cli.mjs disable
node src/cli.mjs enable
node src/cli.mjs uninstall
npm test
```

`install` backs up `~/.gemini/config/hooks.json`, disables the official `coding-agents` entry via `"enabled": false` to preserve single-writer ownership, and leaves unrelated third-party hooks untouched. `uninstall` restores the original enabled state.

## Configuration

Reads `~/.hindsight/coding-agent.json` (or `HINDSIGHT_AGY_ADAPTER_CONFIG`), honoring:

- `optInOnly`, `optInPaths`, and `requireGitRepo`
- `mapPathToBank` (longest normalized prefix) and `bankIdTemplate`
- `paths.<dir>` and `banks.<id>` overrides (`disabled`, `sessionsApi: false`, `autoInject`, `retainTags`, `retainMetadata`, `observationScopes`)
- `harnesses["antigravity-cli"].autoInject: "thoughts"` (not downgraded to `"reflect"`)

Optional environment variables for isolated testing:

- `HINDSIGHT_AGY_ADAPTER_FORCE_DOCUMENT_FALSE=1`: forces `session.document = false` without editing config.
- `HINDSIGHT_AGY_ADAPTER_STATE_DIR`: overrides the per-session state/queue directory.
- `HINDSIGHT_DISABLE_HOOKS=1`: makes every hook a no-op.

## Coexistence, Caveats, and Trade-offs

- **Timeouts and background execution:** `PreInvocation` and `Stop` use `timeout: 30` to match the official plugin when delegating excluded banks, `404`/`405`, or offline-before-open fallbacks. All foreground hooks queue locally and spawn a detached worker with `windowsHide: true`, and all `child_process` calls in `src/` pass `windowsHide: true` to avoid console window flashes on Windows.
- **Lock decoupling:** `PreInvocation` reads and clears deliverable thoughts under `thoughts.lock` / `delivery.json`, separate from `session.lock` held by the worker during HTTP `POST` calls.
- **Official plugin parity:** Defaults `observation_scopes` to `"shared"` (expanding `"per_source"` with deduplicated sorted `source:*` tags) and matches the official `DEFAULT_RETAIN_CONTEXT` string.
- **Reinstalling the official plugin:** Running `npx @vectorize-io/hindsight-coding-agents install` re-enables `coding-agents` in `hooks.json` without `"enabled": false`. Re-run `node src/cli.mjs install` afterward to restore single-writer ownership (`status` reports `conflictBothEnabled: true` if both are active).
- **Short turns and LLM cost:** Each thought check runs on the server and takes several seconds of LLM work. Very short turns can finish before a check completes, leaving the thought queued for the next invocation.
- **Not replicated from the official plugin:** `autoSeed`, `codebaseSurvey`, `recordUsage`, and `replayOrphanedSessions` outside the 15-minute retry window.
