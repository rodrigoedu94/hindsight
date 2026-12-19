# AGENTS.md

See [CLAUDE.md](./CLAUDE.md) for project documentation and coding conventions.

## CodeScene
After changing code, run `code_health_review` on the changed files. If Code Health drops, fix the issues, run the review again, and use `code_health_score` to confirm the result. Before finishing, run `pre_commit_code_health_safeguard` and only stop when it passes.

## Revisão de PR no T3

Atualizado em 2026-12-19 01:37 UTC por Codex, LIN-594.

Use shell POSIX e Python 3.10+. Aponte `AI_HUB_ROOT` para uma cópia confiável e limpa do [ai-hub desta revisão](https://github.com/rodrigoedu94/ai-hub/tree/2f96a97fb41feb2ac4bb3f028688feff30b0819c). Antes de executar as ações, confirme a versão e a ausência de edições locais. Se a verificação falhar, pare.

```sh
hub=${AI_HUB_ROOT:-"$HOME/ai-hub"}
test "$(git -C "$hub" rev-parse HEAD)" = 2f96a97fb41feb2ac4bb3f028688feff30b0819c &&
  changes=$(git -C "$hub" status --porcelain) && test -z "$changes"
```

Siga `docs/governance/folha-revisao-pr.md` dessa cópia. Após o gate, execute DiffStat, NoProse e Folha de revisão na worktree do SHA revisado. Consulte o índice da issue no Linear.
