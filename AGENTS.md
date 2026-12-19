# AGENTS.md

See [CLAUDE.md](./CLAUDE.md) for project documentation and coding conventions.

## Revisão de PR no T3

Atualizado em 2026-12-19 01:31 UTC por Codex, LIN-594.

Use shell POSIX, Python 3.10+ e uma cópia confiável do ai-hub com o [cartógrafo do PR 233](https://github.com/rodrigoedu94/ai-hub/pull/233) em `$AI_HUB_ROOT` ou `$HOME/ai-hub`. Registre `git -C "${AI_HUB_ROOT:-$HOME/ai-hub}" rev-parse HEAD` e leia `docs/governance/folha-revisao-pr.md` nessa mesma versão. Após o gate, execute DiffStat, NoProse e Folha de revisão na worktree do SHA revisado. Localize os artefatos pelo índice da issue no Linear.
