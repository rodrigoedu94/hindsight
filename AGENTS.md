# AGENTS.md

See [CLAUDE.md](./CLAUDE.md) for project documentation and coding conventions.

## CodeScene
After changing code, run `code_health_review` on the changed files. If Code Health drops, fix the issues, run the review again, and use `code_health_score` to confirm the result. Before finishing, run `pre_commit_code_health_safeguard` and only stop when it passes.

## Revisão de PR no T3

Atualizado em 2026-12-21 06:42 UTC por Codex, LIN-594 e LIN-660.

Use shell POSIX e Python 3.11+. Aponte `AI_HUB_ROOT` para uma cópia confiável e limpa do [ai-hub desta revisão](https://github.com/rodrigoedu94/ai-hub/tree/7e84b5c0d8af661a65fb92ef82295faed0d509c3). DiffStat, NoProse e Folha de revisão conferem o SHA e recusam edições locais no hub. Siga `docs/governance/folha-revisao-pr.md` dessa cópia. Após o gate, execute as três ações na worktree do SHA revisado. Consulte o índice da issue no Linear.
