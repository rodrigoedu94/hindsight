# AGENTS.md

See [CLAUDE.md](./CLAUDE.md) for project documentation and coding conventions.

## CodeScene
After changing code, run `code_health_review` on the changed files. If Code Health drops, fix the issues, run the review again, and use `code_health_score` to confirm the result. Before finishing, run `pre_commit_code_health_safeguard` and only stop when it passes.

## Revisão de PR no T3

Atualizado em 2026-12-21 06:42 UTC por Codex, LIN-594 e LIN-660.

Use shell POSIX e Python 3.11+. Aponte `AI_HUB_ROOT` para uma cópia confiável e limpa do [ai-hub desta revisão](https://github.com/rodrigoedu94/ai-hub/tree/7e84b5c0d8af661a65fb92ef82295faed0d509c3). DiffStat, NoProse e Folha de revisão conferem o SHA e recusam edições locais no hub. Siga `docs/governance/folha-revisao-pr.md` dessa cópia. Após o gate, execute as três ações na worktree do SHA revisado. Consulte o índice da issue no Linear.

## Aceite Oracle do fork

Somente o Autonomous ATP isolado atende ao aceite. O executor confiável do ai-vm deve validar o alvo por OCID e SQL antes de qualquer DDL, usar uma conta descartável por suíte e conferir a remoção por nome e ID. Nunca entregue o perfil administrativo, a chave de assinatura ou a carteira ao checkout candidato.

- Em `hindsight-api-slim`, o executor invoca `python -m tests.e2e_oracle_smoke --require-atp --suite NOME` para cada grupo de `tests/atp_cases.json`. Uma suíte isolada não libera a entrega.
- Na raiz, execute `/usr/bin/python3 -I -m unittest discover -s .github/scripts -p 'test_atp_*.py'`. O CI exige build e aceite assinados para o mesmo commit, árvore e digest OCI. Ausência de prova, skip, falha de reversão ou limpeza incompleta bloqueiam o gate.
- Para regressão PostgreSQL separada, use `uv run pytest -m 'not oracle' -n0 tests/test_session_terminal_replay.py` em `hindsight-api-slim` com banco de teste.
