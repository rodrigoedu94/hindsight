# AGENTS.md

See [CLAUDE.md](./CLAUDE.md) for project documentation and coding conventions.

## CodeScene
After changing code, run `code_health_review` on the changed files. If Code Health drops, fix the issues, run the review again, and use `code_health_score` to confirm the result. Before finishing, run `pre_commit_code_health_safeguard` and only stop when it passes.

## Revisão de PR no T3

Atualizado em 2026-12-21 06:42 UTC por Codex, LIN-594 e LIN-660.

Use shell POSIX e Python 3.11+. Aponte `AI_HUB_ROOT` para uma cópia confiável e limpa do [ai-hub desta revisão](https://github.com/rodrigoedu94/ai-hub/tree/7e84b5c0d8af661a65fb92ef82295faed0d509c3). DiffStat, NoProse e Folha de revisão conferem o SHA e recusam edições locais no hub. Siga `docs/governance/folha-revisao-pr.md` dessa cópia. Após o gate, execute as três ações na worktree do SHA revisado. Consulte o índice da issue no Linear.

## Aceite Oracle do fork

Atualizado em 2026-12-31 20:31 UTC por Claude Opus 5.6, HIND-11. Em 31/12/2026, o dono retirou o recibo ATP como exigência de merge e de deploy ([decisão](https://linear.app/multi-agent-student/issue/HIND-11#comment-29ef395c)).

- **Merge de todo PR.** Exija o [parecer do contêiner](.github/trusted-atp.md) da branch padrão para o SHA completo do PR. Devem passar todos os grupos de `hindsight-api-slim/tests/atp_cases.json`, o canário, a volta e a limpeza. Ausência, falha, skip, resultado alterado ou origem não verificada bloqueiam o merge. Um diagnóstico manual não libera o PR. Mantenha a revisão independente e os outros gates.
- **Deploy.** Promova só commit de `oracle-26ai` com `Deterministic Quality Gate` verde, por fast-forward em `deploy/oracle-26ai`. Fixe o digest OCI da imagem, confira o healthcheck e mantenha pronta a volta à versão anterior. Não exija recibo ATP.
- **ATP opcional.** Rode-o quando mudarem o banco, a wallet ou o driver Oracle. Use o executor confiável do ai-vm e o Autonomous ATP isolado, nunca a produção. Valide o alvo por OCID e SQL antes de qualquer DDL. Use uma conta descartável por suíte, execute `python -m tests.e2e_oracle_smoke --require-atp --suite NOME` para cada grupo e confira a remoção por nome e ID. Nunca entregue perfil administrativo, chave de assinatura ou carteira ao checkout candidato.
- Na raiz, rode `/usr/bin/python3 -I -m unittest discover -s .github/scripts -p 'test_atp_*.py'` e repita com `'test_adb_*.py'`.
- Para regressão PostgreSQL separada, use `uv run pytest -m 'not oracle' -n0 tests/test_session_terminal_replay.py` em `hindsight-api-slim` com banco de teste.
