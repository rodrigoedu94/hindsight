# Ativar o parecer ATP independente

Atualizado em 2026-12-30 00:28 UTC por Codex Astra (LIN-784 e LIN-884).

O parecer cobre o SHA de origem do PR. A publicação de uma nota ATP e a autorização de merge continuam sendo operações distintas. O workflow não inicia o ATP, não assina recibos e não implanta serviços.

## O que conferir antes da ativação

1. Integrar a mudança na branch padrão protegida `deploy/v1.3.2-26ai` pelo fluxo atual, com revisão independente do SHA e os gates já exigidos. Esta mudança não pode atestar o próprio PR. Enquanto a versão anterior do verificador estiver na base, usar o mesmo manifesto de casos no PR de implantação.
2. Confirmar que [trusted-atp.yml](workflows/trusted-atp.yml), [atp_receipt.py](scripts/atp_receipt.py) e o manifesto mínimo estão na branch padrão. Conferir o acesso de leitura pública ao commit e a `refs/notes/hindsight-atp-v1`. A verificação não persiste credenciais de checkout. Conferir as variáveis de confiança existentes `HINDSIGHT_ATP_PUBLIC_KEY` e `HINDSIGHT_ATP_TARGET` com o responsável pelo executor.
3. Registrar os checks exigidos, suas origens e as demais proteções de cada destino. Até concluir os testes abaixo, manter o bloqueio operacional por revisão independente, inclusive para administradores.

O [evento workflow_run](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_run) usa a branch padrão. A [política do GitHub](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target) impediu o início do evento anterior nos PRs [#127](https://github.com/rodrigoedu94/hindsight/actions/runs/52394939829) e [#128](https://github.com/rodrigoedu94/hindsight/actions/runs/52644264405). Mantenha essa política.

A conclusão do `pr-gate` de PR dispara a conferência mesmo se ele falhar. O verificador consulta os PRs abertos do SHA de origem e exige um único destino compatível. Usa o código de `github.workflow_sha` e lê o manifesto como objeto Git. O resultado do candidato, seus caches e seus artefatos não servem como prova. Se o PR remover ou renomear o gatilho, faltar confirmação do destino ou mudar o SHA, exija o parecer para a revisão atual antes do merge.

O workflow atende apenas a PRs para `deploy/v1.3.2-26ai` e `main`. Antes de exigir o resultado em `main`, confirmar que os candidatos dessa linha incluem `hindsight-api-slim/tests/atp_cases.json` com a cobertura mínima da branch padrão e que o executor produz os três relatórios completos. A ausência do manifesto no SHA candidato bloqueia o aceite. Não substituir o manifesto ausente pelo da base.

## Configurar com autorização do dono

- Criar um GitHub App exclusivo, sem webhook, instalado apenas neste repositório. Conceder apenas escrita de commit statuses além da leitura obrigatória de metadados. Registrar o App ID numérico para vincular a origem. O Client ID identifica o aplicativo ao emitir o token.
- Criar o ambiente `hindsight-atp-status` com regra de **branch** selecionada apenas para `deploy/v1.3.2-26ai`, sem tags, curingas, refs de PR ou outras branches. Conferir que nenhum outro job solicita esse ambiente. As [regras do ambiente](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments) são aplicadas à referência da execução.
- Somente após verificar essa restrição, cadastrar no ambiente a variável `HINDSIGHT_ATP_STATUS_CLIENT_ID` e o segredo `HINDSIGHT_ATP_STATUS_PRIVATE_KEY` pelo canal seguro. Nunca expor a chave em variáveis, arquivos versionados, logs ou segredos gerais do repositório. A chave do executor ATP continua separada.
- Depois de conferir o aplicativo e o ambiente, definir a [variável do repositório](https://docs.github.com/en/actions/reference/workflows-and-actions/contexts#vars-context) `HINDSIGHT_ATP_STATUS_ENABLED` como `true`. A condição do job é avaliada antes de o ambiente ficar disponível. Sem a ativação, a verificação roda e o publicador não solicita o ambiente nem o token. Isso não libera o merge. Após a ativação, o publicador também comunica falhas da verificação.
- O job de verificação lê o manifesto candidato como dados, mantém todos os casos mínimos e exige também os novos. O job de publicação não recebe checkout, caches nem artefatos. Só o resultado literal `success` gera aprovação. Sem publicação válida, manter o merge bloqueado.

## Validar e exigir a origem

1. Executar localmente `/usr/bin/python3 -I -m unittest discover -s .github/scripts -p 'test_atp_*.py'`. Usar um PR descartável sem recibo que substitua o verificador do candidato por sucesso incondicional. Alterar também o job do candidato. Confirmar que a execução confiável usou o SHA do workflow na branch padrão, falhou e publicou falha no SHA de origem do PR. Nunca integrar esse PR.
2. Verificar os dois destinos separadamente. Para `deploy/v1.3.2-26ai`, exigir `Hindsight ATP / release`. Para `main`, exigir `Hindsight ATP / full`, que soma as três suítes Oracle de `test.yml` ao aceite de release. Os jobs de `pr-gate.yml`, `oracle-integration-fork.yml` e `test.yml` continuam como verificações adicionais.
3. Em candidato revisado e com execução ATP autorizada, publicar a evidência assinada correspondente ao próprio SHA, árvore e imagem. Reexecutar o `pr-gate` do PR no mesmo SHA e acompanhar a nova execução de `Trusted ATP verdict`. Repetir após uma troca de destino. Um rótulo isolado não dispara o parecer. Confirmar o resultado positivo, o link para a execução e a identidade do App. Após o primeiro resultado válido em cada destino, **adicionar** o respectivo check obrigatório com a origem restrita ao App ID. Preservar os demais checks, inclusive `Deterministic Quality Gate`, e reler as regras no GitHub. Não aceitar qualquer origem nem o emissor genérico de Actions.
4. No PR descartável, confirmar o bloqueio efetivo, mesmo com o job do candidato verde. Acrescentar um commit e confirmar que o êxito anterior não serve para o novo SHA. Em `main`, um recibo só de release também deve falhar. Guardar na issue os SHAs, a origem, os links e a leitura das regras, sem credenciais. Fechar o PR descartável.

Se mudar a branch padrão, revisar as regras do ambiente e testar novamente antes de liberar merges.

## Verificar o commit integrado após o squash

A [decisão de 28/12](https://linear.app/multi-agent-student/issue/LIN-884#comment-0a6bbd27-996a-47dc-beb8-9a1b6711824f) mantém o squash. No push, a ausência da nota do novo SHA explica apenas a falha de `Verify ATP release receipt` e de `Require the ATP verdict`. Confira todos os demais passos. Investigue separadamente falha de fetch, assinatura inválida, divergência ou outro erro. O push permanece bloqueado mesmo quando as árvores coincidem. Só peça nova rodada se precisar homologar o commit final.

1. Confirme no GitHub o SHA completo do squash e a ponta de `deploy/v1.3.2-26ai`. Registre a árvore, o manifesto desse commit e o ID da execução de push. Se a ponta mudar, refaça a seleção.
2. Com autorização para o build, confira a revisão aprovada do [executor do ai-vm](https://github.com/rodrigoedu94/ai-vm/blob/0cb4b9cf6be53a3e0c4638373a1db2dd8a2a58d8/scripts/hindsight_atp/README.md). Se necessário, inclua só o SHA escolhido em `ATP_SOURCES` por PR revisado. Preserve a receita de produção. Fixe na política privada SHA, árvore, revisão do ai-vm, digest OCI da imagem construída, alvo, migração e imagem de reversão.
3. Aguarde uma janela autorizada e exclusiva no ATP isolado. Use a trava e o diário do executor. Confira OCID e SQL antes de DDL, conta descartável por suíte, todos os casos e cenários e remoção por nome e ID sem resíduos. Se houver interrupção, confira diário, trava, contêiner e schemas antes de retomar. Mantenha carteira, chaves e perfil administrativo fora do checkout.
4. Só com autorização de publicação, anexe as declarações assinadas de build e aceite ao SHA integrado em `refs/notes/hindsight-atp-v1`. Preserve as notas existentes. Se a referência avançar, confira a nova ponta antes de publicar. Nunca copie a nota do PR nem force a atualização.
5. Em clone limpo do fork com o verificador revisado da branch padrão, use a chave **pública** em `ATP_TRUSTED_KEY` e o alvo em `ATP_TARGET_FINGERPRINT`. Obtenha `SQUASH_SHA`, `VM_SHA` e `IMAGE_DIGEST` da seleção aprovada, independentemente da nota. Execute na raiz com interrupção ao primeiro erro.

```sh
set -eu
export ATP_HEAD_SHA="${SQUASH_SHA:?}" ATP_SCOPE=release
git fetch --no-tags --no-recurse-submodules origin refs/heads/deploy/v1.3.2-26ai
test "$(git rev-parse FETCH_HEAD)" = "$ATP_HEAD_SHA"
/usr/bin/python3 -I .github/scripts/atp_receipt.py --integrated "${VM_SHA:?}" "${IMAGE_DIGEST:?}"
git rev-parse refs/notes/hindsight-atp-v1
```

6. Registre SHA, árvore, revisão do verificador e do ai-vm, digest, blob da nota e referência lida. A execução comum do CI verifica a concordância das declarações assinadas. O modo `--integrated` também compara receita e imagem com a seleção externa. Qualquer divergência bloqueia o artefato. Reconstruir a imagem pode alterar o digest.
7. Após a releitura válida, [reexecute o push original](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs). Confira o SHA da execução, o verificador efetivamente usado e os jobs `Verify ATP release receipt` e `Deterministic Quality Gate`, inclusive o último passo. Se a execução expirou, use `workflow_dispatch` de `pr-gate` na branch e confirme o SHA resolvido. Guarde os links e confira a ponta novamente. Essa prova não autoriza deploy.

## Falha ou reversão

Em caso de indisponibilidade, manter o bloqueio de merge e investigar a execução confiável. Se houver suspeita de exposição, revogar a chave e suspender a instalação. Restaurar a última versão confiável por mudança revisada, repetir as provas negativa e positiva e confirmar a origem fixada antes de retomar. Nunca substituir uma falha por um status manual.
