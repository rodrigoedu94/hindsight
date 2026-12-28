# Ativar o parecer ATP independente

Atualizado em 2026-12-28 06:41 UTC por Codex Astra (LIN-784).

O parecer cobre o SHA de origem do PR. A publicação de uma nota ATP e a autorização de merge continuam sendo operações distintas. O workflow não inicia o ATP, não assina recibos e não implanta serviços.

## O que conferir antes da ativação

1. Integrar a mudança na branch padrão protegida `deploy/v1.3.2-26ai` pelo fluxo atual, com revisão independente do SHA e os gates já exigidos. Esta mudança não pode atestar o próprio PR. Enquanto a versão anterior do verificador estiver na base, usar o mesmo manifesto de casos no PR de implantação.
2. Confirmar que [trusted-atp.yml](workflows/trusted-atp.yml), [atp_receipt.py](scripts/atp_receipt.py) e o manifesto mínimo estão na branch padrão. Conferir o acesso de leitura pública ao commit e a `refs/notes/hindsight-atp-v1`. A verificação não persiste credenciais de checkout. Conferir as variáveis de confiança existentes `HINDSIGHT_ATP_PUBLIC_KEY` e `HINDSIGHT_ATP_TARGET` com o responsável pelo executor.
3. Registrar os checks exigidos, suas origens e as demais proteções de cada destino. Até concluir os testes abaixo, manter o bloqueio operacional por revisão independente, inclusive para administradores.

O workflow atende apenas a PRs para `deploy/v1.3.2-26ai` e `main`. Antes de exigir o resultado em `main`, confirmar que os candidatos dessa linha incluem `hindsight-api-slim/tests/atp_cases.json` com a cobertura mínima da branch padrão e que o executor produz os três relatórios completos. A ausência do manifesto no SHA candidato bloqueia o aceite. Não substituir o manifesto ausente pelo da base.

## Configurar com autorização do dono

- Criar um GitHub App exclusivo, sem webhook, instalado apenas neste repositório. Conceder apenas escrita de commit statuses além da leitura obrigatória de metadados. Registrar o App ID numérico para vincular a origem. O Client ID identifica o aplicativo ao emitir o token.
- Criar o ambiente `hindsight-atp-status` com regra de **branch** selecionada apenas para `deploy/v1.3.2-26ai`, sem tags, curingas, refs de PR ou outras branches. Conferir que nenhum outro job solicita esse ambiente. O [evento pull_request_target](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#pull_request_target) usa a branch padrão. As [regras do ambiente](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments) são aplicadas à referência da execução.
- Somente após verificar essa restrição, cadastrar no ambiente a variável `HINDSIGHT_ATP_STATUS_CLIENT_ID` e o segredo `HINDSIGHT_ATP_STATUS_PRIVATE_KEY` pelo canal seguro. Nunca expor a chave em variáveis, arquivos versionados, logs ou segredos gerais do repositório. A chave do executor ATP continua separada.
- Depois de conferir o aplicativo e o ambiente, definir a [variável do repositório](https://docs.github.com/en/actions/reference/workflows-and-actions/contexts#vars-context) `HINDSIGHT_ATP_STATUS_ENABLED` como `true`. A condição do job é avaliada antes de o ambiente ficar disponível. Sem a ativação, a verificação roda e o publicador não solicita o ambiente nem o token. Isso não libera o merge. Após a ativação, o publicador também comunica falhas da verificação.
- O job de verificação lê o manifesto candidato como dados, mantém todos os casos mínimos e exige também os novos. O job de publicação não recebe checkout, caches nem artefatos. Só o resultado literal `success` gera aprovação. Sem publicação válida, manter o merge bloqueado.

## Validar e exigir a origem

1. Executar localmente `/usr/bin/python3 -I -m unittest discover -s .github/scripts -p 'test_atp_*.py'`. Usar um PR descartável sem recibo que substitua o verificador do candidato por sucesso incondicional. Alterar também o job do candidato. Confirmar que a execução confiável usou o SHA do workflow na branch padrão, falhou e publicou falha no SHA de origem do PR. Nunca integrar esse PR.
2. Verificar os dois destinos separadamente. Para `deploy/v1.3.2-26ai`, exigir `Hindsight ATP / release`. Para `main`, exigir `Hindsight ATP / full`, que soma as três suítes Oracle de `test.yml` ao aceite de release. Os jobs de `pr-gate.yml`, `oracle-integration-fork.yml` e `test.yml` continuam como verificações adicionais.
3. Em candidato revisado e com execução ATP autorizada, publicar a evidência assinada correspondente ao próprio SHA, árvore e imagem. Reexecutar a verificação ou aplicar um rótulo ao PR. Confirmar o resultado positivo, o link para a execução e a identidade do App. Após o primeiro resultado válido em cada destino, **adicionar** o respectivo check obrigatório com a origem restrita ao App ID. Preservar os demais checks, inclusive `Deterministic Quality Gate`, e reler as regras no GitHub. Não aceitar qualquer origem nem o emissor genérico de Actions.
4. No PR descartável, confirmar o bloqueio efetivo, mesmo com o job do candidato verde. Acrescentar um commit e confirmar que o êxito anterior não serve para o novo SHA. Em `main`, um recibo só de release também deve falhar. Guardar na issue os SHAs, a origem, os links e a leitura das regras, sem credenciais. Fechar o PR descartável.

Após squash, a imagem e a evidência de aceite precisam corresponder ao novo SHA (LIN-884). Não copiar notas de outro commit. Se mudar a branch padrão, revisar as regras do ambiente e testar novamente antes de liberar merges.

## Falha ou reversão

Em caso de indisponibilidade, manter o bloqueio de merge e investigar a execução confiável. Se houver suspeita de exposição, revogar a chave e suspender a instalação. Restaurar a última versão confiável por mudança revisada, repetir as provas negativa e positiva e confirmar a origem fixada antes de retomar. Nunca substituir uma falha por um status manual.
