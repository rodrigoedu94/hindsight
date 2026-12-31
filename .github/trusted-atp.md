# Parecer Oracle para merge e aceite da imagem

Atualizado em 31/12/2026 20:28 UTC por Claude Opus 5.6 (HIND-11).

Todo PR para `oracle-26ai` exige o contêiner. Nenhuma branch exige recibo ATP. O relatório do contêiner não equivale a um teste no ATP.

## Conferir o merge

[O evento workflow_run](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_run) inicia [o parecer independente](workflows/trusted-atp.yml) na branch padrão quando começa o pr-gate. O parecer confirma o SHA e o destino no GitHub. A chamada local a [oracle-adb-free.yml](workflows/oracle-adb-free.yml) usa a mesma revisão protegida. Não importe caches nem artefatos do workflow do candidato. Não habilite `pull_request_target`.

Cinco suítes e o canário usam seis bancos descartáveis em runners públicos diferentes. O executor e as suítes vêm da branch padrão. O manifesto do PR deve conter o piso completo e todo caso adicionado precisa ser executável pela suíte confiável. A conferência em outro runner lê o commit como dados e exige os seis relatórios da própria execução, todos os resultados e os dois replays terminais, sem pulos. Um erro de limpeza invalida a execução. Os testes Python importam a aplicação candidata. A revisão independente continua necessária para avaliar alterações que interfiram com o próprio processo de teste.

Os jobs do PR consultam a execução pelo workflow, evento, revisão da branch padrão e SHA do candidato. Não aceite como prova um nome de check, um ZIP do PR ou um diagnóstico disparado por `repository_dispatch`. Se faltar o gatilho ou mudar a base durante o teste, exija uma execução válida antes de integrar.

## Configurar com autorização do dono

- Criar um GitHub App exclusivo, sem webhook, instalado apenas neste repositório. Conceder apenas escrita de commit statuses além da leitura obrigatória de metadados. Registrar o App ID numérico para vincular a origem. O Client ID identifica o aplicativo ao emitir o token.
- Criar o ambiente `hindsight-atp-status` com regra de **branch** selecionada apenas para `oracle-26ai`, sem tags, curingas, refs de PR ou outras branches. Conferir que nenhum outro job solicita esse ambiente. As [regras do ambiente](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments) são aplicadas à referência da execução.
- Somente após verificar essa restrição, cadastrar no ambiente a variável `HINDSIGHT_ATP_STATUS_CLIENT_ID` e o segredo `HINDSIGHT_ATP_STATUS_PRIVATE_KEY` pelo canal seguro. Nunca expor a chave em variáveis, arquivos versionados, logs ou segredos gerais do repositório. A chave do executor ATP continua separada.
- Somente na janela da HIND-11, depois de conferir o aplicativo e o ambiente, definir a [variável do repositório](https://docs.github.com/en/actions/reference/workflows-and-actions/contexts#vars-context) `HINDSIGHT_ATP_STATUS_ENABLED` como `true`. A condição do job é avaliada antes de o ambiente ficar disponível. Sem a ativação, a conferência bloqueia o merge e o publicador não solicita o ambiente nem o token. O diagnóstico manual continua disponível. Após a ativação, o publicador também comunica falhas da verificação.
- O job de conferência exige os casos mínimos e os adicionais do manifesto candidato. O job de publicação não recebe checkout, caches nem artefatos. Só o resultado literal `success` gera aprovação. Sem publicação válida, manter o merge bloqueado.

## Exigir a origem

Preserve o `Deterministic Quality Gate` e todas as proteções vigentes. Exija adicionalmente `Hindsight ADB / release` para `oracle-26ai` e `Hindsight ADB / full` para `main`, cada um com a [origem restrita ao App](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches). Sem essa vinculação, um workflow do PR pode imitar o nome do check. Bloqueie a integração até confirmar o emissor, o SHA e o link da execução. Não aceite o emissor genérico do Actions. Confira a proteção após publicar o primeiro status e rejeite uma cópia de outro emissor.

## Liberar para deploy

Decisão do dono de 31/12/2026: nenhuma branch exige recibo ATP. `deploy/oracle-26ai` recebe, por fast-forward, um commit que já pertence a `oracle-26ai` e tem `Deterministic Quality Gate` verde. Um ruleset sem exceções exige esse check e proíbe force push e exclusão. A promoção não repete os testes, porque o commit já foi verificado.

O ATP é um teste opcional do deploy. Rode-o quando mudarem o banco, a wallet ou o driver Oracle. O healthcheck e a volta à versão anterior continuam obrigatórios no ai-vm.

O verificador `atp_receipt.py` permanece porque o parecer do contêiner usa o manifesto e as regras dele.

## Falha ou reversão

Mantenha o bloqueio até conferir a origem e a execução. Se houver suspeita de exposição, revogue a chave do App e suspenda a instalação. Restaure a última versão confiável por mudança revisada e repita as provas negativa e positiva antes de retomar. Nunca substitua uma falha por um status manual.
