# REVIEW.md — hindsight

## Revisão com evidências

Compare a base do PR com o SHA revisado. Examine os caminhos afetados, inclusive chamadores, testes e configuração. Aplique as regras específicas do repositório e preserve todos os critérios locais de bloqueio e aprovação.

- Informe o SHA no resumo. Para cada achado, cite o arquivo e a linha alterada, a condição que dispara o problema, o comportamento esperado e o impacto observado ou demonstrável. Mostre como o diff introduz ou agrava a falha.
- Sustente a conclusão com um teste reproduzível ou um caminho verificável no código. Distinga execução de análise estática. Nunca invente resultados nem exponha credenciais ou dados pessoais. Use valores fictícios nas reproduções.
- Classifique como **CRITICAL** uma falha grave demonstrada, como acesso indevido, perda de dados ou indisponibilidade. Use **WARNING** para outras regressões concretas e **SUGGESTION** para melhorias opcionais com benefício demonstrável.
- Agrupe ocorrências pela causa. Confira os comentários anteriores e o SHA atual. Evite repetir alertas, inclusive de outros revisores, ou reabrir problemas corrigidos sem nova evidência.
- Omita hipóteses sem evidência, preferências de estilo e problemas preexistentes sem relação com o diff. Se faltar contexto essencial, registre a limitação uma vez no resumo. Sem achados novos, responda brevemente.


## Validação Oracle

Use a [política de validação Oracle](hindsight-docs/docs/developer/oracle.md#oracle-validation-policy)
para mudanças que afetam esse backend. Registre separadamente a regressão em
Oracle Free no CI e o aceite no Autonomous dedicado de homologação, ambos no SHA
revisado. Se a instância dedicada não estiver comprovada ou o aceite não tiver
passado, registre a trava; não use produção nem trate o CI verde como aceite.
