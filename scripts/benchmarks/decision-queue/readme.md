# LIN-842 · Fila de decisões do filtro Delta

Atualizado em 26/12/2026 às 21:55 UTC por Codex, GPT-6.3 Astra.

[queue.patch](queue.patch) é o diferencial da terceira etapa de um ensaio isolado. A fila adia páginas que ainda não começaram a enviar decisões quando falta capacidade. Assim o worker pode liberar a vaga. A admissão continua responsável por reservar os tokens de cada envio. O limite é de três adiamentos por página e 180 segundos desde a entrada original na fila.

## Como conferir o arquivo

Na raiz deste fork, confira a integridade e os dois arquivos afetados sem aplicar o patch.

```sh
patch=scripts/benchmarks/decision-queue/queue.patch
echo "a22a937a2dfac80f9490601e39c8994a45c7a314f48d7e8bc7e54aa3b376b548  $patch" | sha256sum -c -
git apply --stat "$patch"
```

O patch se aplica a `stacks/hindsight/decision_quota.py` e `stacks/hindsight/install_quota.py` da sobreposição do laboratório **após a etapa 2**. Esses arquivos não fazem parte do fork. O ensaio usou o [código em 73256bb](https://github.com/rodrigoedu94/hindsight/tree/73256bb2ed0b455cf12afdeacd0544f500e2167a). Na base do rascunho, `344f354`, o conteúdo de `decision_model.py` já mudou. O instalador da etapa 2 recusaria essa versão. Para testar uma integração, é preciso revisar as mudanças no chamador e repetir o ensaio na nova base.

## Resultado com relógio virtual

A rajada sintética tinha 24 pedidos de fundo de 4 mil tokens estimados e um pedido interativo de 8 mil aos 7,5 s. O transporte respondeu imediatamente. Em cinco repetições pareadas, a etapa 2 enviou 16 decisões até 69 s. As oito restantes seguiram pelo caminho alternativo de atualização da página. A fila enviou as 24 até 129 s, sem duplicatas observadas. A interativa saiu aos 7,5 s nos dois casos.

O custo depende do agrupamento. Houve 47 adiamentos com 24 páginas de um lote e cinco com três páginas de oito lotes. A triagem continuou enviando oito fatos ao modelo de linguagem. O ensaio não mede a latência real, não comprova a meta de 95% e não tem recibo ATP. Este diretório não ativa a fila.
