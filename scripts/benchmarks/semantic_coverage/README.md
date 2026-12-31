# Cobertura semântica no Oracle

A LIN-870 mede quantas unidades criadas antes da instalação continuam sem
vínculo semântico válido. Uma unidade pode estar isolada por não ter vizinho
acima do limiar. O resultado não atribui a causa ao retain.

## Medição autorizada

Confirme o horário da instalação e o alvo no executor de confiança. Use uma
conexão Oracle nova, exclusiva, com leitura apenas e sem autocommit. O módulo
não abre conexões nem recebe credenciais.

```python
from semantic_count import measure

with connection as conn:
    totals = measure(conn, cutoff=deployment_time)
```

Passe um datetime com fuso. O corte é estrito sobre memory_units.created_at.
Uma memória criada exatamente no corte fica fora da coorte antiga. Um vínculo
válido com uma memória mais nova ainda conta nas duas direções.

O executor abre uma transação READ ONLY e limita a leitura a 120 mil unidades
e 500 mil vínculos de todos os tipos. As sondagens e a consulta compartilham
um orçamento de três segundos. Cada chamada recebe o tempo restante e o
executor descarta resultados tardios. O encerramento pode demorar mais.
Em erro, timeout ou excesso de volume, encerre a conexão e não publique totais
parciais. Não repita automaticamente.

A saída tem até oito linhas agrupadas por tipo e presença de vetor. As dez
primeiras colunas preservam a contagem de 28/12. As duas últimas contam
unidades antigas e antigas isoladas. Para estimar o máximo de candidatas a
recomposição, some old_isolated_units de world e experience com vetor.

- total_units = isolated_units + only_in + only_out + both_ways.
- legacy_only é um subconjunto das conectadas. Uma etiqueta ausente vale
  somente se as duas pontas existem e pertencem ao mesmo banco.
- A soma global de all_in deve coincidir com a de all_out.

## Ensaio sintético

Execute `python3 test_coverage.py` neste diretório com Python 3.11 ou superior.
O teste usa SQLite para comparar os totais com reference.sql e verifica os
limites do executor.

Use `python3 bench.py` **somente em contêiner Oracle Free descartável** com
FREEPDB1 na porta local 1521, driver oracledb e ORACLE_PASSWORD do contêiner.
O ensaio cria tabelas no schema SYSTEM, gera 90 mil unidades e 300 mil
vínculos e coleta os planos após cinco comparações. Descarte o contêiner
após a execução. Nunca use o gerador ou a referência sem limites para medir
um banco existente.
