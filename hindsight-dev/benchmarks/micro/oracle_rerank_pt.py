"""Offline PT-BR stress test of Oracle rerank input limits, without a database.

From the repo root with RAYON_NUM_THREADS=1 and HINDSIGHT_API_TOKENIZER_ENCODING=o200k_base, run
    uv run --frozen --package hindsight-dev python hindsight-dev/benchmarks/micro/oracle_rerank_pt.py

Times include predict() with a lexical stand-in for SQL. The run measures
input loss and local processing cost. It cannot estimate ONNX performance.
"""

import asyncio
import json
import math
import re
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

from hindsight_api.engine.oracle_indb import OracleInDbCrossEncoder

# Question, subject, qualifier, answer, subject offset, gap before qualifier, RRF rank (1-based).
CASES = [
    ("Quando vence a licença ambiental de Manaus?", "licença ambiental", "Manaus", "em abril", 30, 0, 7),
    ("Onde retirar o cartão escolar de Belém?", "cartão escolar", "Belém", "no terminal", 1200, 0, 94),
    ("Quanto custa a inscrição noturna em Recife?", "inscrição noturna", "Recife", "dez reais", 620, 170, 36),
    ("Quem aprova o auxílio transporte em Vitória?", "auxílio transporte", "Vitória", "a diretoria", 80, 360, 83),
    ("Qual o prazo do recurso administrativo de Natal?", "recurso administrativo", "Natal", "cinco dias", 800, 0, 58),
    ("Onde solicitar a segunda via em Curitiba?", "segunda via", "Curitiba", "no portal", 450, 480, 72),
    ("Quando começa a vacinação infantil de Cuiabá?", "vacinação infantil", "Cuiabá", "em junho", 1050, 90, 29),
    ("Quem coordena a coleta seletiva em João Pessoa?", "coleta seletiva", "João Pessoa", "a prefeitura", 150, 40, 99),
]
# Candidate count, token cap, Oracle character cap. Batch size 32 and concurrency 4 stay fixed.
CONFIGS = [(100, 384, 4000), (100, 384, 750), (100, 384, 600), (100, 384, 300), (100, 96, 4000), (80, 384, 4000)]
FILL = "Arquivo municipal com atas, ofícios, registros públicos e anexos para conferência. " * 24


def corpus(case):
    question, subject, place, answer, offset, gap, rank = case
    docs = []
    for i in range(1, 101):
        other = CASES[i % len(CASES)][1]
        text = f"Registro {i}. {other} em Macapá. "
        if i <= 5:
            text = f"Aviso {i}. {subject} em Macapá. "
        if i == 1 and place in {"Manaus", "Cuiabá"}:
            text = f"Ata sem deliberação sobre {subject} em {place}. "
        if i == 6:
            text = f"Índice municipal de {place}. Consulte a seção {subject.split()[0]}."
        if i == rank:
            text = f"{FILL[:offset]} {subject}. {FILL[:gap]} {place}, {answer}."
        docs.append((question, "[Date: 2026-01-01] " + (text + FILL)[:1550]))
    return docs


def terms(text):
    return set(re.findall(r"\w{3,}", text.casefold())) - {"para", "qual", "quem", "quanto", "quando", "onde"}


class LexicalClient:
    def __init__(self):
        self.rows = []
        self.batches = 0

    async def fetch_json_table_batch(self, sql, items, *, timeout):
        self.batches += 1
        self.rows.extend(items)
        return [len(terms(row["q"]) & terms(row["d"])) for row in items]


def quality(scores, rank):
    """Only the answer document is relevant. Ties keep the original RRF order."""
    top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:10]
    position = top.index(rank - 1) + 1 if rank - 1 in top else 11
    return {
        "ndcg10": 1 / math.log2(position + 1) if position <= 10 else 0,
        "hit1": int(position == 1),
        "hit5": int(position <= 5),
    }


async def measure(config, case, docs):
    count, tokens, chars = config
    encoder = OracleInDbCrossEncoder(database_url=None, max_chars=chars, batch_size=32, max_concurrent=4)
    client = LexicalClient()
    encoder._initialized = True
    encoder.max_tokens_per_candidate = tokens
    pairs = docs[:count]
    with patch.object(encoder, "_client", client):
        start = perf_counter()
        scores = await encoder.predict(pairs)
        elapsed = (perf_counter() - start) * 1000
    if len(scores) != count or not client.rows:
        raise RuntimeError("Incomplete synthetic prediction")
    if not all(map(math.isfinite, scores)):
        raise ValueError("Non-finite synthetic prediction")
    return {
        "local_ms": elapsed,
        "pairs": len(client.rows),
        "batches": client.batches,
        "doc_bytes": sum(len(row["d"].encode()) for row in client.rows),
        "answer_visible": int(any(case[3] in row["d"] for row in client.rows)),
        **quality(scores, case[-1]),
    }


def summary(config, rows):
    times = sorted(row["local_ms"] for row in rows)
    metrics = {key: round(mean(row[key] for row in rows), 4) for key in rows[0] if key != "local_ms"}
    p95 = times[math.ceil(0.95 * len(times)) - 1]
    return {
        "n_tokens_chars": config,
        "samples": len(rows),
        "local_ms_min_p50_p95_max": [round(x, 2) for x in (times[0], median(times), p95, times[-1])],
        **metrics,
    }


async def run_round(data, iteration, results):
    for i, (case, docs) in enumerate(data):
        shift = (iteration + i) % len(CONFIGS)
        for config in CONFIGS[shift:] + CONFIGS[:shift]:
            results[config].append(await measure(config, case, docs))


async def main():
    data = [(case, corpus(case)) for case in CASES]
    warmup = {config: [] for config in CONFIGS}
    await run_round(data, 0, warmup)
    results = {config: [] for config in CONFIGS}
    for iteration in range(1, len(CONFIGS) + 1):
        await run_round(data, iteration, results)
    for config, rows in results.items():
        print(json.dumps(summary(config, rows)))


if __name__ == "__main__":
    asyncio.run(main())
