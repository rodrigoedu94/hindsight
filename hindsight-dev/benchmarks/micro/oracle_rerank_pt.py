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
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

from hindsight_api.engine.oracle_indb import OracleInDbCrossEncoder

# Question, subject, qualifier, answer, subject offset, gap before qualifier, RRF rank (1-based).
Case = tuple[str, str, str, str, int, int, int]
Pair = tuple[str, str]
CASES: list[Case] = [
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
Config = tuple[int, int, int]
CONFIGS: list[Config] = [
    (100, 384, 4000),
    (100, 384, 750),
    (100, 384, 600),
    (100, 384, 300),
    (100, 96, 4000),
    (80, 384, 4000),
]
FILL = "Arquivo municipal com atas, ofícios, registros públicos e anexos para conferência. " * 24


@dataclass(frozen=True)
class Quality:
    ndcg10: float
    hit1: int
    hit5: int


@dataclass(frozen=True)
class Measurement:
    local_ms: float
    pairs: int
    batches: int
    doc_bytes: int
    answer_visible: int
    quality: Quality


@dataclass(frozen=True)
class Summary:
    n_tokens_chars: Config
    samples: int
    local_ms_min_p50_p95_max: list[float]
    pairs: float
    batches: float
    doc_bytes: float
    answer_visible: float
    ndcg10: float
    hit1: float
    hit5: float


def corpus(case: Case) -> list[Pair]:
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


def terms(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}", text.casefold())) - {"para", "qual", "quem", "quanto", "quando", "onde"}


class LexicalClient:
    def __init__(self) -> None:
        self.documents: list[str] = []
        self.batches = 0

    async def fetch_json_table_batch(
        self, sql: str, items: Sequence[Mapping[str, str]], *, timeout: float | None = None
    ) -> list[int]:
        self.batches += 1
        self.documents.extend(row["d"] for row in items)
        return [len(terms(row["q"]) & terms(row["d"])) for row in items]


def quality(scores: Sequence[float], rank: int) -> Quality:
    """Only the answer document is relevant. Ties keep the original RRF order."""
    top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:10]
    position = top.index(rank - 1) + 1 if rank - 1 in top else 11
    return Quality(
        ndcg10=1 / math.log2(position + 1) if position <= 10 else 0,
        hit1=int(position == 1),
        hit5=int(position <= 5),
    )


async def measure(config: Config, case: Case, docs: list[Pair]) -> Measurement:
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
    if len(scores) != count or not client.documents:
        raise RuntimeError("Incomplete synthetic prediction")
    if not all(map(math.isfinite, scores)):
        raise ValueError("Non-finite synthetic prediction")
    return Measurement(
        local_ms=elapsed,
        pairs=len(client.documents),
        batches=client.batches,
        doc_bytes=sum(len(doc.encode()) for doc in client.documents),
        answer_visible=int(any(case[3] in doc for doc in client.documents)),
        quality=quality(scores, case[-1]),
    )


def latency_ms(rows: list[Measurement]) -> list[float]:
    times = sorted(row.local_ms for row in rows)
    p95 = times[math.ceil(0.95 * len(times)) - 1]
    return [round(x, 2) for x in (times[0], median(times), p95, times[-1])]


def summary(config: Config, rows: list[Measurement]) -> Summary:
    return Summary(
        n_tokens_chars=config,
        samples=len(rows),
        local_ms_min_p50_p95_max=latency_ms(rows),
        pairs=round(mean(row.pairs for row in rows), 4),
        batches=round(mean(row.batches for row in rows), 4),
        doc_bytes=round(mean(row.doc_bytes for row in rows), 4),
        answer_visible=round(mean(row.answer_visible for row in rows), 4),
        ndcg10=round(mean(row.quality.ndcg10 for row in rows), 4),
        hit1=round(mean(row.quality.hit1 for row in rows), 4),
        hit5=round(mean(row.quality.hit5 for row in rows), 4),
    )


async def run_round(
    data: list[tuple[Case, list[Pair]]], iteration: int, results: dict[Config, list[Measurement]]
) -> None:
    for i, (case, docs) in enumerate(data):
        shift = (iteration + i) % len(CONFIGS)
        for config in CONFIGS[shift:] + CONFIGS[:shift]:
            results[config].append(await measure(config, case, docs))


async def main() -> None:
    data = [(case, corpus(case)) for case in CASES]
    warmup: dict[Config, list[Measurement]] = {config: [] for config in CONFIGS}
    await run_round(data, 0, warmup)
    results: dict[Config, list[Measurement]] = {config: [] for config in CONFIGS}
    for iteration in range(1, len(CONFIGS) + 1):
        await run_round(data, iteration, results)
    for config, rows in results.items():
        print(json.dumps(asdict(summary(config, rows))))


if __name__ == "__main__":
    asyncio.run(main())
