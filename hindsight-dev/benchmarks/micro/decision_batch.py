"""How many questions one decision-model request can hold before its answers change (#6315).

Each theme is a page with memories that bear on it, near misses that share its words, and filler
about other subjects. The same memories are asked in batches of growing size and in several
question formats, so a verdict that changes is the batch's or the format's doing.

One batch is one request, never split: a batch the endpoint finds too long is reported as an error.
Set ``HINDSIGHT_API_DECISION_MODEL_*`` and run::

    decision-batch-bench --sizes 8 16 32 --themes atlas --formats repeat compact --out run.json
"""

import argparse
import asyncio
import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path

from hindsight_api.engine.decision_model import (
    _PAGE_IMPACT_BATCH_INSTRUCTIONS,
    _PAGE_IMPACT_BATCH_OPTIONS,
    DecisionAnswer,
    DecisionModel,
    DecisionQuestion,
    DecisionResponse,
    decision_engine,
)
from hindsight_api.engine.remote_retry import acall_with_retry
from rich.console import Console
from rich.table import Table

console = Console(width=170)

#: How sure a "no" must be to drop its memory, as reported: any "no", the default, near certainty.
CERTAINTIES = (0.0, 0.7, 0.9)


@dataclass(frozen=True)
class Theme:
    topic: str
    page: str
    relevant: tuple[str, ...]
    near_misses: tuple[str, ...]


THEMES: dict[str, Theme] = {
    "atlas": Theme(
        topic="What is the state and plan of the Atlas project, the move of the billing database to PostgreSQL?",
        page=(
            "# Atlas\n\n## Plan\nBilling moves from MySQL 8 to PostgreSQL 18 on 14 March, in one weekend window. "
            "Marta Reis leads it.\n\n## How\nChange data capture runs on Debezium through the shared Kafka cluster. "
            "Northwind Hosting provides the new servers in Porto.\n\n## Risks\nThe invoice export job still uses "
            "MySQL-only syntax. Finance closes the quarter on 31 March and needs billing up.\n"
        ),
        relevant=(
            "Northwind Hosting announced a power maintenance in Porto on 14 and 15 March.",
            "Marta Reis starts parental leave on 1 March.",
            "The Kafka cluster will be unavailable on the second weekend of March.",
            "Finance brought the quarter close forward to 20 March.",
            "Debezium 3 has a known bug that drops rows with zero dates.",
            "The invoice export job was rewritten in standard SQL.",
            "The company froze all production changes between 10 and 20 March.",
            "Ivo Lima will replace Marta Reis on every project she leads.",
            "PostgreSQL 18.2 fixes a crash in logical replication.",
            "The security team requires encryption at rest on any new database server.",
            "Billing table row counts doubled since January.",
            "Support asked that customers be told a week before any billing downtime.",
        ),
        near_misses=(
            "The analytics team uses BigQuery for its dashboards.",
            "Marta Reis's cousin opened a bakery in Lisbon.",
            "The HR system's MySQL licence question was settled in 2023.",
            "The office coffee machine is replaced in March.",
            "The search service moved from Solr to Elasticsearch last year.",
            "The marketing site moved from WordPress to a static generator.",
            "The recruiting team hired two designers.",
            "The mobile app now supports dark mode.",
        ),
    ),
    "preferences": Theme(
        topic="What are the user's durable collaboration preferences?",
        page=(
            "# Preferences\n\nThe user prefers concise answers.\n\n## Reviews\n"
            "They want risks listed before suggestions.\n"
        ),
        relevant=(
            "The user prefers bullet points over prose.",
            "The user asked to always see the command output, not a summary.",
            "The user dislikes emojis in documents.",
            "The user wants dates written as YYYY-MM-DD.",
            "The user said to stop asking for confirmation on small edits.",
            "The user reads replies on a phone most evenings.",
            "The user asked for sources with every claim.",
            "The user got annoyed when the assistant repeated the question back.",
            "The user wants one question at a time.",
            "The user prefers to be told bad news first.",
            "The user wants failed tests shown in full.",
            "The user prefers replies in Portuguese.",
        ),
        near_misses=(
            "The build server runs Linux.",
            "The nightly backup finished at 02:14.",
            "The invoices table has a new index.",
            "The staging certificate expires in May.",
            "The API returns 404 for deleted items.",
            "A queue worker restarted twice on Monday.",
            "The team repository has 412 open issues.",
            "The linter now checks Python import order.",
        ),
    ),
    "clinica": Theme(
        topic="Como funciona e o que está planejado para o agendamento de consultas da clínica Boa Vista?",
        page=(
            "# Agendamento\n\n## Hoje\nOs pacientes marcam consulta pelo WhatsApp e a recepcionista Lúcia confirma "
            "na agenda do Google.\n\n## Plano\nTrocar para o sistema AgendaMed em 2 de maio. O doutor Paulo atende "
            "terças e quintas, na sala 3.\n\n## Riscos\nA internet da clínica cai com chuva forte.\n"
        ),
        relevant=(
            "A Lúcia pediu demissão e sai no fim de abril.",
            "O AgendaMed aumentou a mensalidade em 40%.",
            "O doutor Paulo vai atender também às sextas.",
            "A sala 3 fica em reforma durante todo o mês de maio.",
            "O WhatsApp vai cobrar por mensagem de empresas a partir de abril.",
            "A clínica contratou uma segunda linha de internet por fibra.",
            "Quatro em cada dez pacientes faltam sem avisar.",
            "O AgendaMed não importa dados da agenda do Google.",
            "Dia 2 de maio foi decretado feriado municipal.",
            "Os pacientes idosos preferem ligar em vez de escrever.",
            "O convênio exige o número da guia antes de confirmar o horário.",
            "O doutor Paulo entra em férias na primeira quinzena de maio.",
        ),
        near_misses=(
            "A padaria Boa Vista abriu uma filial no centro.",
            "O time de futebol do bairro treina às quintas.",
            "A escola municipal trocou o fornecedor da merenda.",
            "O preço do café subiu 12% no atacado.",
            "O museu da cidade reabre em julho.",
            "A oficina do Carlos passou a aceitar cartão.",
            "O filme novo estreia na sexta-feira.",
            "A biblioteca recebeu trezentos livros usados.",
        ),
    ),
    "study": Theme(
        topic="What do we know about the Halden sleep study and how solid are its findings?",
        page=(
            "# Halden sleep study\n\n## Design\n240 night-shift nurses wore Oriel wristbands for six weeks. Half took "
            "a 20-minute nap at 3 am.\n\n## Findings\nNappers made 18% fewer charting errors.\n\n## Limits\n"
            "One hospital, no blinding. Dr Inge Moe runs the analysis in R.\n"
        ),
        relevant=(
            "Oriel recalled its wristbands because they undercount short sleep.",
            "31 nurses dropped out before week four, most of them nappers.",
            "Dr Inge Moe disclosed a consulting contract with a mattress company.",
            "A hospital in Bergen repeated the protocol and found no effect.",
            "Charting software was upgraded in week three and now blocks common errors.",
            "The journal asked the authors to publish their raw data.",
            "The error counts were scored by nurses who knew who had napped.",
            "The effect disappears when the two busiest wards are removed.",
            "A reviewer found that the R script counted some shifts twice.",
            "The nap group had two extra staff on most nights.",
            "The ethics board extended the study by another six weeks.",
            "Most participants drank coffee right after the nap.",
        ),
        near_misses=(
            "The Halden bridge was repainted last summer.",
            "A new cafeteria opened in the railway station.",
            "The city marathon had 9,000 runners.",
            "Lithium prices fell for the third month.",
            "The airline added a direct flight to Oslo.",
            "A football club signed a new goalkeeper.",
            "The library extended its opening hours.",
            "The phone maker delayed its folding model.",
        ),
    ),
    # The hard one: every memory is about the project, and only some belong on this page. The other
    # themes are answered with near certainty, so they cannot tell a good threshold from a bad one.
    "conventions": Theme(
        topic="What are the Lumen project's conventions for code style, testing, releases and pull requests?",
        page=(
            "# Lumen conventions\n\n## Code\nTypeScript in strict mode, small modules, no default exports.\n\n"
            "## Tests\nEvery bug fix comes with a test that failed before it. Vitest, no snapshots.\n\n## Releases\n"
            "Tagged from main on Tuesdays. The changelog is written by hand.\n\n## Pull requests\n"
            "One reviewer, squash merge, title starts with the ticket.\n"
        ),
        relevant=(
            "The Lumen team agreed to drop the hand-written changelog and generate it from commit titles.",
            "A pull request in Lumen was sent back because it added a snapshot test.",
            "Lumen now needs two reviewers for anything that touches billing.",
            "Dana asked for error messages in Lumen to end without a period.",
            "Lumen's Tuesday release was moved to Thursday for good.",
            "The team stopped using enums in Lumen and prefers string unions.",
            "Hotfixes in Lumen may skip the release train when the on-call engineer approves.",
            "The linter in Lumen fails the build on unused imports since this week.",
            "Lumen merges were switched from squash to rebase to keep authorship.",
            "In Lumen, integration tests live next to the module they cover.",
            "Reviewers in Lumen are asked to answer within one working day.",
            "The Lumen team writes dates in UTC in code and logs.",
        ),
        near_misses=(
            "Lumen's staging server ran out of disk on Friday and was cleaned up.",
            "The Lumen search page loads in 1.2 seconds after the index was added.",
            "Dana fixed the login loop in Lumen by clearing a stale cookie.",
            "Lumen has 340 paying customers.",
            "The Lumen database was upgraded to PostgreSQL 18 last night.",
            "A customer asked for dark mode in Lumen.",
            "Lumen's payment webhook retried 14 times during the outage.",
            "Lumen's hosting bill went up by 9% in November.",
        ),
    ),
}

_PLACES = ("Quito", "Osaka", "Tampere", "Nairobi", "Leeds", "Perth", "Tulsa", "Cusco", "Gdansk", "Hobart")
_THINGS = ("tram line", "chess club", "ceramics fair", "public pool", "opera house", "bird reserve", "book market")
_EVENTS = (
    "opened a second entrance",
    "won a regional award",
    "changed its logo",
    "raised ticket prices by 5%",
    "is closed for repainting",
    "published its yearly report",
    "started selling postcards",
    "hired a new guide",
    "extended its summer season",
    "moved its archive online",
    "celebrated its 30th year",
    "added a wheelchair ramp",
    "replaced its lighting",
    "banned glass bottles",
    "lost a sponsor",
)
FILLER = [f"The {place} {thing} {event}." for place, thing, event in product(_PLACES, _THINGS, _EVENTS)]


@dataclass(frozen=True)
class Batch:
    state: str
    questions: dict[str, DecisionQuestion]


def _question(memory: str, instructions: str, criteria: dict[str, str | None]) -> DecisionQuestion:
    return DecisionQuestion(type="choice", instructions=f"New memory: {memory}\n\n{instructions}", criteria=criteria)


def _repeat(theme: Theme, memories: list[str]) -> Batch:
    """The page once; the full instructions and options with every memory."""
    return Batch(
        state=f"Page topic: {theme.topic}\n\nThe page as it reads now:\n{theme.page}",
        questions={
            f"m{i}": _question(memory, _PAGE_IMPACT_BATCH_INSTRUCTIONS, _PAGE_IMPACT_BATCH_OPTIONS)
            for i, memory in enumerate(memories)
        },
    )


def _compact(theme: Theme, memories: list[str]) -> Batch:
    """The instructions once, in the state; every memory brings only itself and the option names."""
    options = "\n".join(f"- {key}: {text}" for key, text in _PAGE_IMPACT_BATCH_OPTIONS.items())
    return Batch(
        state=(
            f"Page topic: {theme.topic}\n\nEach question gives one new memory. {_PAGE_IMPACT_BATCH_INSTRUCTIONS}\n"
            f"Options:\n{options}\n\nThe page as it reads now:\n{theme.page}"
        ),
        questions={
            f"m{i}": _question(
                memory, "Does it concern the page's topic?", dict.fromkeys(_PAGE_IMPACT_BATCH_OPTIONS, "")
            )
            for i, memory in enumerate(memories)
        },
    )


def _yes_no(theme: Theme, memories: list[str]) -> Batch:
    """As ``_compact``, as a yes/no question: one probability and no options to list."""
    return Batch(
        state=(
            f"Page topic: {theme.topic}\n\nEach question gives one new memory. {_PAGE_IMPACT_BATCH_INSTRUCTIONS}\n\n"
            f"The page as it reads now:\n{theme.page}"
        ),
        questions={
            f"m{i}": DecisionQuestion(
                type="noul", instructions=f"New memory: {memory}\n\nDoes it concern the page's topic?"
            )
            for i, memory in enumerate(memories)
        },
    )


FORMATS: dict[str, Callable[[Theme, list[str]], Batch]] = {
    "repeat": _repeat,
    "compact": _compact,
    "yes_no": _yes_no,
}


def _p_no(answer: DecisionAnswer | None) -> float:
    """How sure the answer is that the memory can be dropped; no answer is no reason to drop."""
    if answer is None:
        return 0.0
    if answer.noul is not None:
        return 1 - answer.noul if answer.noul < 0.5 else 0.0
    probabilities = answer.probabilities
    choice = answer.choice or max(probabilities, key=lambda key: probabilities[key], default="yes")
    return probabilities.get("no", 0.0) if choice == "no" else 0.0


@dataclass
class Run:
    theme: str
    format: str
    size: int
    order: int
    requests: int = 0
    input_tokens: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)
    #: P(no) by memory, for those that were answered.
    p_no: dict[str, float] = field(default_factory=dict)

    def kept(self, memories: tuple[str, ...] | list[str], certainty: float) -> str:
        asked = [self.p_no[memory] for memory in memories if memory in self.p_no]
        return f"{sum(p <= certainty for p in asked)}/{len(asked)}"


async def _ask(model: DecisionModel, batch: Batch) -> DecisionResponse:
    """One request with the client's retries. Not ``model.ask``, which halves a batch over the window."""
    return await acall_with_retry(
        lambda: model._ask_once(batch.state, batch.questions, None),
        policy=model.retry_policy,
        budget=model.retry_policy.new_budget(),
        provider=f"decision_model:{model.provider}",
    )


async def measure(model: DecisionModel, run: Run) -> Run:
    theme, size, order = THEMES[run.theme], run.size, run.order
    core = [*theme.relevant, *theme.near_misses]
    total = -(-len(core) // size) * size
    memories = core + random.Random(order).sample(FILLER, total - len(core))
    random.Random(order).shuffle(memories)
    for start in range(0, total, size):
        part = memories[start : start + size]
        batch = FORMATS[run.format](theme, part)
        started = time.perf_counter()
        try:
            reply = await _ask(model, batch)
        except Exception as e:
            run.errors.append(str(e)[:200])
            continue
        run.seconds += time.perf_counter() - started
        run.requests += 1
        run.input_tokens += reply.usage.input_tokens
        run.p_no |= {memory: _p_no(reply.answers.get(f"m{i}")) for i, memory in enumerate(part)}
    return run


def _row(run: Run) -> list[str]:
    theme = THEMES[run.theme]
    filler = [memory for memory in run.p_no if memory not in {*theme.relevant, *theme.near_misses}]
    kept = [run.kept(*cell) for cell in product((theme.relevant, theme.near_misses, filler), CERTAINTIES)]
    return [
        run.theme, run.format, str(run.size), str(run.order), str(run.requests), str(run.input_tokens),
        f"{run.input_tokens / max(1, len(run.p_no)):.0f}", f"{run.seconds / max(1, run.requests):.1f}",
        str(len(run.errors)), *kept,
    ]  # fmt: skip


def report(runs: list[Run]) -> None:
    columns = ["theme", "format", "size", "order", "req", "tokens", "tok/q", "s/req", "err"]
    columns += [f"{group} {certainty:g}" for group, certainty in product(("relevant", "near", "filler"), CERTAINTIES)]
    table = Table(*columns, title="memories kept, by how sure a 'no' must be to drop one")
    for run in runs:
        table.add_row(*_row(run))
    console.print(table)
    for error in sorted({error for run in runs for error in run.errors}):
        console.print(f"error: {error}", style="red")


async def _main(args: argparse.Namespace) -> None:
    model = decision_engine("reflect")
    if model is None:
        raise SystemExit("no decision model: set HINDSIGHT_API_DECISION_MODEL_PROVIDER, _MODEL, _BASE_URL and _API_KEY")
    try:
        runs = [
            await measure(model, Run(*cell)) for cell in product(args.themes, args.formats, args.sizes, args.orders)
        ]
    finally:
        await model._session.get().close()
    report(runs)
    if args.out:
        args.out.write_text(json.dumps([asdict(run) for run in runs], ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    parser.add_argument("--themes", nargs="+", choices=THEMES, default=list(THEMES))
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--orders", type=int, nargs="+", default=[1], help="shuffle seeds for the same memories")
    parser.add_argument("--out", type=Path, help="write every run, with each memory's P(no), as JSON")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
