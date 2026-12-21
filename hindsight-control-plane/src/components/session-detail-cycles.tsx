"use client";

import { useMemo, useState } from "react";
import { Check, CircleStop, Sparkle } from "lucide-react";
import type { SessionDetail as Session, SessionMomentRecord, SessionThoughtLog } from "@/lib/api";
import {
  checkSummary,
  CYCLE_STAGES,
  cycleOf,
  STAGE_EXITS,
  type CycleStage,
  type FlowKey,
  type StopTone,
  type TraceGroup,
  type TraceStep,
} from "@/lib/sessions";
import { cn } from "@/lib/utils";
import { SessionTrace } from "./session-trace";
import {
  checkKey,
  cycleSentence,
  OUTCOME_COLOR,
  OUTCOME_ORDER,
  outcomeHead,
  outcomePill,
  seconds,
  STOP_STYLE,
  type Opened,
  type Outcome,
  type Translate,
} from "./session-detail-model";
import { buildCycleMarks, buildCycleStageView } from "./session-detail-trace-model";
import { Section, VerdictBadge } from "./session-detail-rows";

type TracePassthroughProps = Omit<
  Parameters<typeof SessionTrace>[0],
  "marks" | "marksOnly" | "detail" | "t" | "locale"
>;

function stageCardClass(passed: boolean, stopped: boolean, isEnd: boolean, tone: StopTone) {
  if (passed) return STOP_STYLE[isEnd ? tone : "done"];
  if (stopped) {
    return cn(STOP_STYLE[tone], "shadow-sm ring-2 ring-border ring-offset-1 ring-offset-card");
  }
  return "border-dashed border-border text-muted-foreground/70";
}

function CycleStageItem({
  stage,
  index,
  reached,
  end,
  t,
}: {
  stage: CycleStage;
  index: number;
  reached: number;
  end: { stage: CycleStage; exit: FlowKey | null; tone: StopTone };
  t: Translate;
}) {
  const view = buildCycleStageView({ stage, index, reached, end, t });
  const connectorClass =
    index <= reached ? "bg-primary/60" : "border-t border-dashed border-border";
  return (
    <li className="flex min-w-0 flex-1 items-start">
      {index > 0 && <span className={cn("mt-4 h-0.5 w-4 shrink-0", connectorClass)} />}
      <div className="min-w-0 flex-1">
        <div
          className={cn(
            "flex min-h-8 items-center gap-1.5 rounded-lg border px-2 py-1.5 text-xs font-medium",
            stageCardClass(view.passed, view.stopped, index === reached, end.tone)
          )}
        >
          {view.passed && <Check className="h-3 w-3 shrink-0" aria-hidden />}
          {!view.passed && view.stopped && <CircleStop className="h-3 w-3 shrink-0" aria-hidden />}
          <span className="min-w-0 break-words">{view.label}</span>
        </div>
        {view.stopped && stage !== "verdict" && (
          <div className="mt-1 text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
            {t("cycleStopped")}
          </div>
        )}
        {STAGE_EXITS[stage].length > 0 && (
          <div className="mt-1 text-[10px] leading-tight text-muted-foreground/70">
            {view.otherExits.map((x) => t(`flow.${x}`)).join(" · ")}
          </div>
        )}
      </div>
    </li>
  );
}

function CycleCardBanner({
  check,
  note,
  reason,
  t,
  onOpen,
}: {
  check: SessionMomentRecord;
  note: SessionThoughtLog | undefined;
  reason: string | null;
  t: Translate;
  onOpen: (item: Opened) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onOpen(note ? { kind: "thought", note } : { kind: "moment", check })}
      className="block w-full rounded-lg border border-border/60 bg-muted/30 p-3 text-left transition-colors hover:bg-muted/60"
    >
      {note ? (
        <>
          <div className="mb-1.5 flex flex-wrap items-center gap-2 text-sm font-semibold">
            <Sparkle className="h-4 w-4 text-primary" aria-hidden />
            {t("thoughtTitle", { number: note.number })}
            <VerdictBadge note={note} t={t} />
          </div>
          <p className="whitespace-pre-wrap break-words text-sm">{note.text}</p>
        </>
      ) : (
        <p className="text-sm font-medium">{cycleSentence(t, check, reason)}</p>
      )}
      <span className="mt-2 block text-xs text-primary">{t("cycleOpen")}</span>
    </button>
  );
}

function CycleCard({
  check,
  note,
  t,
  locale,
  onOpen,
}: {
  check: SessionMomentRecord;
  note: SessionThoughtLog | undefined;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  const end = cycleOf(check, note);
  const reached = CYCLE_STAGES.indexOf(end.stage);
  const reason = checkSummary(check).reason;
  return (
    <div className="min-w-0 space-y-4">
      <CycleCardBanner check={check} note={note} reason={reason} t={t} onOpen={onOpen} />
      <div className="max-w-full overflow-x-auto">
        <ol className="flex min-w-[560px] items-start">
          {CYCLE_STAGES.map((stage, index) => (
            <CycleStageItem
              key={stage}
              stage={stage}
              index={index}
              reached={reached}
              end={end}
              t={t}
            />
          ))}
        </ol>
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-muted-foreground">
        <span>{new Date(check.seen_at ?? check.at).toLocaleString(locale)}</span>
        {check.ms != null && <span>{seconds(check.ms)}</span>}
        {check.turn_seq != null && <span>#{check.turn_seq}</span>}
      </div>
    </div>
  );
}

function CycleFilterBar({
  only,
  present,
  hidden,
  t,
  onChangeOnly,
  onToggleOutcome,
}: {
  only: boolean;
  present: Outcome[];
  hidden: Set<Outcome>;
  t: Translate;
  onChangeOnly: (v: boolean) => void;
  onToggleOutcome: (k: Outcome) => void;
}) {
  return (
    <div className="mb-3 flex flex-wrap items-center gap-1.5">
      {([false, true] as const).map((v) => (
        <button
          key={String(v)}
          type="button"
          onClick={() => onChangeOnly(v)}
          className={cn(
            "rounded-full border px-2.5 py-0.5 text-xs",
            only === v
              ? "border-primary/40 bg-primary/10 font-medium text-primary"
              : "border-border text-muted-foreground hover:text-foreground"
          )}
        >
          {v ? t("cycleMomentsOnly") : t("cycleAllSteps")}
        </button>
      ))}
      <span className="mx-1 h-4 w-px bg-border" />
      {present.map((k) => (
        <button
          key={k}
          type="button"
          aria-pressed={!hidden.has(k)}
          onClick={() => onToggleOutcome(k)}
          className={cn(
            "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs",
            !hidden.has(k)
              ? "border-border bg-muted font-medium text-foreground"
              : "border-dashed border-border text-muted-foreground line-through"
          )}
        >
          <span className={cn("h-1.5 w-1.5 rounded-full", OUTCOME_COLOR[k])} />
          {k === "thought" ? t("flow.sent") : outcomePill(t, k, null)}
        </button>
      ))}
    </div>
  );
}

function CycleDetailPane({
  pick,
  shown,
  thoughts,
  t,
  locale,
  onOpen,
}: {
  pick: { group: TraceGroup; step: TraceStep | null };
  shown: SessionMomentRecord[];
  thoughts: SessionThoughtLog[];
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  const seqs = pick.step ? [pick.step.seq, pick.step.outputSeq] : [pick.group.prompt?.seq];
  const here = shown.filter((c) => seqs.includes(c.turn_seq ?? undefined));
  if (here.length === 0) {
    return (
      <p className="clear-both py-6 text-center text-xs text-muted-foreground">
        {t("cycleNotMoment")}
      </p>
    );
  }
  const noteOf = (c: SessionMomentRecord) =>
    c.thought_number != null ? thoughts.find((n) => n.number === c.thought_number) : undefined;
  return (
    <div className="clear-both space-y-6">
      {here.map((c) => (
        <CycleCard
          key={checkKey(c)}
          check={c}
          note={noteOf(c)}
          t={t}
          locale={locale}
          onOpen={onOpen}
        />
      ))}
    </div>
  );
}

function toggleOutcomeSet(prev: Set<Outcome>, key: Outcome): Set<Outcome> {
  const next = new Set(prev);
  if (next.has(key)) next.delete(key);
  else next.add(key);
  return next;
}

export function Cycles({
  session,
  trace,
  t,
  locale,
  onOpen,
}: {
  session: Session;
  trace: TracePassthroughProps;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  const checks = useMemo(() => [...(session.recent_moments ?? [])].reverse(), [session]);
  const [hidden, setHidden] = useState<Set<Outcome>>(() => new Set());
  const [only, setOnly] = useState(false);
  const present = OUTCOME_ORDER.filter((o) => checks.some((c) => outcomeHead(c.outcome) === o));
  const shown = checks.filter((c) => {
    const head = outcomeHead(c.outcome);
    return c.turn_seq != null && !(head && hidden.has(head));
  });
  const marks = buildCycleMarks(shown, t);

  return (
    <Section title={t("cycleTitle")} id="session-cycles">
      <p className="mb-3 text-xs text-muted-foreground">{t("cycleHint")}</p>
      <CycleFilterBar
        only={only}
        present={present}
        hidden={hidden}
        t={t}
        onChangeOnly={setOnly}
        onToggleOutcome={(k) => setHidden((prev) => toggleOutcomeSet(prev, k))}
      />
      <SessionTrace
        {...trace}
        focusSeq={trace.focusSeq ?? shown[0]?.turn_seq ?? null}
        marks={marks}
        marksOnly={only}
        t={t}
        locale={locale}
        detail={(pick) => (
          <CycleDetailPane
            pick={pick}
            shown={shown}
            thoughts={session.thoughts}
            t={t}
            locale={locale}
            onOpen={onOpen}
          />
        )}
      />
    </Section>
  );
}
