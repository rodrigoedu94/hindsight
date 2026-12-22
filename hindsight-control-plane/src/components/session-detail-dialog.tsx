"use client";

import { Check, ChevronRight, CircleStop } from "lucide-react";
import { FEATURE_ICONS } from "@/lib/feature-icons";
import type { SessionMomentRecord, SessionThoughtLog, SessionTurn } from "@/lib/api";
import { checkSummary, momentContext, readableMoment, thoughtSummary } from "@/lib/sessions";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { CompactMarkdown } from "@/components/compact-markdown";
import { Spinner } from "@/components/ui/spinner";
import { cn } from "@/lib/utils";
import { SessionTrace } from "./session-trace";
import { useMomentTurns } from "./session-detail-hooks";
import {
  checkKey,
  describeMomentCheck,
  momentOfThought,
  outcomeHead,
  roleLabel,
  seconds,
  VERDICT_DOT,
  type MomentTurns,
  type Opened,
  type Translate,
} from "./session-detail-model";
import {
  buildMomentMarks,
  buildTracingSteps,
  resolveMomentHeader,
  type TraceStepView,
  type TraceSubstep,
} from "./session-detail-trace-model";
import {
  DialogSection,
  NoteRow,
  ToolChips,
  ToolOutput,
  VerdictBadge,
} from "./session-detail-rows";

function TurnDialogBody({ turn, t, locale }: { turn: SessionTurn; t: Translate; locale: string }) {
  return (
    <>
      <DialogHeader>
        <DialogTitle>{roleLabel(t, turn.role)}</DialogTitle>
        <DialogDescription>
          #{turn.seq} · {new Date(turn.at).toLocaleString(locale)}
        </DialogDescription>
      </DialogHeader>
      {turn.role === "tool" ? (
        <ToolOutput text={turn.content} error={!!turn.is_error} t={t} />
      ) : (
        <div className="max-h-[60dvh] overflow-auto whitespace-pre-wrap break-words text-sm">
          {turn.content}
        </div>
      )}
      {turn.role === "assistant" && <ToolChips calls={turn.tool_calls} />}
    </>
  );
}

function resolveMomentCheck(
  opened: Exclude<Opened, { kind: "turn" }>,
  moments: SessionMomentRecord[]
): SessionMomentRecord {
  if (opened.kind === "moment") return opened.check;
  const existing = moments.find((c) => c.thought_number === opened.note.number);
  return existing ?? momentOfThought(opened.note);
}

function resolveOpenedMoment(
  opened: Exclude<Opened, { kind: "turn" }>,
  notes: SessionThoughtLog[],
  moments: SessionMomentRecord[]
) {
  const check = resolveMomentCheck(opened, moments);
  const thought =
    check.thought_number != null ? notes.find((n) => n.number === check.thought_number) : undefined;
  return { check, thought };
}

export function ItemDialog({
  sessionId,
  opened,
  notes,
  moments,
  t,
  locale,
  onOpen,
  onClose,
  onOpenDocument,
}: {
  sessionId: string;
  opened: Opened | null;
  notes: SessionThoughtLog[];
  moments: SessionMomentRecord[];
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
  onClose: () => void;
  onOpenDocument: (id: string) => void;
}) {
  const momentData =
    opened && opened.kind !== "turn" ? resolveOpenedMoment(opened, notes, moments) : null;
  return (
    <Dialog open={!!opened} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[90dvh] w-[calc(100vw-1rem)] gap-3 overflow-y-auto p-4 sm:max-w-5xl sm:p-6">
        {opened?.kind === "turn" && <TurnDialogBody turn={opened.turn} t={t} locale={locale} />}
        {momentData && (
          <MomentView
            key={checkKey(momentData.check)}
            sessionId={sessionId}
            check={momentData.check}
            thought={momentData.thought}
            notes={notes}
            t={t}
            locale={locale}
            onOpen={onOpen}
            onOpenDocument={onOpenDocument}
          />
        )}
      </DialogContent>
    </Dialog>
  );
}

function ConversationTab({
  win,
  moment,
  fromSeq,
  arrives,
  t,
  locale,
}: {
  win: MomentTurns | null;
  moment: SessionTurn | null;
  fromSeq?: number | null;
  arrives?: number | null;
  t: Translate;
  locale: string;
}) {
  if (!win) return <Spinner size="sm" />;
  if (win.failed || !win.turns.length) {
    return <p className="text-sm text-muted-foreground">{t("contextUnavailable")}</p>;
  }
  const marks = buildMomentMarks({ moment, fromSeq, arrives, t });
  return (
    <SessionTrace
      turns={win.turns}
      focusSeq={moment?.seq ?? null}
      marks={marks}
      canLoadOlder={false}
      canLoadNewer={false}
      loading={null}
      onLoad={() => {}}
      request=""
      running={false}
      t={t}
      locale={locale}
    />
  );
}

function MomentHeader({
  check,
  thought,
  description,
  t,
}: {
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  description: string;
  t: Translate;
}) {
  const head = outcomeHead(check.outcome);
  return (
    <DialogHeader className="space-y-1">
      <DialogTitle className="flex flex-wrap items-center gap-2 pr-8 text-base">
        {momentTitle(check, thought, t)}
        {thought && <VerdictBadge note={thought} t={t} />}
        {!thought && head && (
          <span className="rounded-full bg-muted px-2 py-0.5 text-xs font-medium text-muted-foreground">
            {t(`outcome.${head}`)}
          </span>
        )}
      </DialogTitle>
      <DialogDescription>{description}</DialogDescription>
    </DialogHeader>
  );
}

function momentTitle(
  check: SessionMomentRecord,
  thought: SessionThoughtLog | undefined,
  t: Translate
): string {
  if (thought) return t("thoughtTitle", { number: thought.number });
  if (check.thought) return t("heldBack");
  return t(check.trigger === "request" ? "momentRequest" : "momentWork");
}

/** The words: what reached the agent, what was held back, or what Hindsight did. */
function MomentWords({
  check,
  thought,
  did,
  repeated,
  t,
  onOpen,
}: {
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  did: string;
  repeated: SessionThoughtLog | undefined;
  t: Translate;
  onOpen: (item: Opened) => void;
}) {
  if (thought) {
    return (
      <DialogSection title={t("sectionTold")}>
        <div className="rounded-lg bg-muted/50 px-4 py-3">
          <CompactMarkdown>{thought.text}</CompactMarkdown>
        </div>
      </DialogSection>
    );
  }
  if (check.thought) {
    return (
      <DialogSection title={t("sectionHeld")}>
        <div className="rounded-lg bg-muted/50 px-4 py-3 text-muted-foreground">
          <CompactMarkdown>{check.thought}</CompactMarkdown>
        </div>
        <p className="text-muted-foreground">{did}</p>
        {repeated && <NoteRow note={repeated} t={t} onOpen={onOpen} />}
      </DialogSection>
    );
  }
  return (
    <DialogSection title={t("sectionHindsight")}>
      <p>{did}</p>
    </DialogSection>
  );
}

function MomentAnswer({
  thought,
  momentContent,
  t,
}: {
  thought: SessionThoughtLog;
  momentContent: string | null;
  t: Translate;
}) {
  const verdict = thoughtSummary(thought, momentContent);
  const dot = VERDICT_DOT[thought.feedback?.verdict ?? ""] ?? "bg-muted-foreground/30";
  return (
    <DialogSection title={t("sectionAnswer")}>
      <p className="flex items-start gap-2">
        <span className={cn("mt-1.5 h-2 w-2 shrink-0 rounded-full", dot)} />
        {t(`sumVerdict.${verdict.verdict}`, { reason: verdict.reason ?? "none" })}
      </p>
    </DialogSection>
  );
}

function MomentDocumentLink({
  source,
  locale,
  onOpenDocument,
}: {
  source: NonNullable<SessionThoughtLog["source"]>;
  locale: string;
  onOpenDocument: (id: string) => void;
}) {
  if (!source.document_id) return null;
  return (
    <div className="flex flex-wrap items-center gap-x-2 text-xs text-muted-foreground">
      <button
        type="button"
        className="inline-flex min-w-0 max-w-full items-center gap-1 text-primary hover:underline"
        onClick={() => onOpenDocument(source.document_id)}
      >
        <FEATURE_ICONS.documents className="h-3 w-3 shrink-0" />
        <span className="truncate">{source.document_id}</span>
      </button>
      {source.mentioned_at && (
        <span>{new Date(source.mentioned_at).toLocaleDateString(locale)}</span>
      )}
    </div>
  );
}

function MomentQuote({
  source,
  locale,
  t,
  onOpenDocument,
}: {
  source: NonNullable<SessionThoughtLog["source"]>;
  locale: string;
  t: Translate;
  onOpenDocument: (id: string) => void;
}) {
  return (
    <div className="space-y-1">
      <p className="text-xs text-muted-foreground">{t("dialogQuoted")}</p>
      <blockquote className="border-l-2 border-border pl-3">
        <CompactMarkdown className="text-muted-foreground">{source.quote}</CompactMarkdown>
      </blockquote>
      <MomentDocumentLink source={source} locale={locale} onOpenDocument={onOpenDocument} />
    </div>
  );
}

function TraceBlock({ label, text }: { label: string; text: string | null | undefined }) {
  if (!text) return null;
  return (
    <div className="space-y-1">
      <p className="text-xs text-muted-foreground">{label}</p>
      <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-muted/50 px-3 py-2 font-mono text-xs">
        {text}
      </pre>
    </div>
  );
}

/** Everything the server kept about how the thought was made, as it kept it: the question reflect
 *  was asked, the context it was given, each step with its raw detail, and the answer it wrote. */
function FullTrace({ trace, t }: { trace: NonNullable<SessionThoughtLog["trace"]>; t: Translate }) {
  return (
    <details className="group pt-1">
      <summary className="flex cursor-pointer list-none items-center gap-1.5 text-muted-foreground hover:text-foreground">
        <ChevronRight className="h-3.5 w-3.5 transition-transform group-open:rotate-90" />
        {t("dialogFullTrace")}
        <span className="text-xs tabular-nums">· {seconds(trace.reflect_ms)}</span>
      </summary>
      <div className="mt-3 space-y-3">
        <TraceBlock label={t("dialogTraceQuestion")} text={trace.question} />
        <TraceBlock label={t("dialogTraceContext")} text={trace.context} />
        {trace.steps.length > 0 && (
          <div className="space-y-1">
            <p className="text-xs text-muted-foreground">{t("dialogTraceSteps")}</p>
            <ol className="space-y-1 rounded-lg bg-muted/50 px-3 py-2 font-mono text-xs">
              {trace.steps.map((st, i) => (
                <li key={i} className="flex gap-3">
                  <span className="shrink-0 text-muted-foreground">{st.kind}</span>
                  <span className="min-w-0 flex-1 break-words">{st.detail}</span>
                  <span className="shrink-0 tabular-nums text-muted-foreground">
                    {seconds(st.ms)}
                  </span>
                </li>
              ))}
            </ol>
          </div>
        )}
        <TraceBlock label={t("dialogTraceAnswer")} text={trace.answer} />
      </div>
    </details>
  );
}

/** What Hindsight remembered: every memory the check read, in full, and the passage it quoted. */
function MomentRemembered({
  thought,
  locale,
  t,
  onOpenDocument,
}: {
  thought: SessionThoughtLog | undefined;
  locale: string;
  t: Translate;
  onOpenDocument: (id: string) => void;
}) {
  const trace = thought?.trace;
  const source = thought?.source;
  const memories = trace?.memories ?? [];
  if (memories.length === 0 && !source?.quote) return null;
  return (
    <div className="space-y-2 pt-1">
      <p className="text-muted-foreground">{t("sectionRemembered")}</p>
      {memories.length > 0 && (
        <ol className="space-y-1.5">
          {memories.map((m, i) => (
            <li key={m.id} className="flex gap-2.5 rounded-lg bg-muted/50 px-3 py-2">
              <span className="shrink-0 tabular-nums text-muted-foreground">{i + 1}.</span>
              <span className="min-w-0 break-words">{m.text}</span>
            </li>
          ))}
        </ol>
      )}
      {source?.quote && (
        <MomentQuote source={source} locale={locale} t={t} onOpenDocument={onOpenDocument} />
      )}
      {trace && <FullTrace trace={trace} t={t} />}
    </div>
  );
}

/** Why it spoke up: what the agent was doing, and what Hindsight remembered. */
function MomentWhy({
  check,
  thought,
  locale,
  t,
  onOpenDocument,
}: {
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  locale: string;
  t: Translate;
  onOpenDocument: (id: string) => void;
}) {
  const moment = readableMoment(check.moment);
  return (
    <DialogSection title={t("feed.why")}>
      <p className="text-muted-foreground">
        {t(check.trigger === "request" ? "feed.whyRequest" : "feed.whyWork")}
      </p>
      <p className="break-words rounded-lg bg-muted/50 px-4 py-2.5">
        {moment.tool && <span className="mr-1.5 font-mono text-xs">{moment.tool}</span>}
        {moment.text || check.moment || t("contextUnavailable")}
      </p>
      <MomentRemembered thought={thought} locale={locale} t={t} onOpenDocument={onOpenDocument} />
    </DialogSection>
  );
}

/** One moment and everything about it, read top to bottom on one page: what Hindsight said (or
 *  would have said), what the agent did with it, why it spoke up, how it got there, and the
 *  conversation around it. */
function MomentView({
  sessionId,
  check,
  thought,
  notes,
  t,
  locale,
  onOpen,
  onOpenDocument,
}: {
  sessionId: string;
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  notes: SessionThoughtLog[];
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
  onOpenDocument: (id: string) => void;
}) {
  const header = resolveMomentHeader({ check, notes, t, locale });
  const win = useMomentTurns(sessionId, check.turn_seq, check.from_seq);
  const ctx = momentContext(win?.turns ?? [], check.turn_seq, thought?.delivered_at);
  const sum = checkSummary(check);
  const did = describeMomentCheck({ check, result: sum.result, reason: sum.reason, t });

  return (
    <>
      <MomentHeader check={check} thought={thought} description={header.description} t={t} />
      <div className="min-w-0 space-y-6 pt-2">
        <MomentWords
          check={check}
          thought={thought}
          did={did}
          repeated={header.repeated}
          t={t}
          onOpen={onOpen}
        />
        {thought && (
          <MomentAnswer thought={thought} momentContent={ctx.moment?.content ?? null} t={t} />
        )}
        <MomentWhy
          check={check}
          thought={thought}
          locale={locale}
          t={t}
          onOpenDocument={onOpenDocument}
        />
        <DialogSection title={t("feed.how")}>
          <Tracing check={check} thought={thought} t={t} locale={locale} />
        </DialogSection>
        <details className="group">
          <summary className="flex cursor-pointer list-none items-center gap-1.5 text-xs font-bold uppercase text-muted-foreground hover:text-foreground">
            <ChevronRight className="h-3.5 w-3.5 transition-transform group-open:rotate-90" />
            {t("feed.conversation")}
          </summary>
          <div className="mt-3">
            <ConversationTab
              win={win}
              moment={ctx.moment}
              fromSeq={check.from_seq}
              arrives={ctx.arrives}
              t={t}
              locale={locale}
            />
          </div>
        </details>
      </div>
    </>
  );
}

const STEP_BADGE_STYLE: Record<TraceStepView["state"], string> = {
  done: "border-primary/50 bg-primary/10 text-primary",
  stop: "border-amber-500/60 bg-amber-500/10 text-amber-600 dark:text-amber-400",
  next: "border-dashed border-border text-muted-foreground",
};

function TraceStepIcon({ state }: { state: TraceStepView["state"] }) {
  if (state === "done") return <Check className="h-3 w-3" aria-hidden />;
  if (state === "stop") return <CircleStop className="h-3 w-3" aria-hidden />;
  return null;
}

function TraceSubstepList({ steps }: { steps: TraceSubstep[] }) {
  if (steps.length === 0) return null;
  return (
    <ul className="mt-2 space-y-1.5 border-l border-border pl-3">
      {steps.map((sub, j) => (
        <li key={j} className="min-w-0">
          <div className="flex items-baseline justify-between gap-3">
            <span>{sub.label}</span>
            {sub.time && (
              <span className="shrink-0 tabular-nums text-muted-foreground">{sub.time}</span>
            )}
          </div>
          {sub.detail && (
            <p className="line-clamp-2 break-words text-muted-foreground">{sub.detail}</p>
          )}
        </li>
      ))}
    </ul>
  );
}

function TraceStepTitle({ step }: { step: TraceStepView }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <span className={cn("font-medium", step.state === "next" && "text-muted-foreground")}>
        {step.label}
      </span>
      {step.time && (
        <span className="shrink-0 tabular-nums text-muted-foreground">{step.time}</span>
      )}
    </div>
  );
}

function TraceStepRow({ step, isLast }: { step: TraceStepView; isLast: boolean }) {
  return (
    <li className="relative flex gap-3 pb-4 last:pb-0">
      {!isLast && (
        <span
          className="absolute left-[9px] top-5 h-[calc(100%-1rem)] w-px bg-border"
          aria-hidden
        />
      )}
      <span
        className={cn(
          "relative mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border",
          STEP_BADGE_STYLE[step.state]
        )}
      >
        <TraceStepIcon state={step.state} />
      </span>
      <div className="min-w-0 flex-1">
        <TraceStepTitle step={step} />
        {step.detail && <p className="mt-0.5 break-words text-muted-foreground">{step.detail}</p>}
        {step.steps && <TraceSubstepList steps={step.steps} />}
      </div>
    </li>
  );
}

function Tracing({
  check,
  thought,
  t,
  locale,
}: {
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  t: Translate;
  locale: string;
}) {
  const steps = buildTracingSteps({ check, thought, t, locale });
  return (
    <div className="min-w-0 space-y-4 text-sm">
      <ol className="space-y-0">
        {steps.map((step, i) => (
          <TraceStepRow key={i} step={step} isLast={i === steps.length - 1} />
        ))}
      </ol>
    </div>
  );
}
