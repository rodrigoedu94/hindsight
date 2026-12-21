"use client";

import { useState } from "react";
import { Check, CircleStop } from "lucide-react";
import { FEATURE_ICONS } from "@/lib/feature-icons";
import type { SessionMomentRecord, SessionThoughtLog, SessionTurn } from "@/lib/api";
import { checkSummary, momentContext, thoughtSummary } from "@/lib/sessions";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Spinner } from "@/components/ui/spinner";
import { UnderlineTabs } from "@/components/ui/underline-tabs";
import { cn } from "@/lib/utils";
import { SessionTrace } from "./session-trace";
import { useMomentTurns } from "./session-detail-hooks";
import {
  checkKey,
  describeMomentCheck,
  momentOfThought,
  outcomeHead,
  roleLabel,
  type MomentTab,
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
  Bubble,
  DialogSection,
  NoteRow,
  OutcomeIcon,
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
  const tab: MomentTab = opened.kind === "thought" ? "thought" : (opened.tab ?? "moment");
  const thought =
    check.thought_number != null ? notes.find((n) => n.number === check.thought_number) : undefined;
  return { check, tab, thought };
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
            key={`${checkKey(momentData.check)}:${momentData.tab}`}
            sessionId={sessionId}
            check={momentData.check}
            thought={momentData.thought}
            notes={notes}
            initialTab={momentData.tab}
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

function MomentOutcomeBadge({ outcome, t }: { outcome: string; t: Translate }) {
  const head = outcomeHead(outcome);
  if (!head) return null;
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-border px-2 py-0.5 text-xs font-medium">
      <OutcomeIcon outcome={outcome} />
      {t(`outcome.${head}`)}
    </span>
  );
}

function MomentThoughtBadge({ thought, t }: { thought: SessionThoughtLog; t: Translate }) {
  return (
    <>
      <span className="text-sm font-normal text-muted-foreground">
        {t("thoughtTitle", { number: thought.number })}
      </span>
      <VerdictBadge note={thought} t={t} />
    </>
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
  return (
    <DialogHeader>
      <DialogTitle className="flex flex-wrap items-center gap-2 pr-8">
        {t(check.trigger === "request" ? "momentRequest" : "momentWork")}
        <MomentOutcomeBadge outcome={check.outcome} t={t} />
        {thought && <MomentThoughtBadge thought={thought} t={t} />}
      </DialogTitle>
      <DialogDescription>{description}</DialogDescription>
    </DialogHeader>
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

function MomentSourceBlock({
  thought,
  locale,
  t,
  onOpenDocument,
}: {
  thought: SessionThoughtLog;
  locale: string;
  t: Translate;
  onOpenDocument: (id: string) => void;
}) {
  const firstMemory = thought.trace?.memories[0];
  const src = thought.source;
  const hasRecordedMemory = Boolean(firstMemory || src?.quote);
  return (
    <DialogSection title={t("sectionRemembered")}>
      {firstMemory && <p className="line-clamp-3">{firstMemory.text}</p>}
      {src?.quote && <blockquote className="italic">“{src.quote}”</blockquote>}
      {src && <MomentDocumentLink source={src} locale={locale} onOpenDocument={onOpenDocument} />}
      {!hasRecordedMemory && <p className="text-muted-foreground">{t("notRecorded")}</p>}
    </DialogSection>
  );
}

function MomentThoughtSentTab({
  thought,
  momentContent,
  agentAfter,
  t,
  locale,
  onOpenDocument,
}: {
  thought: SessionThoughtLog;
  momentContent: string | null;
  agentAfter: SessionTurn[];
  t: Translate;
  locale: string;
  onOpenDocument: (id: string) => void;
}) {
  const verdict = thoughtSummary(thought, momentContent);
  return (
    <div className="space-y-5">
      <DialogSection title={t("sectionTold")}>
        <p className="whitespace-pre-wrap break-words">{thought.text}</p>
      </DialogSection>
      <MomentSourceBlock thought={thought} locale={locale} t={t} onOpenDocument={onOpenDocument} />
      <DialogSection title={t("sectionAnswer")}>
        <p>{t(`sumVerdict.${verdict.verdict}`, { reason: verdict.reason ?? "none" })}</p>
        {agentAfter.map((turn) => (
          <Bubble key={turn.seq} turn={turn} t={t} locale={locale} />
        ))}
      </DialogSection>
    </div>
  );
}

function MomentThoughtHeldTab({
  check,
  summaryText,
  repeated,
  t,
  onOpen,
}: {
  check: SessionMomentRecord;
  summaryText: string;
  repeated: SessionThoughtLog | undefined;
  t: Translate;
  onOpen: (item: Opened) => void;
}) {
  return (
    <div className="space-y-5">
      <DialogSection title={t("sectionHeld")}>
        <p className="whitespace-pre-wrap break-words">{check.thought}</p>
      </DialogSection>
      <DialogSection title={t("sectionHindsight")}>
        <p>{summaryText}</p>
      </DialogSection>
      {repeated && (
        <DialogSection title={t("sectionRepeated")}>
          <NoteRow note={repeated} t={t} onOpen={onOpen} />
        </DialogSection>
      )}
    </div>
  );
}

function resolveInitialMomentTab(initialTab: MomentTab, wrote: boolean): MomentTab {
  if (initialTab === "thought" && !wrote) return "moment";
  return initialTab;
}

function MomentThoughtTab({
  check,
  thought,
  momentContent,
  agentAfter,
  checkDescription,
  repeated,
  t,
  locale,
  onOpen,
  onOpenDocument,
}: {
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  momentContent: string | null;
  agentAfter: SessionTurn[];
  checkDescription: string;
  repeated: SessionThoughtLog | undefined;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
  onOpenDocument: (id: string) => void;
}) {
  if (thought) {
    return (
      <MomentThoughtSentTab
        thought={thought}
        momentContent={momentContent}
        agentAfter={agentAfter}
        t={t}
        locale={locale}
        onOpenDocument={onOpenDocument}
      />
    );
  }
  if (!check.thought) return null;
  return (
    <MomentThoughtHeldTab
      check={check}
      summaryText={checkDescription}
      repeated={repeated}
      t={t}
      onOpen={onOpen}
    />
  );
}

function MomentView({
  sessionId,
  check,
  thought,
  notes,
  initialTab,
  t,
  locale,
  onOpen,
  onOpenDocument,
}: {
  sessionId: string;
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  notes: SessionThoughtLog[];
  initialTab: MomentTab;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
  onOpenDocument: (id: string) => void;
}) {
  const header = resolveMomentHeader({ check, thought, notes, t, locale });
  const [tab, setTab] = useState<MomentTab>(() =>
    resolveInitialMomentTab(initialTab, header.wrote)
  );
  const win = useMomentTurns(sessionId, check.turn_seq, check.from_seq);
  const ctx = momentContext(win?.turns ?? [], check.turn_seq, thought?.delivered_at);
  const sum = checkSummary(check);
  const checkDescription = describeMomentCheck({
    check,
    result: sum.result,
    reason: sum.reason,
    t,
  });

  return (
    <>
      <MomentHeader check={check} thought={thought} description={header.description} t={t} />
      <UnderlineTabs tabs={header.tabs} value={tab} onChange={setTab} className="mb-1" />

      {tab === "moment" && (
        <div className="min-w-0 space-y-3">
          <p className="text-sm">{checkDescription}</p>
          <ConversationTab
            win={win}
            moment={ctx.moment}
            fromSeq={check.from_seq}
            arrives={ctx.arrives}
            t={t}
            locale={locale}
          />
        </div>
      )}

      {tab === "thought" && (
        <MomentThoughtTab
          check={check}
          thought={thought}
          momentContent={ctx.moment?.content ?? null}
          agentAfter={ctx.agentAfter}
          checkDescription={checkDescription}
          repeated={header.repeated}
          t={t}
          locale={locale}
          onOpen={onOpen}
          onOpenDocument={onOpenDocument}
        />
      )}

      {tab === "tracing" && <Tracing check={check} thought={thought} t={t} locale={locale} />}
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

function TraceContextDetails({ context, t }: { context: string; t: Translate }) {
  return (
    <details className="rounded-lg border border-border/60 p-3">
      <summary className="cursor-pointer text-muted-foreground">{t("traceAsked")}</summary>
      <p className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-words text-muted-foreground">
        {context}
      </p>
    </details>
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
  const context = thought?.trace?.context;
  return (
    <div className="min-w-0 space-y-4 text-sm">
      <ol className="space-y-0">
        {steps.map((step, i) => (
          <TraceStepRow key={i} step={step} isLast={i === steps.length - 1} />
        ))}
      </ol>
      {context && <TraceContextDetails context={context} t={t} />}
    </div>
  );
}
