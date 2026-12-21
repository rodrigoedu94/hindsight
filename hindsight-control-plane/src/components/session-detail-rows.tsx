"use client";

import { useState, type ReactNode } from "react";
import {
  AlertTriangle,
  Ban,
  CheckCheck,
  Minus,
  Repeat,
  SkipForward,
  Sparkle,
  Wrench,
} from "lucide-react";
import type { SessionMomentRecord, SessionThoughtLog, SessionTurn } from "@/lib/api";
import { readableMoment, toolChip } from "@/lib/sessions";
import { cn } from "@/lib/utils";
import {
  OUTCOME_TEXT,
  outcomeHead,
  OUTPUT_CAP,
  roleLabel,
  ROW_BUTTON,
  timeOf,
  triggerLabel,
  VERDICT_STYLE,
  verdictLabel,
  type Opened,
  type Outcome,
  type Translate,
} from "./session-detail-model";

const OUTCOME_ICON: Record<Outcome, typeof Sparkle> = {
  thought: Sparkle,
  silent: Minus,
  repeat: Repeat,
  skipped: SkipForward,
  notChecked: Ban,
  error: AlertTriangle,
};

export function Section({
  title,
  id,
  children,
}: {
  title: string;
  id?: string;
  children: ReactNode;
}) {
  return (
    <section id={id} className="min-w-0 scroll-mt-4 rounded-xl border border-border/60 bg-card p-4">
      <h2 className="mb-3 text-xs font-medium uppercase tracking-wider text-muted-foreground">
        {title}
      </h2>
      {children}
    </section>
  );
}

export function DialogSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="min-w-0">
      <div className="mb-2 text-xs font-bold uppercase text-muted-foreground">{title}</div>
      <div className="space-y-1.5 text-sm">{children}</div>
    </section>
  );
}

export function OutcomeIcon({ outcome }: { outcome: string }) {
  const head = outcomeHead(outcome);
  const Icon = head ? OUTCOME_ICON[head] : Minus;
  return <Icon className={cn("h-3.5 w-3.5 shrink-0", head && OUTCOME_TEXT[head])} />;
}

export function VerdictBadge({ note, t }: { note: SessionThoughtLog; t: Translate }) {
  const verdict = note.feedback?.verdict;
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium",
        verdict
          ? VERDICT_STYLE[verdict]
          : "border border-dashed border-border text-muted-foreground"
      )}
    >
      {verdict === "used" && <CheckCheck className="h-3 w-3" />}
      {verdictLabel(t, verdict)}
    </span>
  );
}

export function ToolChips({
  calls,
}: {
  calls: Extract<SessionTurn, { role: "assistant" }>["tool_calls"];
}) {
  if (!calls?.length) return null;
  return (
    <div className="mt-1 flex flex-wrap gap-1">
      {calls.map((call) => {
        const chip = toolChip(call);
        return (
          <span
            key={call.id}
            className="inline-flex min-w-0 max-w-full items-center gap-1 rounded border border-border/60 bg-background px-1.5 py-0.5 text-xs"
          >
            <Wrench className="h-3 w-3 shrink-0 text-muted-foreground" />
            <span className="max-w-[40%] shrink-0 truncate font-medium">{chip.tool}</span>
            {chip.target && (
              <span className="min-w-0 truncate font-mono text-muted-foreground">
                {chip.target}
              </span>
            )}
          </span>
        );
      })}
    </div>
  );
}

export function ToolOutput({ text, error, t }: { text: string; error: boolean; t: Translate }) {
  const [all, setAll] = useState(false);
  const long = text.length > OUTPUT_CAP;
  const visible = text ? (long && !all ? `${text.slice(0, OUTPUT_CAP)}…` : text) : t("noOutput");
  return (
    <div className="mt-1 min-w-0">
      <pre
        className={cn(
          "max-h-96 overflow-auto whitespace-pre-wrap break-words rounded p-2 font-mono text-xs",
          error ? "bg-red-500/10 text-red-700 dark:text-red-400" : "bg-muted/50"
        )}
      >
        {visible}
      </pre>
      {long && !all && (
        <button
          type="button"
          onClick={() => setAll(true)}
          className="mt-1 text-xs text-primary hover:underline"
        >
          {t("showAll", { count: text.length })}
        </button>
      )}
    </div>
  );
}

function bubbleContainerClass(role: SessionTurn["role"], marked?: string | null, dim?: boolean) {
  const roleBg = role === "user" ? "bg-orange-500/10" : role === "tool" ? "" : "bg-muted/40";
  return cn(
    "min-w-0 rounded-lg px-3 py-2",
    roleBg,
    marked && "border-l-4 border-primary bg-primary/10",
    dim && "opacity-60"
  );
}

function bubbleTextClass(turn: SessionTurn) {
  if (turn.role !== "tool") return "line-clamp-3 break-words text-sm";
  const tone = turn.is_error ? "text-red-600 dark:text-red-400" : "text-muted-foreground";
  return cn("line-clamp-3 break-words font-mono text-xs", tone);
}

export function Bubble({
  turn,
  t,
  locale,
  marked,
  dim,
}: {
  turn: SessionTurn;
  t: Translate;
  locale: string;
  marked?: string | null;
  dim?: boolean;
}) {
  return (
    <div className={bubbleContainerClass(turn.role, marked, dim)}>
      <div className="flex flex-wrap gap-x-2 text-xs text-muted-foreground">
        <span>{roleLabel(t, turn.role)}</span>
        <span className="tabular-nums">{timeOf(turn.at, locale)}</span>
        {marked && <span className="font-medium text-primary">{marked}</span>}
      </div>
      {turn.content && <div className={bubbleTextClass(turn)}>{turn.content}</div>}
      {turn.role === "assistant" && <ToolChips calls={turn.tool_calls} />}
    </div>
  );
}

export function NoteRow({
  note,
  t,
  onOpen,
}: {
  note: SessionThoughtLog;
  t: Translate;
  onOpen: (item: Opened) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onOpen({ kind: "thought", note })}
      className={cn(
        ROW_BUTTON,
        "rounded-lg border border-primary/30 bg-primary/[0.04] px-3 py-2 hover:border-primary/60"
      )}
    >
      <div className="flex items-center gap-2">
        <Sparkle className="h-3.5 w-3.5 shrink-0 text-primary" />
        <span className="min-w-0 flex-1 truncate text-xs font-semibold text-primary">
          {t("thoughtTitle", { number: note.number })}
        </span>
        <VerdictBadge note={note} t={t} />
      </div>
      <div className="mt-1 line-clamp-2 break-words text-sm">{note.text}</div>
    </button>
  );
}

function MomentMetaLine({
  check,
  tool,
  t,
}: {
  check: SessionMomentRecord;
  tool: string | null;
  t: Translate;
}) {
  const showSteps = check.trigger !== "request" && check.steps != null;
  return (
    <span className="block truncate text-xs text-muted-foreground">
      {triggerLabel(t, check.trigger)}
      {showSteps && <> · {t("momentSteps", { count: check.steps! })}</>}
      {tool && <span className="font-mono"> · {tool}</span>}
    </span>
  );
}

export function MomentRow({
  check,
  thoughts,
  t,
  locale,
  onOpen,
}: {
  check: SessionMomentRecord;
  thoughts?: Map<number, SessionThoughtLog>;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  const line = readableMoment(check.moment);
  const head = outcomeHead(check.outcome);
  const wrote =
    check.thought_number != null ? thoughts?.get(check.thought_number)?.text : check.thought;
  return (
    <button
      type="button"
      onClick={() => onOpen({ kind: "moment", check })}
      className={cn(
        ROW_BUTTON,
        "grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-x-3 rounded-md border border-border/40 px-3 py-2 hover:bg-muted/40"
      )}
    >
      <OutcomeIcon outcome={check.outcome} />
      <span className="min-w-0">
        <MomentMetaLine check={check} tool={line.tool} t={t} />
        <span className="block truncate text-sm">{line.text || check.moment}</span>
        {wrote && (
          <span
            className={cn(
              "mt-0.5 flex min-w-0 items-center gap-1 text-xs",
              check.thought_number != null ? "text-primary" : "italic text-muted-foreground"
            )}
          >
            <Sparkle className="h-3 w-3 shrink-0" />
            <span className="truncate">{wrote}</span>
          </span>
        )}
      </span>
      <span className="text-right text-xs tabular-nums text-muted-foreground">
        <span className="block">{head ? t(`outcome.${head}`) : check.outcome}</span>
        <span className="block">{timeOf(check.at, locale)}</span>
      </span>
    </button>
  );
}

export function HeldRow({
  check,
  t,
  locale,
  onOpen,
}: {
  check: SessionMomentRecord;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onOpen({ kind: "moment", check, tab: "thought" })}
      className={cn(
        ROW_BUTTON,
        "rounded-lg border border-dashed border-border px-3 py-2 hover:bg-muted/40"
      )}
    >
      <div className="flex items-center gap-2">
        <OutcomeIcon outcome={check.outcome} />
        <span className="min-w-0 flex-1 truncate text-xs font-semibold text-muted-foreground">
          {t("heldBack")}
          {check.repeat_reason && (
            <> · {t(`repeatShort.${check.repeat_reason}`, { number: check.repeat_of ?? "?" })}</>
          )}
        </span>
        <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
          {timeOf(check.at, locale)}
        </span>
      </div>
      <div
        className={cn(
          "mt-1 line-clamp-2 break-words text-sm",
          !check.thought && "italic text-muted-foreground"
        )}
      >
        {check.thought || t("heldBackNotKept")}
      </div>
    </button>
  );
}
