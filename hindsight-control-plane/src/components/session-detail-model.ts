import type { useTranslations } from "next-intl";
import type {
  SessionDetail as Session,
  SessionMomentRecord,
  SessionThoughtLog,
  SessionTurn,
} from "@/lib/api";
import {
  firstRange,
  reachedStart,
  type CycleStage,
  type FlowKey,
  type FlowTone,
  type LoadedRange,
  type StopTone,
} from "@/lib/sessions";

export const REFRESH_MS = 5000;
export const FOLLOW_WINDOW_MS = 10 * 60 * 1000;
export const PAGE_SIZE = 100;
export const OUTPUT_CAP = 2000;
export const MOMENT_TURNS_MAX = 60;

export const NODE_WIDTH = 10;
export const MIN_NODE_HEIGHT = 10;
export const CHIP_HEIGHT = 30;
export const NODE_PADDING = CHIP_HEIGHT + 8;

export type Translate = ReturnType<typeof useTranslations<"sessionsView">>;
export type PageTab = "trace" | "thoughts" | "settings";
export type Outcome = "thought" | "silent" | "repeat" | "skipped" | "error" | "notChecked";

export type Opened =
  | { kind: "turn"; turn: SessionTurn }
  | { kind: "moment"; check: SessionMomentRecord }
  | { kind: "thought"; note: SessionThoughtLog };

export type MomentTurns = { turns: SessionTurn[]; failed: boolean };

export type FlowNodeData = { key: FlowKey; tone: FlowTone; name: string; caption: string };
export type SelectedFlowNode = FlowNodeData & { value: number };

export type SankeyNodeProps = {
  x: number;
  y: number;
  width: number;
  height: number;
  payload: object;
};

export type SankeyLinkProps = {
  sourceX: number;
  sourceY: number;
  sourceControlX: number;
  targetX: number;
  targetY: number;
  targetControlX: number;
  linkWidth: number;
  payload: { source: object; target: object };
};

export const FLAGS = [
  ["document", "document"],
  ["thoughts", "thoughts"],
  ["drop_saved_turns", "dropSavedTurns"],
  ["index_tool_output", "indexToolOutput"],
] as const;

export const OUTCOME_ORDER: Outcome[] = [
  "thought",
  "silent",
  "repeat",
  "skipped",
  "notChecked",
  "error",
];

export const OUTCOME_COLOR: Record<Outcome, string> = {
  thought: "bg-primary",
  silent: "bg-muted-foreground/40",
  repeat: "bg-amber-500",
  skipped: "bg-muted-foreground/20",
  notChecked: "bg-muted-foreground/20",
  error: "bg-red-500",
};

export const OUTCOME_TEXT: Record<Outcome, string> = {
  thought: "text-primary",
  silent: "text-muted-foreground",
  repeat: "text-amber-500",
  skipped: "text-muted-foreground/60",
  notChecked: "text-muted-foreground/60",
  error: "text-red-500",
};

export const TONE_COLOR: Record<FlowTone, string> = {
  flow: "var(--primary)",
  good: "#10b981",
  warn: "#f59e0b",
  bad: "var(--destructive)",
  quiet: "var(--muted-foreground)",
};

export const STOP_STYLE: Record<StopTone, string> = {
  done: "border-primary/50 bg-primary/10 text-primary",
  good: "border-emerald-500/50 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
  muted: "border-muted-foreground/40 bg-muted text-foreground",
  warn: "border-amber-500/50 bg-amber-500/10 text-amber-700 dark:text-amber-400",
  bad: "border-red-500/50 bg-red-500/10 text-red-600 dark:text-red-400",
};

export const VERDICT_STYLE = {
  used: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  known: "bg-sky-500/10 text-sky-700 dark:text-sky-400",
  all_clear: "bg-muted text-muted-foreground",
  outdated: "bg-amber-500/10 text-amber-700 dark:text-amber-400",
} as const;

// The agent's answer as a dot colour, in the dialog.
export const VERDICT_DOT: Record<string, string> = {
  used: "bg-emerald-500",
  known: "bg-sky-500",
  all_clear: "bg-muted-foreground/50",
  outdated: "bg-amber-500",
};

export const ROW_BUTTON =
  "block w-full min-w-0 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-primary/50";

const TRIGGERS = new Set(["request", "work"]);
const OUTCOMES = new Set(["thought", "silent", "repeat", "skipped", "error"]);
const STEP_KINDS = new Set([
  "decision_prune",
  "decision_evidence_sufficiency",
  "reflect",
  "reflect_tool_call",
  "reflect_structured",
  "final_rewrite",
  "closing_done",
  "round_query",
  "decision_rank",
  "decision_pick",
  "abstain_answer",
]);

type StepKind =
  | "decision_prune"
  | "decision_evidence_sufficiency"
  | "reflect"
  | "reflect_tool_call"
  | "reflect_structured"
  | "final_rewrite"
  | "closing_done"
  | "round_query"
  | "decision_rank"
  | "decision_pick"
  | "abstain_answer";

const VERDICT_LABEL_KEYS = {
  used: "noteUsed",
  known: "noteKnown",
  all_clear: "noteAllClear",
  outdated: "noteOutdated",
} as const;

const ROLE_LABEL_KEYS = {
  user: "roleUser",
  tool: "toolOutput",
} as const;

export function triggerLabel(t: Translate, trigger: string): string {
  return TRIGGERS.has(trigger) ? t(`trigger.${trigger as "request" | "work"}`) : trigger;
}

export function outcomeHead(outcome: string): Outcome | null {
  const head = outcome.split(":")[0].trim();
  if (head === "not checked") return "notChecked";
  return OUTCOMES.has(head) ? (head as Outcome) : null;
}

export function stepLabel(t: Translate, step: { kind: string; detail: string }): string {
  if (STEP_KINDS.has(step.kind)) return t(`stepKind.${step.kind as StepKind}`);
  if (/ -> \d+ found$/.test(step.detail)) return t("traceSearched");
  // A kind with no name yet reads as words, never as "some_step".
  const words = step.kind.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function stepDetail(t: Translate, detail: string): string {
  const search = /^(.*) -> (\d+) found$/.exec(detail);
  if (search) return t("traceFound", { query: search[1], count: Number(search[2]) });
  const kept = /kept (\d+) of (\d+)/.exec(detail);
  return kept ? t("traceKept", { kept: Number(kept[1]), total: Number(kept[2]) }) : "";
}

export function seconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`;
}

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function isNotFoundError(error: unknown): boolean {
  return typeof error === "object" && error !== null && "status" in error && error.status === 404;
}

export function checkKey(check: SessionMomentRecord): string {
  return `${check.at}-${check.turn_seq ?? ""}-${check.trigger}-${check.moment}-${check.outcome}`;
}

export function timeOf(iso: string, locale: string): string {
  return new Date(iso).toLocaleTimeString(locale, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function roleLabel(t: Translate, role: string): string {
  if (role in ROLE_LABEL_KEYS) return t(ROLE_LABEL_KEYS[role as keyof typeof ROLE_LABEL_KEYS]);
  return t("roleAgent");
}

export function verdictLabel(t: Translate, verdict: string | undefined): string {
  if (verdict && verdict in VERDICT_LABEL_KEYS) {
    return t(VERDICT_LABEL_KEYS[verdict as keyof typeof VERDICT_LABEL_KEYS]);
  }
  return t("noteNoAnswer");
}

export function cycleStageName(t: Translate, stage: CycleStage): string {
  if (stage === "seen") return t("flow.checked");
  if (stage === "checked") return t("flow.looked");
  if (stage === "verdict") return t("cycleAnswer");
  return t(`flow.${stage}`);
}

export function outcomePill(
  t: Translate,
  head: Outcome,
  number: number | null | undefined
): string {
  if (head === "thought") return t("pillNote", { number: number ?? "?" });
  return t(`flow.${head === "error" ? "failed" : head}`);
}

export function cycleSentence(
  t: Translate,
  check: SessionMomentRecord,
  reason: string | null
): string {
  const head = outcomeHead(check.outcome) ?? "silent";
  const what = t(check.trigger === "request" ? "cycleWhat.request" : "cycleWhat.work");
  const said = t(`cycleSays.${head}`, {
    what,
    reason: reason ?? "",
    number: check.thought_number ?? "?",
  });
  return check.ms != null ? `${said} (${seconds(check.ms)})` : said;
}

export function momentOfThought(note: SessionThoughtLog): SessionMomentRecord {
  return {
    at: note.created_at,
    trigger: note.trigger,
    moment: note.moment ?? "",
    outcome: "thought",
    turn_seq: note.turn_seq ?? null,
    from_seq: note.from_seq ?? null,
    thought_number: note.number,
  };
}

export function isRecentActivity(lastEventAt: string | null | undefined, now: number): boolean {
  if (!lastEventAt) return false;
  return now - Date.parse(lastEventAt) < FOLLOW_WINDOW_MS;
}

export function isSessionRunning(session: Session | null, now: number): boolean {
  if (!session?.turn_open) return false;
  return isRecentActivity(session.last_event_at, now);
}

export function shouldFollowSession(session: Session | null, now: number): boolean {
  if (!session) return false;
  return session.checking || isRecentActivity(session.last_event_at, now);
}

export function isSeqInRange(range: LoadedRange | null, seq: number): boolean {
  if (!range) return false;
  return seq >= range.lo && seq <= range.hi;
}

export function untilNextSave(session: Session): number | null {
  if (session.save_every_turns === undefined || session.turns_since_save === undefined) {
    return null;
  }
  return Math.max(session.save_every_turns - session.turns_since_save, 0);
}

export function nextFetchBounds(params: {
  range: LoadedRange | null;
  turnCount: number;
  focus: number | null;
}): { from: number; to: number } | null {
  const { range, turnCount, focus } = params;
  if (!range) return firstRange(turnCount, PAGE_SIZE, focus);
  if (range.end && turnCount > range.hi) {
    return { from: range.hi + 1, to: Math.min(turnCount, range.hi + PAGE_SIZE) };
  }
  return null;
}

export function moreFetchBounds(params: {
  range: LoadedRange;
  turnCount: number;
  dir: "older" | "newer";
}): { from: number; to: number } | null {
  const { range, turnCount, dir } = params;
  const from = dir === "older" ? Math.max(1, range.lo - PAGE_SIZE) : range.hi + 1;
  const to = dir === "older" ? range.lo - 1 : Math.min(turnCount, range.hi + PAGE_SIZE);
  return to < from ? null : { from, to };
}

export function mergeLoadedRange(
  current: LoadedRange | null,
  update: {
    from: number;
    to: number;
    items: SessionTurn[];
    turnCount: number;
    dir?: "older" | "newer";
  }
): LoadedRange | null {
  const { from, to, items, turnCount, dir } = update;
  if (!current) {
    if (dir) return current;
    return { lo: from, hi: to, start: reachedStart(from, items), end: to >= turnCount };
  }
  if (dir === "older") {
    return { ...current, lo: Math.min(current.lo, from), start: reachedStart(from, items) };
  }
  return { ...current, hi: Math.max(current.hi, to), end: to >= turnCount };
}

export function computeChipLayout(params: {
  x: number;
  width: number;
  name: string;
  count: string;
  chartWidth: number;
}): { chipWidth: number; chipX: number } {
  const { x, width, name, count, chartWidth } = params;
  const chipWidth = Math.max(name.length, count.length) * 6.5 + 16;
  const right = x + width + 4;
  const overflows = chartWidth > 0 && right + chipWidth > chartWidth;
  return { chipWidth, chipX: overflows ? x - 4 - chipWidth : right };
}

export function describeMomentCheck(params: {
  check: SessionMomentRecord;
  result: "thought" | "silent" | "repeat" | "error" | "skipped" | "notChecked";
  reason: string | null;
  t: Translate;
}): string {
  const { check, result, reason, t } = params;
  if (check.repeat_reason) {
    return t(`repeatWhy.${check.repeat_reason}`, { number: check.repeat_of ?? "?" });
  }
  return t(`sumCheck.${result}`, { reason: reason ?? "none" });
}

export function buildFlowCaptions(t: Translate): Record<FlowKey, string> {
  return {
    messages: t("flowHint.messages"),
    notMoment: t("flowHint.notMoment"),
    checked: t("flowHint.checked"),
    looked: t("flowHint.looked"),
    wrote: t("flowHint.wrote"),
    skipped: t("flowHint.skipped"),
    notChecked: t("flowHint.notChecked"),
    silent: t("flowHint.silent"),
    failed: t("flowHint.failed"),
    repeat: t("flowHint.repeat"),
    sent: t("flowHint.sent"),
    used: t("flowHint.used"),
    known: t("flowHint.known"),
    allClear: t("flowHint.allClear"),
    outdated: t("flowHint.outdated"),
    noAnswer: t("flowHint.noAnswer"),
  };
}
