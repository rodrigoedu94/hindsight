import type {
  SessionDetail as Session,
  SessionMomentRecord,
  SessionThoughtLog,
  SessionTurn,
} from "@/lib/api";
import {
  checkSummary,
  STAGE_EXITS,
  thoughtSummary,
  type CycleStage,
  type FlowKey,
  type StopTone,
} from "@/lib/sessions";
import type { TraceMark } from "./session-trace";
import {
  checkKey,
  cycleStageName,
  OUTCOME_COLOR,
  outcomeHead,
  outcomePill,
  seconds,
  stepDetail,
  stepLabel,
  timeOf,
  type MomentTab,
  type Outcome,
  type SelectedFlowNode,
  type Translate,
} from "./session-detail-model";

export type TraceSubstep = { label: string; time?: string; detail?: string };

export type TraceStepView = {
  label: string;
  state: "done" | "stop" | "next";
  time?: string;
  detail?: string;
  steps?: TraceSubstep[];
};

export type CycleStageView = {
  passed: boolean;
  stopped: boolean;
  label: string;
  otherExits: FlowKey[];
};

export type MomentHeaderInfo = {
  wrote: boolean;
  repeated: SessionThoughtLog | undefined;
  tabs: Array<{ id: MomentTab; label: string }>;
  description: string;
};

export type NodeDialogEntry =
  | { kind: "note"; at: string; note: SessionThoughtLog }
  | { kind: "held"; at: string; check: SessionMomentRecord };

export type NodeDialogModel =
  | { kind: "wrote"; entries: NodeDialogEntry[] }
  | { kind: "sent"; notes: SessionThoughtLog[] }
  | {
      kind: "records";
      records: SessionMomentRecord[];
      thoughtsByNumber: Map<number, SessionThoughtLog>;
    }
  | { kind: "messages" };

const NODE_RECORDS: Partial<Record<FlowKey, (outcome: string) => boolean>> = {
  checked: () => true,
  looked: (o) => !o.startsWith("skipped") && !o.startsWith("not checked"),
  wrote: (o) => o === "thought" || o === "repeat",
  silent: (o) => o === "silent",
  failed: (o) => o === "error",
  skipped: (o) => o.startsWith("skipped"),
  notChecked: (o) => o.startsWith("not checked"),
  repeat: (o) => o === "repeat",
  sent: (o) => o === "thought",
};

const NODE_VERDICT: Partial<Record<FlowKey, string | null>> = {
  used: "used",
  known: "known",
  allClear: "all_clear",
  outdated: "outdated",
  noAnswer: null,
};

function isWroteKey(key: FlowKey): key is "wrote" | "repeat" {
  return key === "wrote" || key === "repeat";
}

function isSentKey(key: FlowKey): boolean {
  return key === "sent" || key in NODE_VERDICT;
}

export function classifyNodeDialog(node: SelectedFlowNode, session: Session): NodeDialogModel {
  if (isWroteKey(node.key)) return buildWroteDialogModel(node.key, session);
  if (isSentKey(node.key)) return buildSentDialogModel(node.key, session);
  const match = NODE_RECORDS[node.key];
  if (match) return buildRecordsDialogModel(match, session);
  return { kind: "messages" };
}

function buildRecordsDialogModel(
  match: (outcome: string) => boolean,
  session: Session
): NodeDialogModel {
  const thoughtsByNumber = new Map(session.thoughts.map((n) => [n.number, n]));
  const records = (session.recent_moments ?? []).filter((c) => match(c.outcome)).reverse();
  return { kind: "records", records, thoughtsByNumber };
}

function buildWroteDialogModel(key: "wrote" | "repeat", session: Session): NodeDialogModel {
  const held = (session.recent_moments ?? []).filter((c) => c.outcome === "repeat");
  const noteEntries: NodeDialogEntry[] =
    key === "wrote"
      ? session.thoughts.map((note) => ({ kind: "note", at: note.created_at, note }))
      : [];
  const heldEntries: NodeDialogEntry[] = held.map((check) => ({
    kind: "held",
    at: check.at,
    check,
  }));
  const entries = [...noteEntries, ...heldEntries].sort(
    (a, b) => Date.parse(b.at) - Date.parse(a.at)
  );
  return { kind: "wrote", entries };
}

function matchesVerdict(note: SessionThoughtLog, key: FlowKey): boolean {
  if (key === "sent") return true;
  return (note.feedback?.verdict ?? null) === NODE_VERDICT[key];
}

function buildSentDialogModel(key: FlowKey, session: Session): NodeDialogModel {
  const notes = session.thoughts.filter((n) => matchesVerdict(n, key)).reverse();
  return { kind: "sent", notes };
}

function createCycleMark(check: SessionMomentRecord, t: Translate): TraceMark {
  const head = outcomeHead(check.outcome);
  return {
    key: checkKey(check),
    dot: head ? OUTCOME_COLOR[head] : "bg-muted-foreground/40",
    label: head ? outcomePill(t, head, check.thought_number) : check.outcome,
  };
}

export function buildCycleMarks(
  shown: SessionMomentRecord[],
  t: Translate
): Map<number, TraceMark[]> {
  const marks = new Map<number, TraceMark[]>();
  for (const check of shown) {
    if (check.turn_seq == null) continue;
    const list = marks.get(check.turn_seq) ?? [];
    list.push(createCycleMark(check, t));
    marks.set(check.turn_seq, list);
  }
  return marks;
}

function isStagePassed(index: number, reached: number, exit: FlowKey | null): boolean {
  if (index < reached) return true;
  return index === reached && exit === null;
}

function isStageWaiting(
  stage: CycleStage,
  end: { stage: CycleStage; exit: FlowKey | null }
): boolean {
  return stage === "verdict" && end.stage === "sent" && end.exit === null;
}

export function buildCycleStageView(params: {
  stage: CycleStage;
  index: number;
  reached: number;
  end: { stage: CycleStage; exit: FlowKey | null; tone: StopTone };
  t: Translate;
}): CycleStageView {
  const { stage, index, reached, end, t } = params;
  const passed = isStagePassed(index, reached, end.exit);
  const stopped = index === reached && end.exit !== null;
  const waiting = isStageWaiting(stage, end);
  const label = resolveStageLabel({ stage, stopped, waiting, exit: end.exit, t });
  const otherExits = STAGE_EXITS[stage].filter((x) => !(stopped && x === end.exit));
  return { passed, stopped, label, otherExits };
}

function resolveStageLabel(params: {
  stage: CycleStage;
  stopped: boolean;
  waiting: boolean;
  exit: FlowKey | null;
  t: Translate;
}): string {
  const { stage, stopped, waiting, exit, t } = params;
  if (stopped && exit) return t(`flow.${exit}`);
  if (waiting) return t("flow.noAnswer");
  return cycleStageName(t, stage);
}

function hasBatchStart(moment: SessionTurn | null, fromSeq: number | null | undefined): boolean {
  if (!moment || fromSeq == null) return false;
  return fromSeq < moment.seq;
}

function appendMark(marks: Map<number, TraceMark[]>, seq: number, mark: TraceMark): void {
  marks.set(seq, [...(marks.get(seq) ?? []), mark]);
}

export function buildMomentMarks(params: {
  moment: SessionTurn | null;
  fromSeq?: number | null;
  arrives?: number | null;
  t: Translate;
}): Map<number, TraceMark[]> {
  const { moment, fromSeq, arrives, t } = params;
  const marks = new Map<number, TraceMark[]>();
  if (hasBatchStart(moment, fromSeq)) {
    appendMark(marks, fromSeq!, { key: "starts", dot: "bg-primary/50", label: t("momentStarts") });
  }
  if (moment) {
    appendMark(marks, moment.seq, { key: "moment", dot: "bg-primary", label: t("theMoment") });
  }
  if (arrives != null) {
    appendMark(marks, arrives, { key: "arrives", dot: "bg-amber-500", label: t("thoughtArrives") });
  }
  return marks;
}

function buildMomentTabs(wrote: boolean, t: Translate): Array<{ id: MomentTab; label: string }> {
  const tabs: Array<{ id: MomentTab; label: string }> = [{ id: "moment", label: t("tabMoment") }];
  if (wrote) tabs.push({ id: "thought", label: t("tabThought") });
  tabs.push({ id: "tracing", label: t("tabTracing") });
  return tabs;
}

export function resolveMomentHeader(params: {
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  notes: SessionThoughtLog[];
  t: Translate;
  locale: string;
}): MomentHeaderInfo {
  const { check, thought, notes, t, locale } = params;
  const wrote = Boolean(thought || check.thought);
  const repeated =
    check.repeat_of != null ? notes.find((n) => n.number === check.repeat_of) : undefined;
  const turnsLabel = formatMomentTurnsLabel(check, t);
  const description = [new Date(check.at).toLocaleString(locale), turnsLabel]
    .filter(Boolean)
    .join(" · ");
  return { wrote, repeated, tabs: buildMomentTabs(wrote, t), description };
}

function formatMomentTurnsLabel(check: SessionMomentRecord, t: Translate): string | null {
  if (check.turn_seq == null) return null;
  if (check.from_seq != null && check.from_seq < check.turn_seq) {
    return t("momentTurns", { from: check.from_seq, to: check.turn_seq });
  }
  return `#${check.turn_seq}`;
}

export function buildTracingSteps(params: {
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  t: Translate;
  locale: string;
}): TraceStepView[] {
  const { check, thought, t, locale } = params;
  const head = outcomeHead(check.outcome);
  const sum = checkSummary(check);
  const steps: TraceStepView[] = [
    { label: t("traceSeen"), state: "done", time: timeOf(check.seen_at ?? check.at, locale) },
  ];
  const waitStep = buildWaitStep(check, t);
  if (waitStep) steps.push(waitStep);
  steps.push(...buildCheckStageSteps({ check, thought, head, reason: sum.reason, t }));
  if (thought) steps.push(...buildThoughtDeliverySteps({ thought, t, locale }));
  return steps;
}

function buildWaitStep(check: SessionMomentRecord, t: Translate): TraceStepView | null {
  if (!check.seen_at || !check.started_at) return null;
  const diff = Date.parse(check.started_at) - Date.parse(check.seen_at);
  return { label: t("traceWaited"), state: "done", time: seconds(diff) };
}

function isPreCheckStop(head: Outcome | null): head is "notChecked" | "skipped" {
  return head === "notChecked" || head === "skipped";
}

function buildCheckStageSteps(params: {
  check: SessionMomentRecord;
  thought: SessionThoughtLog | undefined;
  head: Outcome | null;
  reason: string | null;
  t: Translate;
}): TraceStepView[] {
  const { check, thought, head, reason, t } = params;
  if (isPreCheckStop(head)) {
    return [{ label: t(`flow.${head}`), state: "stop", detail: reason ?? undefined }];
  }
  const checkedStep: TraceStepView = {
    label: t("traceChecked"),
    state: head === "error" ? "stop" : "done",
    time: check.ms != null ? seconds(check.ms) : undefined,
    steps: buildCheckSubsteps(thought, t),
  };
  const outcomeStep = buildOutcomeStopStep(check, head, t);
  return outcomeStep ? [checkedStep, outcomeStep] : [checkedStep];
}

function formatTraceSubstep(
  st: { kind: string; ms: number; detail: string },
  t: Translate
): TraceSubstep {
  return {
    label: stepLabel(t, st),
    time: seconds(st.ms),
    detail: stepDetail(t, st.detail) || undefined,
  };
}

function buildCheckSubsteps(thought: SessionThoughtLog | undefined, t: Translate): TraceSubstep[] {
  const trace = thought?.trace;
  if (!trace) return [];
  const substeps = trace.steps.map((st) => formatTraceSubstep(st, t));
  if (trace.memories.length > 0) {
    substeps.push({
      label: t("traceMemories", { count: trace.memories.length }),
      detail: trace.memories.map((m) => m.text).join(" · "),
    });
  }
  return substeps;
}

function formatRepeatDetail(check: SessionMomentRecord, t: Translate): string | undefined {
  if (!check.repeat_reason) return undefined;
  return t(`repeatWhy.${check.repeat_reason}`, { number: check.repeat_of ?? "?" });
}

function buildOutcomeStopStep(
  check: SessionMomentRecord,
  head: Outcome | null,
  t: Translate
): TraceStepView | null {
  if (head === "repeat") {
    return { label: t("flow.repeat"), state: "stop", detail: formatRepeatDetail(check, t) };
  }
  if (head === "silent") return { label: t("flow.silent"), state: "stop" };
  if (head === "error") return { label: t("flow.failed"), state: "stop" };
  return null;
}

function buildSentStep(thought: SessionThoughtLog, t: Translate, locale: string): TraceStepView {
  return {
    label: t("flow.sent"),
    state: thought.delivered_at ? "done" : "next",
    time: thought.delivered_at ? timeOf(thought.delivered_at, locale) : undefined,
  };
}

function buildVerdictStep(thought: SessionThoughtLog, t: Translate): TraceStepView {
  const verdict = thoughtSummary(thought, null);
  const hasVerdict = verdict.verdict !== "none";
  return {
    label: hasVerdict ? t(`verdictName.${verdict.verdict}`) : t("flow.noAnswer"),
    state: hasVerdict ? "done" : "next",
    detail: verdict.reason ?? undefined,
  };
}

function buildThoughtDeliverySteps(params: {
  thought: SessionThoughtLog;
  t: Translate;
  locale: string;
}): TraceStepView[] {
  const { thought, t, locale } = params;
  return [buildSentStep(thought, t, locale), buildVerdictStep(thought, t)];
}
