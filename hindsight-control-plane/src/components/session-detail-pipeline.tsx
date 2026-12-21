"use client";

import { useState, type KeyboardEvent } from "react";
import { ResponsiveContainer, Sankey, Tooltip } from "recharts";
import type { TooltipContentProps } from "recharts";
import type { SessionDetail as Session } from "@/lib/api";
import {
  busiestColumn,
  pipelineCounts,
  sessionFlow,
  workflowTotals,
  type CycleStage,
  type FlowKey,
  type PipelineCounts,
} from "@/lib/sessions";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import {
  buildFlowCaptions,
  checkKey,
  CHIP_HEIGHT,
  computeChipLayout,
  cycleStageName,
  MIN_NODE_HEIGHT,
  NODE_PADDING,
  NODE_WIDTH,
  TONE_COLOR,
  type FlowNodeData,
  type Opened,
  type SankeyLinkProps,
  type SankeyNodeProps,
  type SelectedFlowNode,
  type Translate,
} from "./session-detail-model";
import {
  classifyNodeDialog,
  type NodeDialogEntry,
  type NodeDialogModel,
} from "./session-detail-trace-model";
import { HeldRow, MomentRow, NoteRow, Section } from "./session-detail-rows";

function PipelineChart({
  data,
  height,
  skipped,
  hover,
  chartWidth,
  t,
  onHover,
  onSelect,
  onResize,
}: {
  data: { nodes: FlowNodeData[]; links: Array<{ source: number; target: number; value: number }> };
  height: number;
  skipped: PipelineCounts["skipped"];
  hover: FlowKey | null;
  chartWidth: number;
  t: Translate;
  onHover: (key: FlowKey | null) => void;
  onSelect: (node: SelectedFlowNode) => void;
  onResize: (width: number) => void;
}) {
  return (
    <div className="max-w-full overflow-x-auto">
      <div className="min-w-[560px]" style={{ height }}>
        <ResponsiveContainer width="100%" height="100%" onResize={onResize}>
          <Sankey
            data={data}
            align="left"
            verticalAlign="top"
            sort={false}
            nodeWidth={NODE_WIDTH}
            nodePadding={NODE_PADDING}
            margin={{ top: 20, right: 130, bottom: 20, left: 4 }}
            node={(p: SankeyNodeProps) => (
              <FlowNode
                {...p}
                hover={hover}
                onHover={onHover}
                onSelect={onSelect}
                chartWidth={chartWidth}
              />
            )}
            link={(p: SankeyLinkProps) => <FlowLink {...p} hover={hover} />}
          >
            <Tooltip content={<FlowTooltip skipped={skipped} t={t} />} />
          </Sankey>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function Pipeline({
  session,
  t,
  locale,
  onOpen,
  onJumpToTimeline,
}: {
  session: Session;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
  onJumpToTimeline: () => void;
}) {
  const [hover, setHover] = useState<FlowKey | null>(null);
  const [selected, setSelected] = useState<SelectedFlowNode | null>(null);
  const [chartWidth, setChartWidth] = useState(0);
  const counts = pipelineCounts(session);
  const flow = sessionFlow(counts);
  const captions = buildFlowCaptions(t);
  const data = {
    nodes: flow.nodes.map(
      (n): FlowNodeData => ({ ...n, name: t(`flow.${n.key}`), caption: captions[n.key] })
    ),
    links: flow.links,
  };
  const height = Math.max(240, busiestColumn(flow.nodes) * (CHIP_HEIGHT + NODE_PADDING) + 100);

  return (
    <>
      <Section title={t("pipelineTitle")}>
        {counts.skippedTotal > 0 && (
          <details className="mb-2 text-xs text-muted-foreground">
            <summary className="cursor-pointer">
              {t("stageSkipped", { count: counts.skippedTotal })}
            </summary>
            <SkippedList skipped={counts.skipped} t={t} />
          </details>
        )}
        <WorkflowTotals counts={counts} t={t} locale={locale} />
        {data.links.length === 0 ? (
          <p className="text-sm text-muted-foreground">{t("activityEmpty")}</p>
        ) : (
          <PipelineChart
            data={data}
            height={height}
            skipped={counts.skipped}
            hover={hover}
            chartWidth={chartWidth}
            t={t}
            onHover={setHover}
            onSelect={setSelected}
            onResize={setChartWidth}
          />
        )}
      </Section>
      <NodeDialog
        node={selected}
        session={session}
        t={t}
        locale={locale}
        onClose={() => setSelected(null)}
        onOpen={(item) => {
          setSelected(null);
          onOpen(item);
        }}
        onJumpToTimeline={() => {
          setSelected(null);
          onJumpToTimeline();
        }}
      />
    </>
  );
}

function SkippedList({ skipped, t }: { skipped: PipelineCounts["skipped"]; t: Translate }) {
  return (
    <ul className="mt-1 max-w-xs space-y-0.5">
      {skipped.map((s) => (
        <li key={s.reason} className="flex justify-between gap-3">
          <span className="min-w-0 break-words">{s.reason || t("outcome.skipped")}</span>
          <span className="tabular-nums">{s.count}</span>
        </li>
      ))}
    </ul>
  );
}

function FlowNode({
  x,
  y,
  width,
  height,
  payload,
  hover,
  onHover,
  onSelect,
  chartWidth,
}: SankeyNodeProps & {
  hover: FlowKey | null;
  onHover: (key: FlowKey | null) => void;
  onSelect: (node: SelectedFlowNode) => void;
  chartWidth: number;
}) {
  const node = payload as SelectedFlowNode;
  const color = TONE_COLOR[node.tone];
  const barHeight = Math.max(height, MIN_NODE_HEIGHT);
  const mid = y + height / 2;
  const count = node.value.toLocaleString();
  const { chipWidth, chipX } = computeChipLayout({ x, width, name: node.name, count, chartWidth });
  const dim = hover !== null && hover !== node.key;
  const handleKeyDown = (e: KeyboardEvent<SVGGElement>) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    e.preventDefault();
    onSelect(node);
  };

  return (
    <g
      opacity={dim ? 0.5 : 1}
      role="button"
      tabIndex={0}
      aria-label={`${node.name} ${count}`}
      style={{ cursor: "pointer", outline: "none" }}
      onMouseEnter={() => onHover(node.key)}
      onMouseLeave={() => onHover(null)}
      onFocus={() => onHover(node.key)}
      onBlur={() => onHover(null)}
      onClick={() => onSelect(node)}
      onKeyDown={handleKeyDown}
    >
      <rect x={x} y={mid - barHeight / 2} width={width} height={barHeight} fill={color} rx={2} />
      <rect
        x={chipX}
        y={mid - CHIP_HEIGHT / 2}
        width={chipWidth}
        height={CHIP_HEIGHT}
        rx={4}
        fill="var(--card)"
        stroke="var(--border)"
      />
      <rect
        x={chipX}
        y={mid - CHIP_HEIGHT / 2}
        width={3}
        height={CHIP_HEIGHT}
        rx={1}
        fill={color}
      />
      <text x={chipX + 9} y={mid - 3} fontSize={11} fill="var(--muted-foreground)">
        {node.name}
      </text>
      <text x={chipX + 9} y={mid + 10} fontSize={11} fontWeight={600} fill="var(--foreground)">
        {count}
      </text>
    </g>
  );
}

function linkOpacity(hover: FlowKey | null, source: FlowKey, target: FlowKey): number {
  if (hover === null) return 0.35;
  return hover === source || hover === target ? 0.6 : 0.08;
}

function FlowLink({
  sourceX,
  sourceY,
  sourceControlX,
  targetX,
  targetY,
  targetControlX,
  linkWidth,
  payload,
  hover,
}: SankeyLinkProps & { hover: FlowKey | null }) {
  const source = payload.source as FlowNodeData;
  const target = payload.target as FlowNodeData;
  return (
    <path
      d={`M${sourceX},${sourceY} C${sourceControlX},${sourceY} ${targetControlX},${targetY} ${targetX},${targetY}`}
      fill="none"
      stroke={TONE_COLOR[target.tone]}
      strokeOpacity={linkOpacity(hover, source.key, target.key)}
      strokeWidth={Math.max(linkWidth, 1)}
    />
  );
}

function WroteNodeList({
  entries,
  t,
  locale,
  onOpen,
}: {
  entries: NodeDialogEntry[];
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  if (entries.length === 0) {
    return <p className="text-sm text-muted-foreground">{t("activityEmpty")}</p>;
  }
  return (
    <ul className="min-w-0 space-y-1.5 overflow-y-auto pr-1">
      {entries.map((entry, idx) => (
        <li key={idx}>
          {entry.kind === "note" ? (
            <NoteRow note={entry.note} t={t} onOpen={onOpen} />
          ) : (
            <HeldRow check={entry.check} t={t} locale={locale} onOpen={onOpen} />
          )}
        </li>
      ))}
    </ul>
  );
}

function SentNodeList({
  notes,
  t,
  onOpen,
}: {
  notes: Extract<NodeDialogModel, { kind: "sent" }>["notes"];
  t: Translate;
  onOpen: (item: Opened) => void;
}) {
  if (notes.length === 0) {
    return <p className="text-sm text-muted-foreground">{t("activityEmpty")}</p>;
  }
  return (
    <ul className="min-w-0 space-y-1.5 overflow-y-auto pr-1">
      {notes.map((note) => (
        <li key={note.seq}>
          <NoteRow note={note} t={t} onOpen={onOpen} />
        </li>
      ))}
    </ul>
  );
}

function RecordsNodeList({
  model,
  nodeValue,
  t,
  locale,
  onOpen,
}: {
  model: Extract<NodeDialogModel, { kind: "records" }>;
  nodeValue: number;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
}) {
  return (
    <>
      <p className="text-xs text-muted-foreground">
        {t("nodeRecords", { shown: model.records.length, total: nodeValue })}
      </p>
      {model.records.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t("activityEmpty")}</p>
      ) : (
        <ul className="min-w-0 space-y-1 overflow-y-auto pr-1">
          {model.records.map((check) => (
            <li key={checkKey(check)}>
              <MomentRow
                check={check}
                thoughts={model.thoughtsByNumber}
                t={t}
                locale={locale}
                onOpen={onOpen}
              />
            </li>
          ))}
        </ul>
      )}
    </>
  );
}

function MessagesNodeNotice({
  t,
  onJumpToTimeline,
}: {
  t: Translate;
  onJumpToTimeline: () => void;
}) {
  return (
    <>
      <p className="text-sm text-muted-foreground">{t("nodeMessages")}</p>
      <div>
        <Button variant="outline" size="sm" onClick={onJumpToTimeline}>
          {t("jumpTimeline")}
        </Button>
      </div>
    </>
  );
}

function NodeDialogBody({
  model,
  nodeValue,
  t,
  locale,
  onOpen,
  onJumpToTimeline,
}: {
  model: NodeDialogModel;
  nodeValue: number;
  t: Translate;
  locale: string;
  onOpen: (item: Opened) => void;
  onJumpToTimeline: () => void;
}) {
  switch (model.kind) {
    case "wrote":
      return <WroteNodeList entries={model.entries} t={t} locale={locale} onOpen={onOpen} />;
    case "sent":
      return <SentNodeList notes={model.notes} t={t} onOpen={onOpen} />;
    case "records":
      return (
        <RecordsNodeList
          model={model}
          nodeValue={nodeValue}
          t={t}
          locale={locale}
          onOpen={onOpen}
        />
      );
    case "messages":
      return <MessagesNodeNotice t={t} onJumpToTimeline={onJumpToTimeline} />;
  }
}

function NodeDialog({
  node,
  session,
  t,
  locale,
  onClose,
  onOpen,
  onJumpToTimeline,
}: {
  node: SelectedFlowNode | null;
  session: Session;
  t: Translate;
  locale: string;
  onClose: () => void;
  onOpen: (item: Opened) => void;
  onJumpToTimeline: () => void;
}) {
  const model = node ? classifyNodeDialog(node, session) : null;
  return (
    <Dialog open={!!node} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="flex max-h-[85dvh] w-[calc(100vw-1rem)] flex-col gap-3 overflow-hidden p-4 sm:max-w-2xl sm:p-6">
        <DialogHeader>
          <DialogTitle>
            {node?.name} · {node?.value.toLocaleString()}
          </DialogTitle>
          <DialogDescription>{node?.caption}</DialogDescription>
        </DialogHeader>
        {node && model && (
          <NodeDialogBody
            model={model}
            nodeValue={node.value}
            t={t}
            locale={locale}
            onOpen={onOpen}
            onJumpToTimeline={onJumpToTimeline}
          />
        )}
      </DialogContent>
    </Dialog>
  );
}

type TooltipNodeItem = Partial<FlowNodeData> & {
  value?: number;
  source?: FlowNodeData;
  target?: FlowNodeData;
};

function FlowNodeTooltipContent({
  node,
  skipped,
  t,
}: {
  node: TooltipNodeItem;
  skipped: PipelineCounts["skipped"];
  t: Translate;
}) {
  return (
    <>
      <div className="font-medium text-foreground">
        {node.name} · {node.value?.toLocaleString()}
      </div>
      <div className="mt-0.5 text-muted-foreground">{node.caption}</div>
      {node.key === "skipped" && <SkippedList skipped={skipped} t={t} />}
    </>
  );
}

function FlowTooltip({
  active,
  payload,
  skipped,
  t,
}: Partial<TooltipContentProps<number, string>> & {
  skipped: PipelineCounts["skipped"];
  t: Translate;
}) {
  const entry = payload?.[0];
  if (!active || !entry) return null;
  const item = (entry.payload as { payload?: unknown })?.payload ?? entry.payload;
  const node = item as TooltipNodeItem;
  return (
    <div className="max-w-xs rounded-lg border border-border/60 bg-popover/95 px-3 py-2 text-xs shadow-md backdrop-blur-sm">
      {node.key ? (
        <FlowNodeTooltipContent node={node} skipped={skipped} t={t} />
      ) : (
        <div className="font-medium text-foreground">
          {node.source?.name} → {node.target?.name}: {entry.value?.toLocaleString()}
        </div>
      )}
    </div>
  );
}

function WorkflowStageItem({
  stage,
  count,
  exits,
  index,
  moments,
  t,
  locale,
}: {
  stage: CycleStage;
  count: number;
  exits: Array<{ key: FlowKey; count: number }>;
  index: number;
  moments: number;
  t: Translate;
  locale: string;
}) {
  return (
    <li className="flex min-w-0 flex-1 items-start">
      {index > 0 && <span className="mt-6 h-0.5 w-4 shrink-0 bg-primary/40" />}
      <div className="min-w-0 flex-1">
        <div className="rounded-lg border border-primary/40 bg-primary/5 px-2.5 py-1.5">
          <div className="truncate text-[11px] text-muted-foreground">
            {cycleStageName(t, stage)}
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="text-lg font-semibold tabular-nums">
              {count.toLocaleString(locale)}
            </span>
            {index > 0 && (
              <span className="text-[10px] tabular-nums text-muted-foreground">
                {Math.round((count / moments) * 100)}%
              </span>
            )}
          </div>
        </div>
        {exits.length > 0 && (
          <ul className="mt-1 space-y-px text-[10px] leading-tight text-muted-foreground">
            {exits.map((x) => (
              <li
                key={x.key}
                className={cn("flex justify-between gap-2", x.count === 0 && "opacity-50")}
              >
                <span className="truncate">↳ {t(`flow.${x.key}`)}</span>
                <span className="tabular-nums">{x.count.toLocaleString(locale)}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </li>
  );
}

function WorkflowTotals({
  counts,
  t,
  locale,
}: {
  counts: PipelineCounts;
  t: Translate;
  locale: string;
}) {
  const totals = workflowTotals(counts);
  const moments = totals[0].count;
  if (moments === 0) return null;
  return (
    <div className="mb-4 max-w-full overflow-x-auto">
      <ol className="flex min-w-[560px] items-start">
        {totals.map((item, i) => (
          <WorkflowStageItem
            key={item.stage}
            stage={item.stage}
            count={item.count}
            exits={item.exits}
            index={i}
            moments={moments}
            t={t}
            locale={locale}
          />
        ))}
      </ol>
    </div>
  );
}
