// @vitest-environment jsdom
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import {
  buildAssistantTurn,
  buildMoment,
  buildSession,
  buildThought,
  buildUserTurn,
} from "./session-detail-fixtures";

const mockPush = vi.fn();
const mockGetSession = vi.fn();
const mockGetSessionTurns = vi.fn();

type SankeyMockNode = { key: string; name: string; caption: string; tone: string };
type SankeyMockProps = {
  data: {
    nodes: SankeyMockNode[];
    links: Array<{ source: number; target: number; value: number }>;
  };
  node?: (props: {
    x: number;
    y: number;
    width: number;
    height: number;
    payload: SankeyMockNode & { value: number };
  }) => ReactNode;
};

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: mockPush }),
}));

vi.mock("next-intl", () => ({
  useLocale: () => "en",
  useTranslations: () => (key: string, values?: Record<string, unknown>) =>
    values ? `${key}:${Object.values(values).join(",")}` : key,
}));

vi.mock("@/lib/bank-context", () => ({
  useBank: () => ({ currentBank: "bank-1" }),
}));

vi.mock("@/lib/api", () => ({
  client: {
    getSession: (...args: unknown[]) => mockGetSession(...args),
    getSessionTurns: (...args: unknown[]) => mockGetSessionTurns(...args),
    listSessions: vi.fn().mockResolvedValue({ totals: { verdicts: {} } }),
    searchSessions: vi.fn(),
    updateSession: vi.fn(),
  },
}));

vi.mock("recharts", () => ({
  ResponsiveContainer: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
  Sankey: ({ data, node }: SankeyMockProps) => (
    <svg data-testid="sankey">
      {data.nodes.map((item, idx) =>
        node ? (
          <g key={item.key}>
            {node({
              x: idx * 80,
              y: 20,
              width: 10,
              height: 20,
              payload: { ...item, value: idx + 1 },
            })}
          </g>
        ) : null
      )}
    </svg>
  ),
  Tooltip: () => null,
}));

vi.mock("@/components/sessions-ridgeline", () => ({
  SessionsRidgeline: () => <div data-testid="ridgeline" />,
}));

globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as unknown as typeof ResizeObserver;

const { SessionDetail } = await import("@/components/session-detail");

function buildRichThoughtsSession() {
  const sentThought = buildThought();
  const sentMoment = buildMoment();
  const repeatMoment = buildMoment({
    at: "2026-12-19T00:02:00Z",
    outcome: "repeat",
    thought_number: null,
    repeat_reason: "same_words",
    repeat_of: 1,
    thought: "Duplicate cache reminder",
    turn_seq: 3,
    from_seq: 3,
  });
  const skippedMoment = buildMoment({
    at: "2026-12-19T00:02:30Z",
    outcome: "skipped: too short",
    thought_number: null,
    turn_seq: 4,
    from_seq: 4,
  });

  return buildSession({
    turn_count: 4,
    message_count: 8,
    checked_count: 2,
    thought_count: 1,
    verdicts: { used: 1 },
    outcomes: {
      thought: 1,
      repeat: 1,
      "skipped: too short": 1,
    },
    thoughts: [sentThought],
    recent_moments: [sentMoment, repeatMoment, skippedMoment],
  });
}

function buildConversationTurns() {
  return [
    buildUserTurn(1, "Update cache handling", "2026-12-19T00:01:00Z"),
    buildAssistantTurn(2, "Reading cache file", {
      at: "2026-12-19T00:01:10Z",
      toolName: "Read",
      toolArgs: '{"file_path":"src/cache.ts"}',
    }),
    buildAssistantTurn(3, "Purging cache now", {
      at: "2026-12-19T00:01:30Z",
    }),
    buildUserTurn(4, "ok", "2026-12-19T00:02:25Z"),
  ];
}

describe("SessionDetail thoughts pipeline, cycles, and moment dialogs", () => {
  beforeEach(() => {
    mockPush.mockReset();
    mockGetSession.mockReset();
    mockGetSessionTurns.mockReset();
    mockGetSessionTurns.mockResolvedValue({ items: buildConversationTurns(), more: false });
  });

  afterEach(() => {
    cleanup();
  });

  it("switches to settings from the thoughts-off empty state", async () => {
    mockGetSession.mockResolvedValue(
      buildSession({
        settings: {
          document: true,
          thoughts: false,
          drop_saved_turns: false,
          index_tool_output: false,
        },
      })
    );
    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);

    fireEvent.click(await screen.findByRole("tab", { name: /tabThoughts/ }));
    fireEvent.click(await screen.findByRole("button", { name: "settings" }));
    expect(await screen.findByText("flagsTitle")).toBeTruthy();
  });

  it("renders pipeline workflow, skipped summary, and opens Sankey node dialogs", async () => {
    mockGetSession.mockResolvedValue(buildRichThoughtsSession());
    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);

    fireEvent.click(await screen.findByRole("tab", { name: /tabThoughts/ }));
    expect(screen.getByText("pipelineTitle")).toBeTruthy();
    expect(screen.getByText("stageSkipped:1")).toBeTruthy();
    expect(screen.getByText("too short")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /flow\.wrote/ }));
    expect(await screen.findByText("Remember to check cache invalidation")).toBeTruthy();
    expect(screen.getByText("Duplicate cache reminder")).toBeTruthy();

    fireEvent.click(screen.getByText("Duplicate cache reminder"));
    expect(await screen.findByText("sectionHeld")).toBeTruthy();
    expect(screen.getAllByText("repeatWhy.same_words:1").length).toBeGreaterThan(0);
  });

  it("opens sent thought dialog as one page: words, answer, memories, source, steps and full trace", async () => {
    mockGetSession.mockResolvedValue(buildRichThoughtsSession());
    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);

    fireEvent.click(await screen.findByRole("tab", { name: /tabThoughts/ }));
    const sankey = screen.getByTestId("sankey");
    fireEvent.click(within(sankey).getByRole("button", { name: /flow\.sent/ }));
    fireEvent.click(await screen.findByText("Remember to check cache invalidation"));

    expect(await screen.findByText("sectionTold")).toBeTruthy();
    expect(screen.getByText("Always purge cache after deploy")).toBeTruthy();
    expect(screen.getByText(/Cache keys expire after deploy/)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "doc-src-1" }));
    expect(mockPush).toHaveBeenCalledWith(
      expect.stringContaining("view=documents&document=doc-src-1")
    );

    expect(screen.getByText(/sumVerdict\.used/)).toBeTruthy();
    expect(screen.getByText("feed.whyWork")).toBeTruthy();
    expect(screen.getByText("traceSeen")).toBeTruthy();
    expect(screen.getByText("traceWaited")).toBeTruthy();
    expect(screen.getByText("traceChecked")).toBeTruthy();
    expect(screen.getByText("traceFound:cache invalidation,2")).toBeTruthy();
    expect(screen.getByText("traceKept:1,2")).toBeTruthy();
    expect(screen.getByText("traceSearched")).toBeTruthy();
    expect(screen.getByText("dialogFullTrace")).toBeTruthy();
    expect(screen.getByText("Anything relevant?")).toBeTruthy();
    expect(screen.getByText("Editing cache logic")).toBeTruthy();
    expect(screen.getByText("feed.conversation")).toBeTruthy();
  });

  it("filters cycles by outcome and toggles moments-only view", async () => {
    mockGetSession.mockResolvedValue(buildRichThoughtsSession());
    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);

    fireEvent.click(await screen.findByRole("tab", { name: /tabThoughts/ }));
    expect(screen.getByText("cycleTitle")).toBeTruthy();

    const momentsOnlyBtn = screen.getByRole("button", { name: "cycleMomentsOnly" });
    fireEvent.click(momentsOnlyBtn);
    expect(momentsOnlyBtn.className).toContain("text-primary");

    const skippedFilter = screen.getByRole("button", { name: "flow.skipped" });
    expect(skippedFilter.getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(skippedFilter);
    expect(skippedFilter.getAttribute("aria-pressed")).toBe("false");
  });

  it("opens records and messages node dialogs via keyboard and click", async () => {
    mockGetSession.mockResolvedValue(buildRichThoughtsSession());
    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);

    fireEvent.click(await screen.findByRole("tab", { name: /tabThoughts/ }));
    const sankey = screen.getByTestId("sankey");
    const messagesNode = within(sankey).getByRole("button", { name: /flow\.messages/ });
    fireEvent.keyDown(messagesNode, { key: "Enter" });
    expect(await screen.findByText("nodeMessages")).toBeTruthy();
    expect(screen.getByRole("button", { name: "jumpTimeline" })).toBeTruthy();
  });
});
