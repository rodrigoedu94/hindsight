// @vitest-environment jsdom
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { SessionDetail as Session } from "@/lib/api";

const getSession = vi.fn();
const getSessionTurns = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn() }),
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
    getSession: (...args: unknown[]) => getSession(...args),
    getSessionTurns: (...args: unknown[]) => getSessionTurns(...args),
    searchSessions: vi.fn(),
    updateSession: vi.fn(),
  },
}));

vi.mock("recharts", () => ({
  ResponsiveContainer: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
  Sankey: () => <div data-testid="sankey" />,
  Tooltip: () => null,
}));

globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as unknown as typeof ResizeObserver;

const { SessionDetail } = await import("@/components/session-detail");

function makeSession(thoughtsEnabled: boolean): Session {
  return {
    session_id: "sess-1",
    document_id: "doc-1",
    settings: {
      document: true,
      thoughts: thoughtsEnabled,
      drop_saved_turns: false,
      index_tool_output: false,
    },
    turn_count: 0,
    message_count: 0,
    checked_count: 0,
    thought_count: 0,
    verdicts: {},
    saved_turn_count: 0,
    unsaved_turn_count: 0,
    acked_thought: 0,
    checking: false,
    created_at: "2026-12-19T00:00:00Z",
    last_event_at: null,
    metadata: {},
    request: "",
    files: [],
    outcomes: {},
    thoughts: [],
    recent_moments: [],
  };
}

describe("SessionDetail thoughts state", () => {
  beforeEach(() => {
    getSession.mockReset();
    getSessionTurns.mockReset();
    getSessionTurns.mockResolvedValue({ items: [] });
  });

  afterEach(() => {
    cleanup();
  });

  it("treats thoughts as off when session.settings.thoughts is false even with an empty thoughts array", async () => {
    getSession.mockResolvedValue(makeSession(false));

    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);

    const badge = await screen.findByText("thoughtsOff");
    expect(badge.className).toContain("border-border");
    expect(badge.className).not.toContain("bg-emerald-500/15");

    const thoughtsTab = screen.getByRole("tab", { name: /tabThoughts/ });
    expect(thoughtsTab.textContent).toContain("Off");

    fireEvent.click(thoughtsTab);
    await waitFor(() => {
      expect(screen.getByText("thoughtsOffTitle")).toBeTruthy();
      expect(screen.getByText("thoughtsOffHint")).toBeTruthy();
    });
  });

  it("treats thoughts as on when session.settings.thoughts is true even with an empty thoughts array", async () => {
    getSession.mockResolvedValue(makeSession(true));

    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);

    const badge = await screen.findByText("thoughtsOn");
    expect(badge.className).toContain("bg-emerald-500/15");

    const thoughtsTab = screen.getByRole("tab", { name: /tabThoughts/ });
    expect(thoughtsTab.textContent).not.toContain("Off");

    fireEvent.click(thoughtsTab);
    await waitFor(() => {
      expect(screen.queryByText("thoughtsOffTitle")).toBeNull();
    });
  });
});
