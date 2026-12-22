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
    listSessions: vi.fn().mockResolvedValue({ totals: { verdicts: {} } }),
    searchSessions: vi.fn(),
    updateSession: vi.fn(),
  },
}));

vi.mock("recharts", () => ({
  ResponsiveContainer: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
  Sankey: () => <div data-testid="sankey" />,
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

  it.each([false, true])("uses the thoughts setting (%s) even with no notes", async (enabled) => {
    getSession.mockResolvedValue(makeSession(enabled));
    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);

    const tab = await screen.findByRole("tab", { name: /tabThoughts/ });
    expect(tab.textContent?.includes("Off")).toBe(!enabled);
    fireEvent.click(tab);
    await waitFor(() => {
      expect(Boolean(screen.queryByText("pipelineTitle"))).toBe(enabled);
      expect(Boolean(screen.queryByText("followsTitle"))).toBe(!enabled);
    });
  });
});
