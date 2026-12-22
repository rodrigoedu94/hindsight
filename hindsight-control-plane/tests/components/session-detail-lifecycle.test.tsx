// @vitest-environment jsdom
import type { ReactNode } from "react";
import { renderToString } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { buildAssistantTurn, buildSession, buildUserTurn } from "./session-detail-fixtures";

const mockPush = vi.fn();
const mockGetSession = vi.fn();
const mockGetSessionTurns = vi.fn();
const mockSearchSessions = vi.fn();
const mockUpdateSession = vi.fn();
let mockCurrentBank: string | null = "bank-1";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: mockPush }),
}));

vi.mock("next-intl", () => ({
  useLocale: () => "en",
  useTranslations: () => (key: string, values?: Record<string, unknown>) =>
    values ? `${key}:${Object.values(values).join(",")}` : key,
}));

vi.mock("@/lib/bank-context", () => ({
  useBank: () => ({ currentBank: mockCurrentBank }),
}));

vi.mock("@/lib/api", () => ({
  client: {
    getSession: (...args: unknown[]) => mockGetSession(...args),
    getSessionTurns: (...args: unknown[]) => mockGetSessionTurns(...args),
    searchSessions: (...args: unknown[]) => mockSearchSessions(...args),
    updateSession: (...args: unknown[]) => mockUpdateSession(...args),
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

function resetMocks() {
  mockCurrentBank = "bank-1";
  mockPush.mockReset();
  mockGetSession.mockReset();
  mockGetSessionTurns.mockReset();
  mockSearchSessions.mockReset();
  mockUpdateSession.mockReset();
  mockGetSessionTurns.mockResolvedValue({ items: [], more: false });
  mockSearchSessions.mockResolvedValue({ hits: [], more: false });
}

describe("SessionDetail lifecycle, trace, settings, and SSR", () => {
  beforeEach(resetMocks);
  afterEach(() => {
    vi.useRealTimers();
    cleanup();
  });

  it("renders safely under SSR without accessing browser globals", () => {
    const html = renderToString(
      <SessionDetail sessionId="sess-ssr" focusSeq={null} onBack={() => {}} />
    );
    expect(html).toContain('role="status"');
  });

  it("shows 404 state and invokes onBack when back button is clicked", async () => {
    const onBack = vi.fn();
    mockGetSession.mockRejectedValue({ status: 404 });
    render(<SessionDetail sessionId="missing" focusSeq={null} onBack={onBack} />);

    expect(await screen.findByText("notFound")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /backToSessions/ }));
    expect(onBack).toHaveBeenCalledTimes(1);
  });

  it("shows generic error state when initial fetch fails with non-404", async () => {
    mockGetSession.mockRejectedValue(new Error("boom"));
    render(<SessionDetail sessionId="err-1" focusSeq={null} onBack={vi.fn()} />);

    expect(await screen.findByText("boom")).toBeTruthy();
  });

  it("does not fetch when no bank is active", () => {
    mockCurrentBank = null;
    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);
    expect(mockGetSession).not.toHaveBeenCalled();
  });

  it("renders header metadata, checking badge, and opens saved document", async () => {
    mockGetSession.mockResolvedValue(
      buildSession({
        session_id: "sess-nav",
        document_id: "doc/42",
        saved_turn_count: 3,
        turn_count: 5,
        checking: true,
        last_event_at: "2026-12-19T00:05:00Z",
        metadata: { harness: "claude-code" },
      })
    );
    mockGetSessionTurns.mockResolvedValue({
      items: [buildUserTurn(1, "hello")],
      more: false,
    });
    render(<SessionDetail sessionId="sess-nav" focusSeq={null} onBack={vi.fn()} />);

    expect(await screen.findByText("sess-nav")).toBeTruthy();
    expect(screen.getByText("checking")).toBeTruthy();
    expect(screen.getByText("turnCount:5")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /openDocument/ }));
    expect(mockPush).toHaveBeenCalledWith(
      expect.stringContaining("view=documents&document=doc%2F42")
    );
  });

  it("displays turnsError when turn fetch fails", async () => {
    mockGetSession.mockResolvedValue(buildSession({ turn_count: 2 }));
    mockGetSessionTurns.mockRejectedValue(new Error("turns unavailable"));
    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);

    expect(await screen.findByText("turnsError:turns unavailable")).toBeTruthy();
  });

  it("debounces session search and jumps to a hit outside the loaded range", async () => {
    vi.useFakeTimers();
    mockGetSession.mockResolvedValue(buildSession({ turn_count: 250 }));
    mockGetSessionTurns.mockResolvedValue({
      items: [buildUserTurn(250, "latest prompt")],
      more: false,
    });
    mockSearchSessions.mockResolvedValue({
      hits: [
        {
          session_id: "sess-1",
          seq: 10,
          role: "user",
          at: "2026-12-19T00:00:10Z",
          snippet: "old hit text",
          score: 0.9,
        },
      ],
      more: false,
    });

    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const input = screen.getByLabelText("traceSearchPlaceholder");
    fireEvent.change(input, { target: { value: "old hit" } });
    expect(mockSearchSessions).not.toHaveBeenCalled();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(250);
    });
    expect(mockSearchSessions).toHaveBeenCalledWith("bank-1", "old hit", {
      sessionIds: ["sess-1"],
      limit: 25,
    });

    const hitBtn = screen.getByRole("button", { name: /old.*hit.*text/ });
    await act(async () => {
      fireEvent.click(hitBtn);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(mockGetSessionTurns).toHaveBeenLastCalledWith("bank-1", "sess-1", {
      fromSeq: 1,
      toSeq: 100,
      limit: 100,
    });
    fireEvent.change(input, { target: { value: "" } });
    expect(screen.queryByRole("button", { name: /old.*hit.*text/ })).toBeNull();
  });

  it("polls incrementally while active and stops when idle", async () => {
    vi.useFakeTimers();
    const nowIso = new Date().toISOString();
    mockGetSession
      .mockResolvedValueOnce(buildSession({ turn_count: 1, last_event_at: nowIso }))
      .mockResolvedValueOnce(buildSession({ turn_count: 2, last_event_at: nowIso }))
      .mockRejectedValueOnce(new Error("transient poll error"));
    mockGetSessionTurns
      .mockResolvedValueOnce({ items: [buildUserTurn(1, "first")], more: false })
      .mockResolvedValueOnce({ items: [buildAssistantTurn(2, "second")], more: false });

    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(mockGetSessionTurns).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(mockGetSessionTurns).toHaveBeenLastCalledWith("bank-1", "sess-1", {
      fromSeq: 2,
      toSeq: 2,
      limit: 1,
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(screen.getByText("pollError:transient poll error")).toBeTruthy();
  });

  it("updates session flags, displays save cadence and metadata, and reports flag errors", async () => {
    const initial = buildSession({
      saved_turn_count: 4,
      unsaved_turn_count: 2,
      save_every_turns: 5,
      turns_since_save: 3,
      metadata: { branch: "main", nested: { count: 2 } },
    });
    mockGetSession.mockResolvedValue(initial);
    mockUpdateSession
      .mockResolvedValueOnce({
        ...initial,
        settings: { ...initial.settings, drop_saved_turns: true },
      })
      .mockRejectedValueOnce(new Error("permission denied"));

    render(<SessionDetail sessionId="sess-1" focusSeq={null} onBack={vi.fn()} />);
    await screen.findByText("sess-1");

    fireEvent.click(screen.getByRole("tab", { name: /tabSettings/ }));
    expect(screen.getByText(/savedTurns:4,2/)).toBeTruthy();
    expect(screen.getByText(/nextSave:2/)).toBeTruthy();
    expect(screen.getByText("branch")).toBeTruthy();
    expect(screen.getByText("main")).toBeTruthy();
    expect(screen.getByText('{"count":2}')).toBeTruthy();

    const dropSwitch = screen.getByRole("switch", { name: "flag.dropSavedTurns.label" });
    fireEvent.click(dropSwitch);
    await waitFor(() => {
      expect(mockUpdateSession).toHaveBeenCalledWith("bank-1", "sess-1", {
        drop_saved_turns: true,
      });
    });

    const indexSwitch = screen.getByRole("switch", { name: "flag.indexToolOutput.label" });
    fireEvent.click(indexSwitch);
    expect(await screen.findByText("flagsError:permission denied")).toBeTruthy();
  });

  it("shows empty metadata state and skips polling when session is idle", async () => {
    vi.useFakeTimers();
    mockGetSession.mockResolvedValue(
      buildSession({ last_event_at: "2020-01-01T00:00:00Z", metadata: {} })
    );
    render(<SessionDetail sessionId="sess-idle" focusSeq={null} onBack={vi.fn()} />);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(15000);
    });
    expect(mockGetSession).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("tab", { name: /tabSettings/ }));
    expect(screen.getByText("metadataEmpty")).toBeTruthy();
  });
});
