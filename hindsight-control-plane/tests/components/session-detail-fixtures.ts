import type {
  SessionDetail as Session,
  SessionMomentRecord,
  SessionThoughtLog,
  SessionTurn,
} from "@/lib/api";

export function buildSession(overrides: Partial<Session> = {}): Session {
  return {
    session_id: "sess-1",
    document_id: "doc-1",
    settings: {
      document: true,
      thoughts: true,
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
    ...overrides,
  };
}

export function buildUserTurn(
  seq: number,
  content: string,
  at = "2026-12-19T00:01:00Z"
): SessionTurn {
  return { seq, id: `u-${seq}`, role: "user", at, content };
}

export function buildAssistantTurn(
  seq: number,
  content: string,
  options: { at?: string; toolCallId?: string; toolName?: string; toolArgs?: string } = {}
): SessionTurn {
  const toolCalls = options.toolName
    ? [
        {
          id: options.toolCallId ?? `tc-${seq}`,
          type: "function" as const,
          function: { name: options.toolName, arguments: options.toolArgs ?? "{}" },
        },
      ]
    : undefined;
  return {
    seq,
    id: `a-${seq}`,
    role: "assistant",
    at: options.at ?? "2026-12-19T00:01:10Z",
    content,
    tool_calls: toolCalls,
  };
}

export function buildThought(overrides: Partial<SessionThoughtLog> = {}): SessionThoughtLog {
  return {
    seq: 10,
    number: 1,
    text: "Remember to check cache invalidation",
    trigger: "work",
    moment: 'agent called Read: {"file_path": "src/cache.ts"}',
    turn_seq: 2,
    from_seq: 1,
    memory_ids: ["mem-1"],
    source: {
      document_id: "doc-src-1",
      quote: "Cache keys expire after deploy",
      mentioned_at: "2026-12-18T12:00:00Z",
    },
    created_at: "2026-12-19T00:01:15Z",
    delivered_at: "2026-12-19T00:01:20Z",
    feedback: { verdict: "used", reason: "Applied cache invalidation." },
    trace: {
      question: "Anything relevant?",
      context: "Editing cache logic",
      steps: [
        { kind: "round_query", ms: 120, detail: "cache invalidation -> 2 found" },
        { kind: "decision_prune", ms: 80, detail: "kept 1 of 2" },
        { kind: "custom_step", ms: 50, detail: "cache keys -> 3 found" },
      ],
      memories: [{ id: "mem-1", text: "Always purge cache after deploy" }],
      answer: "Remember to check cache invalidation",
      reflect_ms: 250,
    },
    ...overrides,
  };
}

export function buildMoment(overrides: Partial<SessionMomentRecord> = {}): SessionMomentRecord {
  return {
    at: "2026-12-19T00:01:15Z",
    seen_at: "2026-12-19T00:01:12Z",
    started_at: "2026-12-19T00:01:13Z",
    trigger: "work",
    moment: 'agent called Read: {"file_path": "src/cache.ts"}',
    outcome: "thought",
    ms: 350,
    thought_number: 1,
    turn_seq: 2,
    from_seq: 1,
    steps: 2,
    ...overrides,
  };
}
