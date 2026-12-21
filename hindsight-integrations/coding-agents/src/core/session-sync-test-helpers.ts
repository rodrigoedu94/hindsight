import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { vi } from "vitest";
import { claudeEventsOf, type AppendResult, type SessionAppend } from "./session-events";
import type { SessionClient } from "./session-sync";

export interface PromptSpec {
  uuid: string;
  text: string;
}

export interface EditSpec {
  uuid: string;
  id: string;
  name?: string;
}

export const line = (record: unknown): string => `${JSON.stringify(record)}\n`;

export const promptLine = ({ uuid, text }: PromptSpec): string =>
  line({
    type: "user",
    uuid,
    timestamp: "2026-10-19T10:00:00Z",
    message: { role: "user", content: text },
  });

export const editLine = ({ uuid, id, name = "Edit" }: EditSpec): string =>
  line({
    type: "assistant",
    uuid: `${uuid}a`,
    message: {
      content: [
        {
          type: "tool_use",
          id,
          name,
          input: { file_path: "units.py", new_string: "x".repeat(5000) },
        },
      ],
    },
  }) +
  line({
    type: "user",
    uuid: `${uuid}b`,
    message: { content: [{ type: "tool_result", tool_use_id: id, content: "ok" }] },
  });

export const replyLine = ({ uuid, text }: PromptSpec): string =>
  line({
    type: "assistant",
    uuid,
    message: { role: "assistant", content: [{ type: "text", text }] },
  });

export interface SessionFixture {
  transcript: string;
  dir: string;
}

export function createSessionFixture(): SessionFixture {
  const root = mkdtempSync(join(tmpdir(), "session-sync-"));
  const transcript = join(root, "t.jsonl");
  writeFileSync(transcript, "");
  return { transcript, dir: join(root, "state") };
}

/** A sessions server: records each append, answers with the notes it is given. */
export function createMockServer(notes: AppendResult[] = []) {
  const appends: SessionAppend[] = [];
  const client: SessionClient = {
    appendSession: vi.fn(async (_id: string, body) => {
      appends.push(body);
      return notes.shift() ?? { supported: true, thoughts: [] };
    }),
  };
  return { client, appends };
}

export const baseSyncArgs = (fixture: SessionFixture, client: SessionClient) => ({
  harness: "claude-code",
  sessionId: "s1",
  transcriptPath: fixture.transcript,
  cwd: fixture.dir,
  dir: fixture.dir,
  client,
  eventsOf: claudeEventsOf,
  options: () => ({ thoughts: true }),
  files: () => [{ path: "units.py", added: 1, removed: 0 }],
});
