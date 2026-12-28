// Updated 2026-12-27 12:09 UTC by Codex Astra (LIN-656).
import { expect, it } from "vitest";
import { isHostNotice } from "./host-notice";

const one =
  'Delegated task finished. Read the result with task_status {"taskId":"node:delegated-task:command%3Asample"}';
const many =
  'Delegated tasks finished. Call task_status once per taskId in ["node:delegated-task:a","node:delegated-task:b"]';
const message =
  'Read the message with t3_thread_read {"threadId":"example","itemId":"message:2","maxCharsPerItem":20000}';
const header =
  '[T3 Code: the agent in T3 thread "example" on linked environment "test" sent this message, not the user.]';
const forwarded = header + "\n\n" + message;
const update =
  "Update on pull request #12 (https://github.com/example/repo/pull/12), which T3 Code is watching for you:\nChecks passed.\n\nCall unwatch_pull_request first so the thread returns to their inbox.";
const closed =
  "Pull request #12 (https://github.com/example/repo/pull/12) was closed without merging, so T3 Code stopped watching it.\n\nKeep the thread if that turn also leaves something open.";

it.each([
  header,
  header.replace(' on linked environment "test"', ""),
  "[T3 Code: this message came through T3 Code's tools, not from the user typing in this chat.]",
  '[T3 Code: scheduled task "test" sent this prompt, not the user typing in this chat.]',
])("recognizes a direct delivery with no thread reference (%#)", (note) => {
  const notice = note + "\n\nAct as the review sub-agent for this task.\n\nUse local files.";
  expect(isHostNotice(notice)).toBe(true);
  expect(isHostNotice("Quem enviou isto?\n\n" + notice)).toBe(false);
  expect(isHostNotice(notice, { createdBy: "user" })).toBe(false);
});

it.each([
  one,
  many,
  forwarded,
  forwarded.replace(' on linked environment "test"', ""),
  update,
  closed,
])("distinguishes a complete host notification from a question quoting it (%#)", (notice) => {
  expect(isHostNotice(notice)).toBe(true);
  expect(isHostNotice(notice, { createdBy: "user" })).toBe(false);
  expect(isHostNotice("Pode explicar?\n" + notice)).toBe(false);
  expect(isHostNotice(notice + "\n\nO que faço agora?")).toBe(false);
});

it.each([
  { source: "poll_event" },
  { type: "notification", source: { kind: "delegated_task" } },
  { notification: { source: { kind: "monitor" } } },
])("prefers structured notification metadata (%#)", (event) => {
  expect(isHostNotice("entrega concluída", event)).toBe(true);
});

it.each([
  "[T3 Code: the user attached 2 files]",
  "Delegated task finished. Read the result with task_status no painel?",
  many.replace("node:delegated-task:a", "human"),
  one.replace("taskId", "anotherField"),
  message,
  header,
  "Como devo delegar esta tarefa?",
])("keeps the human prompt (%#)", (prompt) => {
  expect(isHostNotice(prompt)).toBe(false);
});
