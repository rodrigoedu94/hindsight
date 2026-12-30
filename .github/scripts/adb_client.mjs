import { randomUUID } from "node:crypto";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

function requireCheck(condition) {
  if (!condition) throw new Error("TypeScript SDK canary check failed");
}

async function checkDocument(sdk, client, { bank, document, content }) {
  const path = { bank_id: bank, document_id: document };
  const { data: row } = await sdk.getDocument({ client, path });
  requireCheck(
    row.id === document &&
    row.bank_id === bank &&
    row.original_text === content &&
    Number.isInteger(row.memory_unit_count) &&
    row.memory_unit_count > 0,
  );

  const { data: recalled } = await sdk.recallMemories({
    client,
    path: { bank_id: bank },
    body: { query: content, types: ["world", "experience"], budget: "mid" },
  });
  requireCheck(recalled.results.some((item) => item.document_id === document && item.text.includes(content)));
}

async function checkSession(sdk, client, bank, content) {
  const sessionId = `adb-typescript-${randomUUID()}`;
  const path = { bank_id: bank, session_id: sessionId };
  const message = { id: "canary-message", role: "user", content };
  const body = {
    session: { thoughts: false, document: false },
    messages: [message],
  };
  for (let attempt = 0; attempt < 2; attempt++) {
    const { data } = await sdk.appendSession({ client, path, body });
    requireCheck(Array.isArray(data.thoughts) && typeof data.checking === "boolean");
  }

  const { data: session } = await sdk.getSession({ client, path });
  requireCheck(session.session_id === sessionId && session.message_count === 1 && session.turn_count === 1);
  requireCheck(session.settings.document === false && session.settings.thoughts === false);
  await checkTurns(sdk, client, path, message);
}

async function checkTurns(sdk, client, path, message) {
  const { data: turns } = await sdk.listSessionTurns({ client, path, query: { from_seq: 1, limit: 2 } });
  requireCheck(turns.items.length === 1 && turns.more === false);
  const [turn] = turns.items;
  requireCheck(
    turn.seq === 1 && turn.id === message.id && turn.role === message.role && turn.content === message.content,
  );
}

try {
  const [baseUrl, bank, document, content] = process.argv.slice(2);
  // The launcher sets cwd to the candidate, even when this script lives in the harness.
  const source = pathToFileURL(resolve("hindsight-clients/typescript/dist/index.mjs"));
  const { createClient, createConfig, sdk } = await import(source);
  const client = createClient(createConfig({ baseUrl, redirect: "error", throwOnError: true }));
  await checkDocument(sdk, client, { bank, document, content });
  await checkSession(sdk, client, bank, content);
} catch {
  process.exitCode = 1;
}
