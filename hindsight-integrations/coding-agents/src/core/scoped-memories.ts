// Updated 2026-12-28 16:25 UTC by Codex Astra (LIN-656).
import { branchConflicts } from "./scope-references";

// Use the source facts of an observation, never its recency or wording, to
// establish the scope. A missing project or an unknown kind cannot grant access.
export type RecallScope = {
  project: string;
  repository: string;
  issue?: string;
  pull_request?: string;
  asOf?: string;
};

type Metadata = Record<string, string>;

export interface MemoryFact {
  id?: string;
  type?: string;
  text?: string;
  document_id?: string | null;
  metadata?: Metadata | null;
  tags?: string[] | null;
  proof_count?: number | null;
  source_fact_ids?: string[] | null;
}

export interface RecallData {
  results?: MemoryFact[];
  source_facts?: Record<string, MemoryFact> | null;
  source_facts_truncated?: boolean;
}

const locationFields = ["project", "repository", "issue", "pull_request"] as const;
const fields = [
  ...locationFields,
  "decision_kind",
  "decision_id",
  "valid_from",
  "valid_until",
  "supersedes",
];

function identifier(value: unknown): value is string {
  return typeof value === "string" && /^[\w./:#-]{1,256}$/.test(value);
}

function validDay(value: string) {
  const day = new Date(value);
  return Number.isFinite(day.getTime()) && day.toISOString().slice(0, 10) === value;
}

// The effective date is explicit. Mention time, upload time and rank all
// change on reindexing and cannot establish when a decision took effect.
function instant(value: string) {
  const parts =
    /^(\d{4}-\d\d-\d\d)(?:T(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d))?$/.exec(
      value
    );
  if (!parts || !validDay(parts[1])) return NaN;
  return Date.parse(value);
}

type Declaration = { meta: Metadata; scope: RecallScope };

function matchesTag(tag: string, { meta, scope }: Declaration) {
  const name = tag.split(":")[0];
  if (name === "branch") return !branchConflicts(tag.slice(7), scope);
  const key = name === "repo" ? "repository" : name === "pr" ? "pull_request" : name;
  if (!fields.includes(key)) return true;
  return meta[key] !== undefined && tag === name + ":" + meta[key];
}

function agrees(fact: MemoryFact, declaration: Declaration) {
  const { meta, scope } = declaration;
  const declared = fact.metadata ?? {};
  if (declared.branch && branchConflicts(declared.branch, scope)) return false;
  if (fields.some((key) => key in declared && declared[key] !== meta[key])) return false;
  return (fact.tags ?? []).every((tag) => matchesTag(tag, declaration));
}

function completeSources(fact: MemoryFact, ids: string[]) {
  if (!ids.length || !ids.every(identifier)) return false;
  if (new Set(ids).size !== ids.length) return false;
  return (fact.proof_count ?? ids.length) === ids.length;
}

function direct(fact: MemoryFact) {
  return fact.type === "world" || fact.type === "experience";
}

function directSource(id: string, data: RecallData) {
  const source = data.source_facts?.[id];
  if (source?.id === id && direct(source)) return source;
}

function evidence(fact: MemoryFact, data: RecallData) {
  if (direct(fact)) return [fact];
  if (fact.type !== "observation") return [];
  // The token budget truncates the shared map, not the ID list on each observation.
  const ids = fact.source_fact_ids ?? [];
  if (!completeSources(fact, ids)) return [];
  const sources: MemoryFact[] = [];
  for (const id of ids) {
    const source = directSource(id, data);
    if (!source) return [];
    sources.push(source);
  }
  return sources;
}

function sameDeclaration(left: Metadata, right: Metadata) {
  return fields.every((field) => left[field] === right[field]);
}

function confirms(source: MemoryFact, declaration: Declaration) {
  if (!identifier(source.id) || !source.metadata) return false;
  return agrees(source, declaration) && sameDeclaration(source.metadata, declaration.meta);
}

function reference(s: MemoryFact) {
  return identifier(s.document_id) ? s.document_id + "#" + s.id : s.id;
}

function provenance(fact: MemoryFact, data: RecallData, scope: RecallScope) {
  const sources = evidence(fact, data);
  const meta = sources[0]?.metadata;
  if (!meta || !applies(meta, scope)) return;
  const declaration = { meta, scope };
  if (!agrees(fact, declaration)) return;
  if (!sources.every((s) => confirms(s, declaration))) return;
  return { meta, refs: sources.map(reference), sources };
}

function applicableKind(meta: Metadata) {
  if (meta.decision_kind === "rule") return true;
  if (!meta.issue && !meta.pull_request) return false;
  if (meta.decision_kind === "state") return Boolean(meta.valid_until);
  return meta.decision_kind === "decision";
}

function validIds({ decision_id, supersedes }: Metadata) {
  return identifier(decision_id) && (supersedes === undefined || identifier(supersedes));
}

function applies(meta: Metadata, scope: RecallScope) {
  if (meta.project !== scope.project || meta.repository !== scope.repository) return false;
  if (meta.issue !== undefined && meta.issue !== scope.issue) return false;
  if (meta.pull_request !== undefined && meta.pull_request !== scope.pull_request) return false;
  return applicableKind(meta) && validIds(meta);
}

function key(meta: Metadata, id: string) {
  return JSON.stringify([...locationFields.map((f) => meta[f]), id]);
}

function validity(meta: Metadata, at: number) {
  const start = instant(meta.valid_from);
  const end = meta.valid_until === undefined ? Infinity : instant(meta.valid_until);
  if (start <= at && start < end) return { start, end };
}

function candidate(fact: MemoryFact, data: RecallData, scope: RecallScope, at: number) {
  if (!fact.text?.trim()) return;
  const source = provenance(fact, data, scope);
  if (!source) return;
  const { meta } = source;
  const period = validity(meta, at);
  if (!period) return;
  return {
    key: key(meta, meta.decision_id),
    replaces: meta.supersedes && key(meta, meta.supersedes),
    fact,
    text: fact.text,
    ...source,
    ...period,
  };
}

type Candidate = NonNullable<ReturnType<typeof candidate>>;

function description(meta: Metadata) {
  return [
    meta.project,
    meta.repository,
    meta.issue,
    meta.pull_request && "PR #" + meta.pull_request,
    meta.decision_kind + " " + meta.decision_id,
    "from " + meta.valid_from,
    meta.valid_until && "until " + meta.valid_until,
    meta.supersedes && "supersedes " + meta.supersedes,
  ].filter(Boolean);
}

function label(item: Candidate, scope: RecallScope) {
  const date = scope.asOf ? "history as of " + scope.asOf : "current";
  const origin = [date, ...description(item.meta), "sources " + item.refs.join(", ")];
  const text = item.text.replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  return "[" + origin.join(" | ") + "] " + text;
}

function sameClaim(a: Candidate, b: Candidate) {
  return a.text === b.text && sameDeclaration(a.meta, b.meta);
}

function validTask({ issue, pull_request }: RecallScope) {
  if (issue !== undefined && !/^[A-Z][A-Z0-9]*-[1-9]\d*$/.test(issue)) return false;
  return pull_request === undefined || /^[1-9]\d*$/.test(pull_request);
}

function validRepository(repository: string) {
  if (/^[\w.-]+(?:\/[\w.-]+)+$/.test(repository)) return true;
  const port = /^[\w.-]+:([1-9]\d{0,4})(?:\/[\w.-]+){2,}$/.exec(repository);
  return port !== null && Number(port[1]) <= 65535;
}

export function validScope(scope: RecallScope, now = Date.now()) {
  if (!identifier(scope.project) || scope.project === "unknown") return false;
  if (!validRepository(scope.repository)) return false;
  if (scope.asOf !== undefined && !(instant(scope.asOf) <= now)) return false;
  return validTask(scope);
}

function sourceKey(fact: MemoryFact) {
  return JSON.stringify([fact.id, fact.text, ...fields.map((key) => fact.metadata?.[key])]);
}

// A mixed response may include a verified observation and the very facts
// it summarizes. Only collapse an exact source, never an unrelated claim.
function combined(data: RecallData, scope: RecallScope, at: number) {
  const claims: Candidate[] = [];
  const represented = new Set<string>();
  for (const fact of data.results ?? []) {
    const item = candidate(fact, data, scope, at);
    if (!item) continue;
    claims.push(item);
    if (direct(fact)) continue;
    for (const source of item.sources) represented.add(sourceKey(source));
  }
  return claims.filter((item) => !direct(item.fact) || !represented.has(sourceKey(item.fact)));
}

// An unsafe summary can cite a verified replacement alongside an unrelated
// source. Respect that replacement without injecting either unranked fact.
function superseded(data: RecallData, scope: RecallScope, at: number) {
  const hidden = new Set<string>();
  const ids = (data.results ?? [])
    .filter((fact) => fact.type === "observation")
    .flatMap((fact) => fact.source_fact_ids ?? []);
  for (const id of new Set(ids)) {
    const source = directSource(id, data);
    if (!source?.metadata?.supersedes) continue;
    const item = candidate(source, data, scope, at);
    if (item?.replaces) hidden.add(item.replaces);
  }
  return hidden;
}

function candidates(data: RecallData, scope: RecallScope, at: number) {
  const entries = new Map<string, Candidate>();
  const hidden = superseded(data, scope, at);
  for (const item of combined(data, scope, at)) {
    const first = entries.get(item.key);
    if (!first) entries.set(item.key, item);
    else if (!sameClaim(first, item)) hidden.add(item.key);
    if (item.replaces) hidden.add(item.replaces);
  }
  return [...entries.values()].filter((item) => !hidden.has(item.key));
}

// Preserve the server's ranking only after resolving the entire result set.
export type DeliveryWindow = { from: number; until: number };

// A delayed answer can expire or acquire a successor before the first
// tool runs. Do not persist raw sources or request a second recall.
export function deliveryWindow(data: RecallData, scope: RecallScope, now: number): DeliveryWindow {
  let until = Number.MAX_SAFE_INTEGER;
  if (scope.asOf) return { from: now, until };
  const sources = Object.values(data.source_facts ?? {});
  for (const { metadata } of [...(data.results ?? []), ...sources]) {
    if (!metadata || !applies(metadata, scope)) continue;
    until = nextBoundary(metadata, now, until);
  }
  return { from: now, until };
}

function nextBoundary(meta: Metadata, now: number, until: number) {
  for (const field of ["valid_from", "valid_until"]) {
    const boundary = instant(meta[field]);
    if (boundary > now) until = Math.min(until, boundary);
  }
  return until;
}

// A replacement's own expiry never revives the decision it retired.
export function scopedMemories(data: RecallData, scope: RecallScope, now = Date.now()): string[] {
  if (!validScope(scope, now)) return [];
  const at = scope.asOf === undefined ? now : instant(scope.asOf);
  return candidates(data, scope, at)
    .filter((item) => item.end > at)
    .map((item) => label(item, scope));
}
