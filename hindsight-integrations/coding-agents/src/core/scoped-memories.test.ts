// Updated 2026-12-28 16:24 UTC by Codex Astra (LIN-656).
import { describe, expect, it } from "vitest";
import {
  scopedMemories,
  validScope,
  type MemoryFact,
  type RecallData,
  type RecallScope,
} from "./scoped-memories";

const now = Date.parse("2026-12-27T10:00:00Z");
const scope = { project: "hub", repository: "example/ai-hub", issue: "LIN-494" };
const policy = { ...scope, decision_kind: "decision", decision_id: "A", valid_from: "2026-12-11" };

function fact(id: string, text: string, metadata: Record<string, string>): MemoryFact {
  return { id, type: "experience", text, metadata, document_id: "chat:" + id };
}
const source = fact("first", "Procedimento de delegação de 11/12", policy);
const old: MemoryFact = {
  id: "untagged",
  type: "observation",
  text: "Usar o procedimento Goldfish nesta tarefa.",
  source_fact_ids: ["first"],
  proof_count: 1,
};
const replacement = fact("new", "Delegar usando o procedimento vigente.", {
  ...policy,
  decision_id: "B",
  supersedes: "A",
  valid_from: "2026-12-20",
});
const rule = fact("evergreen", "Preservar a revisão independente.", {
  project: scope.project,
  repository: scope.repository,
  decision_id: "review",
  decision_kind: "rule",
  valid_from: "2020-01-01",
});
function answer(
  results: MemoryFact[],
  filter: RecallScope = scope,
  extras: Partial<RecallData> = {}
) {
  const data = { results, source_facts: { first: source }, ...extras };
  return scopedMemories(data, filter, now).join("\n");
}

it.each([
  ["forge:1/team/project", true],
  ["forge:65535/team/sub/project", true],
  ["forge:65536/team/project", false],
  ["forge:0/team/project", false],
  ["forge:/team/project", false],
  ["forge:abc/team/project", false],
  ["forge:84a/team/project", false],
  ["forge:8443/project", false],
  ["forge/team:8443/project", false],
  ["forge/team/project:8443", false],
] as const)("validates the repository port in %s", (repository, allowed) => {
  expect(validScope({ ...scope, repository })).toBe(allowed);
});

describe("Como devo delegar nesta tarefa?", () => {
  it.each(["fix/LIN-594", "chore/lin-594-docs", "team/OPS-476", "fix/LIN-494-LIN-594"])(
    "blocks a branch that contradicts the declared issue on %s",
    (branch) => {
      const conflict = fact("first", "Procedimento de outro projeto", { ...policy, branch });
      expect(answer([old], scope, { source_facts: { first: conflict } })).toBe("");
      expect(answer([conflict])).toBe("");
      expect(answer([{ ...old, metadata: { branch } }])).toBe("");
      expect(answer([{ ...old, tags: ["branch:" + branch] }])).toBe("");
    }
  );
  it.each([
    { branch: "fix/LIN-594-task", field: "pull_request", value: "7" },
    { branch: "fix/LIN-494-PR-8", field: "issue", value: "LIN-494" },
  ])(
    "checks $branch against the active issue and PR even when one declaration is absent",
    ({ branch, field, value }) => {
      const current = { ...scope, pull_request: "7" };
      const declaration = {
        [field]: value,
        project: scope.project,
        repository: scope.repository,
        decision_id: "A",
        decision_kind: "decision",
        valid_from: "2026-12-11",
      };
      const valid = fact("first", "Procedure", declaration);
      const bad = fact("first", "Wrong procedure", { ...declaration, branch });
      const here = { source_facts: { first: valid } };
      expect(answer([valid], current)).toContain("Procedure");
      expect(answer([bad], current)).toBe("");
      expect(answer([old], current, { source_facts: { first: bad } })).toBe("");
      expect(
        answer([old], current, {
          source_facts: { first: { ...valid, tags: ["branch:" + branch] } },
        })
      ).toBe("");
      expect(answer([{ ...old, metadata: { branch } }], current, here)).toBe("");
      expect(answer([{ ...old, tags: ["branch:" + branch] }], current, here)).toBe("");
    }
  );
  it("accepts a consistent branch and rejects a contradictory PR on a source", () => {
    const pull = { ...scope, pull_request: "7" };
    const tagged = (branch: string) => fact("doc", "Rule", { ...policy, ...pull, branch });
    expect(answer([tagged("fix/LIN-494-PR-7")], pull)).toContain("Rule");
    expect(answer([tagged("fix/LIN-494-PR-8")], pull)).toBe("");
    expect(answer([tagged("refs/merge-requests/8/head")], pull)).toBe("");
    expect(answer([tagged("refs/merge-requests/7/head")], pull)).toContain("Rule");
    expect(answer([tagged("fix/MR-7")], pull)).toContain("Rule");
    expect(answer([tagged("release/node-22")], pull)).toContain("Rule");
  });
  it("uses the untagged observation only in its source issue", () => {
    const here = answer([old]);
    expect(here).toContain("Goldfish");
    expect(here).toContain("chat:first#first");
    expect(here).toContain("LIN-494");
    expect(here).toContain("2026-12-11");
    expect(answer([old], { ...scope, issue: "LIN-594" })).toBe("");
    expect(answer([old], { ...scope, repository: "example/other" })).toBe("");
    expect(answer([old], { ...scope, project: "other" })).toBe("");
  });
  it.each([true, false])("resolves all sources before ranking (new first %s)", (reverse) => {
    const list = [old, rule, replacement];
    if (reverse) list.reverse();
    const current = answer(list);
    expect(current).toContain("vigente");
    expect(current).not.toContain("Goldfish");
    expect(current).toContain("revisão independente");
    const before = { ...scope, asOf: "2026-12-19T23:59:59Z" };
    const historical = answer(list, before);
    expect(historical).toContain("Goldfish");
    expect(historical).toContain("history as of 2026-12-19");
    expect(historical).not.toContain("vigente");
    expect(historical).toContain("revisão independente");
  });
  const otherScopes: Record<string, string>[] = [
    { issue: "LIN-594" },
    { repository: "example/other" },
    { pull_request: "7" },
  ];
  it.each(otherScopes)("cannot supersede a decision in another scope (%#)", (other) => {
    const unrelated = { ...replacement, metadata: { ...replacement.metadata, ...other } };
    expect(answer([unrelated, old])).toContain("Goldfish");
  });
  it("applies a PR-specific decision only in that PR", () => {
    const pull = { ...replacement, metadata: { ...replacement.metadata, pull_request: "7" } };
    expect(answer([pull])).toBe("");
    const right = { ...scope, pull_request: "7" };
    expect(answer([pull], right)).toContain("PR #7");
  });
  it("omits unverified, contradictory and truncated evidence", () => {
    const conflict = fact("second", "Outro contexto", { ...policy, issue: "LIN-594" });
    const combined = { ...old, source_fact_ids: ["first", "second"], proof_count: 2 };
    expect(answer([combined], scope, { source_facts: { first: source, second: conflict } })).toBe(
      ""
    );
    expect(answer([old], scope, { source_facts_truncated: true, source_facts: {} })).toBe("");
    expect(answer([old], scope, { source_facts: {} })).toBe("");
    expect(answer([{ ...old, metadata: { issue: "LIN-594" } }])).toBe("");
    expect(answer([{ ...old, tags: ["issue:LIN-594"] }])).toBe("");
    expect(answer([{ ...old, proof_count: 2 }])).toBe("");
    expect(answer([{ ...old, source_fact_ids: ["first", "first"], proof_count: 2 }])).toBe("");
  });
  it("keeps a fully cited replacement when the evidence for another observation is missing", () => {
    const current = {
      ...old,
      id: "current",
      text: "Procedimento novo.",
      source_fact_ids: ["new"],
    };
    const other = { ...old, id: "other", source_fact_ids: ["lost"] };
    const answerNow = answer([source, current, other], scope, {
      source_facts_truncated: true,
      source_facts: { new: replacement },
    });
    expect(answerNow).toContain("Procedimento novo.");
    expect(answerNow).not.toContain(source.text);
    expect(answerNow).not.toContain("Goldfish");
  });
  it("does not revive a decision whose replacement only occurs in a mixed observation", () => {
    const other = fact("other", "Política em outra tarefa", { ...policy, issue: "OPS-123" });
    const mixed = {
      ...old,
      id: "combined",
      text: "Instruções conflitantes.",
      source_fact_ids: ["new", "other"],
      proof_count: 2,
    };
    const extras = { source_facts: { first: source, new: replacement, other } };
    expect(answer([old, mixed, rule], scope, extras)).toBe(answer([rule]));
    expect(answer([old, mixed, replacement], scope, extras)).toBe(answer([replacement]));
    const history = { ...scope, asOf: "2026-12-19" };
    expect(answer([old, mixed], history, extras)).toBe(answer([old], history));
    expect(answer([old], scope, extras)).toBe(answer([old]));
  });

  it("does not transfer a replacement to a different issue through the source map", () => {
    const other = { ...replacement, metadata: { ...replacement.metadata, issue: "OPS-123" } };
    const mixed = { ...old, id: "combined", source_fact_ids: ["new", "first"], proof_count: 2 };
    const extras = { source_facts: { first: source, new: other } };
    expect(answer([old, mixed], scope, extras)).toBe(answer([old]));
  });
  it("keeps a rule and rejects out-of-window semantic matches", () => {
    const later = fact("future", "Ainda não", { ...policy, valid_from: "2027-01-01" });
    const state = fact("temp", "Expirado", {
      ...policy,
      decision_kind: "state",
      valid_until: "2026-12-27T10:00:00Z",
    });
    const noEnd = fact("open", "Sem prazo", { ...policy, decision_kind: "state" });
    const result = answer([later, state, noEnd, rule]);
    expect(result).toBe(answer([rule]));
  });
  it("does not resurrect an older decision when the replacement expires", () => {
    const expired = {
      ...replacement,
      metadata: { ...replacement.metadata, valid_until: "2026-12-21" },
    };
    expect(answer([old, expired])).toBe("");
  });
  it.each(["2026-02-30", "ontem", "2026-12-15T10:00:00", "2026-12-12T27:00:00Z"])(
    "rejects invalid dates (%s)",
    (valid_from) => {
      expect(answer([fact("bad", "Sem data confiável", { ...policy, valid_from })])).toBe("");
    }
  );
  it("rejects contradictory repository tags and invalid scope values", () => {
    expect(answer([{ ...old, tags: ["repo:example/other"] }])).toBe("");
    expect(answer([{ ...old, tags: ["pr:14"] }])).toBe("");
    expect(answer([{ ...old, tags: ["repo:example/ai-hub"] }])).toContain("Goldfish");
    expect(answer([old], { ...scope, issue: "LIN-0" })).toBe("");
    expect(answer([old], { ...scope, asOf: "2027-01-01" })).toBe("");
    expect(answer([old], { ...scope, asOf: "2020-02-31" })).toBe("");
  });
  it("recognizes its own source when the combined results include both representations", () => {
    for (const pair of [
      [source, old],
      [old, source],
    ]) {
      const text = answer(pair);
      expect(text).toContain("Goldfish");
      expect(text).not.toContain(source.text);
      expect(answer([...pair, replacement])).toBe(answer([replacement]));
    }
  });
  it("keeps conflicting statements out of the prompt", () => {
    expect(answer([old, { ...old, text: "Fazer o contrário." }])).toBe("");
  });
});
