// Updated 2026-12-28 16:27 UTC by Codex Astra (LIN-656).
import { existsSync } from "node:fs";
import { join } from "node:path";
import type { RecallScope } from "./scoped-memories";

// A complete advisory ID is not the issue key that happens to prefix it.
// Keep explicit ticket labels and Linear links on the unmodified text.
const advisory = /\b(?:CVE-\d{4}-\d{4,}|GHSA-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4})\b/gi;

// Microsoft release slugs like csharp-12 are not tracker keys.
const languageRelease =
  /(\b(?:learn|docs)\.microsoft\.com\/(?:[a-z-]+\/)?dotnet\/([cf]sharp)\/(?:[\w.-]+\/)*)\2-\d+\b/gi;

// A prompt can contradict the checkout, never grant it an issue or PR.
const technicalLabel = /^(?:utf-(?:8|16|32)|sha-(?:1|224|256|384|512)|(?:node|pr|mr)-\d+)$/i;

type RequestText = { text: string; directory?: string; branch?: string };

type ForgePath = { host: string; path: string };

function repositoryPath({ host, path }: ForgePath) {
  // GitLab separates the namespace from UI routes with /-/. A subgroup
  // can have the same name as a repository in another namespace.
  if (/^gitlab\./i.test(host)) return path.split("/-/")[0];
  return path.split("/", 2).join("/");
}

function remoteReferences({ text }: RequestText) {
  const urls =
    /(?:\b(?:https?|git|ssh):\/\/(?:[\w.-]+@)?|\bgit@|\b(?=(?:github\.com|gitlab\.com|bitbucket\.org|codeberg\.org)\/))([\w.-]+(?::\d+)?)[/:]([\w.-]+(?:\/[\w.-]+)+)\b/gi;
  const refs: string[] = [];
  const unqualified = text.replace(urls, (address, host: string, path: string, index: number) => {
    const prefix = text.slice(Math.max(0, index - 96), index);
    const url = { host: host.toLowerCase(), path, prefix, address };
    if (
      /^(?:api\.)?github\.com$/.test(url.host) &&
      /^advisories\/GHSA-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}$/i.test(path)
    )
      return address;
    if (!isForge(url)) return address;
    refs.push(url.host + "/" + repositoryPath(url));
    // Do not parse a port as the start of a second, relative repository.
    return host.includes(":") ? " " : address;
  });
  return { refs, unqualified };
}

function isForge({ host, path, prefix, address }: ForgePath & { prefix: string; address: string }) {
  if (/^(?:git@|git:|ssh:)/i.test(address)) return true;
  if (/\/(?:pulls?|issues|merge_requests|pull-requests)\/\d+\b/i.test(path)) return true;
  if (/^(?:git(?:hub|lab|ea)?\.|bitbucket\.|codeberg\.)/i.test(host)) return true;
  return (
    path.endsWith(".git") ||
    /\b(?:repo|repository|reposit[oó]rio|project|projeto)\s*[:=]?\s*[(<[]?\s*$/i.test(prefix)
  );
}

// Only infer a repository from prose when it isn't an actual local path.
// Explicit forge URLs, owner/repo#PR and named repositories always win.
function localPath(directory: string | undefined, pair: string) {
  if (!directory || pair.split("/").some((part) => part === "..")) return false;
  return existsSync(join(directory, pair));
}

function endpointHost(scope: RecallScope, endpoint?: string) {
  if (!endpoint) return checkoutHost(scope);
  return endpoint.toLowerCase() === "api.github.com" ? "github.com" : endpoint.split("/")[0];
}

// Only a literal checkout and target are usable as evidence. Do not
// evaluate shell expressions, other working directories, or pipelines.
type PromptCommand = { tool: string; command: string };

function otherRemote({ command }: PromptCommand) {
  const refs = command.matchAll(
    /(?<![\w.-])((?:[\w.-]+\/)+)(?:pulls?|pr|merge[-_]requests)\/\d+\b/gi
  );
  for (const [, prefix] of refs) {
    if (!/^(?:refs\/(?:heads\/)?|(?:refs\/)?(?:remotes\/)?origin\/)$/.test(prefix)) return true;
  }
  return false;
}

function gitRefConflict(entry: PromptCommand) {
  const { command } = entry;
  if (!/\b(?:refs\/)?(?:pulls?|pr|merge[-_]requests)\/\d+/i.test(command)) return false;
  const words = command.replace(/["']/g, "").trim().split(/\s+/);
  const operation = words.shift();
  if (!operation || operation.startsWith("-")) return true;
  if (otherRemote(entry)) return true;
  if (!["fetch", "pull", "ls-remote"].includes(operation)) return false;
  const args = words.join(" ").replace(/(?:^|\s)--depth(?:\s+|=)\d+\b/g, " ");
  return !/^(?:(?:--prune|-p|-q|--quiet|--no-tags|--tags|--)\s+)*origin\s+/.test(args.trim());
}

function restResource(command: string) {
  const args = command
    .replace(/["']/g, "")
    .trim()
    .replace(/(?:^|\s)(?:--(?:hostname|method)|-X)(?:\s+|=)\S+/g, " ")
    .replace(/(?:^|\s)--?(?:paginate|silent|include|verbose|i)\b/g, " ");
  const endpoint = args.trim().split(/\s+/)[0].split("?")[0];
  if (endpoint.includes("..") || endpoint.includes("%")) return false;
  return /^(?:https?:\/\/(?:api\.github\.com|[\w.-]+\/api\/v3))?\/?repos\/(?:[\w.-]+|\{owner\})\/(?:[\w.-]+|\{repo\})(?:\/(?:issues|pulls)(?:\/\d+(?:\/[\w/-]*)?)?)?\/?$/i.test(
    endpoint
  );
}

function opaqueCommand(entry: PromptCommand) {
  if (entry.tool === "git") return gitRefConflict(entry);
  const api = entry.command.match(/^(?:--repo[=\s]+\S+\s+|-R\s*\S+\s+)?api\b(.*)/i);
  if (api) return !restResource(api[1]);
  return !/^(?:(?:--repo[=\s]+|-R\s*|--hostname[=\s]+)\S+\s+)*(?:pr|issue|mr)\s+[\w-]+/i.test(
    entry.command
  );
}

function commandText(text: string) {
  const tokens = text.matchAll(/"(?:\\.|[^"\\])*"|'[^']*'|([\n;&|])/g);
  for (const match of tokens) if (match[1]) return text.slice(0, match.index);
  return text;
}

// In "document glab in PR 7", glab names the tool. An option, a
// subcommand or a standalone invocation still needs a literal target.
function proseMention(prefix: string, command: string) {
  if (!/\p{L}\s+$/u.test(prefix)) return false;
  return /^(?:(?:no|na|em|on|in|para|for|with)\s+|(?:examples?|docs?|usage|documentation|exemplos?|documenta[cç][aã]o)\b)/i.test(
    command
  );
}

function commandParts({ text }: RequestText) {
  const parts = text.split(/(?<![\w.-])(gh|glab|git)(?:\.exe)?\s+/i);
  const commands: PromptCommand[] = [];
  for (let i = 1; i < parts.length; i += 2) {
    const command = commandText(parts[i + 1]);
    if (!proseMention(parts[i - 1], command))
      commands.push({ tool: parts[i].toLowerCase(), command: command.trim() });
  }
  return commands;
}

// A code span can contain a complete command. A second command inside
// an argument (including a backtick substitution) has no literal target.
function markdownCommands({ text }: RequestText) {
  let inCommand = false;
  const tokens = /\x60([^\x60\n]+)\x60|(?<![\w.-])(gh|glab|git)(?:\.exe)?(?=\s)|[\n;&|]/gi;
  return text.replace(tokens, (raw: string, span?: string, tool?: string) => {
    if (span) return inCommand ? raw : span;
    inCommand = Boolean(tool);
    return raw;
  });
}

function unresolvedDestination(request: RequestText) {
  const simple = markdownCommands(request);
  const commands = commandParts({ text: simple });
  if (!commands.length) return false;
  const targeted = commands.some(
    ({ tool, command }) => tool !== "git" || /(?:pulls?|pr|merge[-_]requests)\/\d+/i.test(command)
  );
  if (!targeted) return false;
  if (/\bxargs\b|\$[\w({@#?!*-]|%\w+%|\x60[^\x60\n]+\x60|\||(?:^|\s)[<>]/i.test(simple))
    return true;
  if (/\bGIT_(?:DIR|WORK_TREE)=|\b(?:cd|pushd|Set-Location)\s+/i.test(simple)) return true;
  const repos = simple.matchAll(
    /(?:\b(?:GH_REPO|GITLAB_REPO)=|\s--repo[=\s]+|\s-R\s*=?\s*)([^\s;&|]+)/g
  );
  for (const [, repo] of repos) {
    if (!/^[\w.-]+\/[\w.-]+(?:\/[\w.-]+)?$/.test(repo.replace(/["']/g, ""))) return true;
  }
  return commands.some(opaqueCommand);
}

function checkoutHost({ repository }: RecallScope) {
  const parts = repository.toLowerCase().split("/");
  return parts.length > 2 ? parts[0] : "github.com";
}

// Parse REST endpoints like web URLs. Only gh's own checkout
// placeholders can be resolved without evaluating a command.
function resolveEndpoints(request: RequestText, scope: RecallScope) {
  const [owner, repo] = scope.repository.split("/").slice(-2);
  const prose = projectLiterals(request);
  if (!prose || unresolvedDestination(prose)) return;
  // Try the enterprise endpoint once per host, not again at every dotted suffix.
  const urls = prose.text.replace(
    /(?:\b(?:https?:\/\/)?(api\.github\.com|(?<!\w[.-]*)[\w.-]+(?::\d+)?\/api\/v3)\/|(?<![\w./-])\/?)repos\/(\{owner\}|[\w.-]+)\/(\{repo\}|[\w.-]+)(?=\/|[^\w.-]|$)/gi,
    (_, endpoint: string | undefined, org: string, name: string) => {
      const account = org === "{owner}" ? owner : org;
      const project = name === "{repo}" ? repo : name;
      const host = endpointHost(scope, endpoint);
      return "https://" + host + "/" + account + "/" + project;
    }
  );
  if (/\brepos\/(?:[^\s/]+\/)?\{|\bgithub\.com\/[\w.-]+\/[\w.-]+\/(?:issues|pulls)\/\{/i.test(urls))
    return;
  const endpoints = urls.replace(
    /\b(?:refs\/)?remotes\/origin\/(?=(?:pr|pulls?|merge[-_]requests)\/\d+\b)/g,
    "origin/"
  );
  const text = localProjects(promptText({ text: endpoints }), scope);
  if (text !== undefined) return { text, literals: prose.literals };
}

// Only inferred pairs can be technical terms. Explicit repository
// labels, links and owner/repo#number keep their literal meaning.
const technicalPair =
  /^(?:\d+\/\d+(?:\/\d+)?|ci\/cd|i\/o|a\/b|(?:tcp|udp|ip|ipv[46]|http|https|tls|ssl|ssh|quic|smtp|ftp|sftp)\/(?:tcp|udp|ip|ipv[46]|https?|tls|ssl|\d+(?:\.\d+)*)|src\/[\w.-]+)$/i;

// A slash in ordinary prose can join language constructs or denote
// a media type. Named repositories and short issue links bypass this test.
const syntaxPair =
  /^(?:async\/await|try\/(?:catch(?:\/finally)?|finally)|catch\/finally|if\/else|for\/(?:of|in|each)|switch\/case|lock\/unlock|read\/write|client\/server|(?:get|put|post|patch|delete|head|options)\/(?:get|put|post|patch|delete|head|options))$/i;
const mediaType =
  /^(?:application|audio|font|image|message|multipart|text|video)\/[a-z0-9][\w.+-]*$/i;

function ordinaryPair(pair: string) {
  return technicalPair.test(pair) || syntaxPair.test(pair) || mediaType.test(pair);
}

function repositoryReferences(request: RequestText, grouped: string[]) {
  const { directory } = request;
  const { refs, unqualified: text } = remoteReferences(request);
  const named = text.matchAll(
    /(?<!\b(?:deste|desse|neste|nesse|this|current)\s)\b(?:repo|repository|reposit[oó]rio|projeto|project|github|gitlab|gitea|bitbucket|codeberg)(?:\s*[:=]\s*|\s+)([\w.-]+(?:\/[\w.-]+)+)\b(?!-)/gi
  );
  const pairs = text.matchAll(
    /(?<![\w./\p{L}\p{M}-])([\w.-]+\/[\w.-]+)\b(?![\w\p{L}\p{M}-]|[./][\w.-])/giu
  );
  const short = text.matchAll(/(?<![\w./-])([\w.-]+(?:\/[\w.-]+)+\s*|[\w.-]+)(?:#\s*|!)\d+\b/g);
  const linked = text.matchAll(
    /(?<![\w./-])([\w.-]+(?:\/[\w.-]+)+?)\/(?:-\/)?(?:pulls?|issues|merge_requests|pull-requests)\/\d+\b/gi
  );
  const namespaces = text.matchAll(
    /\b(?:em|at|in|on|no|do|de|from)\s+((?!src\/)[\w.-]+(?:\/[\w.-]+){2,})\b/gi
  );
  const explicit = [...named, ...short, ...linked].map(([, repo]) => repo);
  const inferred = [
    ...grouped,
    ...Array.from([...pairs, ...namespaces], ([, repo]) => repo),
  ].filter((repo) => !ordinaryPair(repo) && !localPath(directory, repo));
  return [...refs, ...explicit, ...inferred].map((repo) =>
    repo
      .trim()
      .toLowerCase()
      .replace(/\/(?:-\/)?(?:pulls?|issues|merge_requests|pull-requests)\/\d+\b.*$/, "")
      .replace(/\.git$/, "")
  );
}

// Single quotes preserve dollar signs and backticks. In double quotes
// a command substitution runs before the CLI sees the argument.
function literalArgument(raw: string) {
  if (raw.endsWith("'")) return true;
  return !/\$\(|\x60/.test(raw.replace(/\\./g, ""));
}

// Recognize literal option values before looking for separators. Text
// inside e.g. a --comment can itself contain semicolons and commands.
function quotedArguments(text: string) {
  const tokens =
    /(?<![\w.-])(?:gh|glab)(?:\.exe)?\s+(?:(?:--repo[=\s]+|-R\s*)\S+\s+)?(api|(?:pr|mr|issue)\s+(?:(?:--repo[=\s]+|-R\s*)\S+\s+)?[\w-]+)|(?<!\S)(--?[\w-]+)(=|[ \t]+)(?:"(?:\\.|[^"\\])*"|'[^']*')|[\n;&|]/gi;
  let verb = "";
  let dynamic = false;
  const literal = text.replace(
    tokens,
    (raw: string, command?: string, flag?: string, separator?: string) => {
      if (!flag) {
        verb = command?.toLowerCase().split(/\s+/).at(-1) ?? "";
        return raw;
      }
      if (!verb) return raw;
      if (!literalArgument(raw)) dynamic = true;
      if (["-R", "--repo"].includes(flag)) return raw;
      return consumesValue(flag, verb) ? flag + separator + "value" : raw;
    }
  );
  if (!dynamic) return literal;
}

function requestProse({ text }: RequestText) {
  const joined = text
    .replace(/\x60[^\x60\r\n]+\x60(?=\r?\n)/g, "$& ")
    .replace(/(?:\\|\x60)\r?\n/g, "");
  return quotedArguments(joined)?.replace(
    /(\/(?:pulls?|issues|merge_requests|pull-requests)\/\d+\b(?:\/[\w./-]+)?)[?#](?:[^\s\x60"'()\[\]{}<>,;&|]|&[\w.%~-]+(?:\[[\w.-]*\])?=)+/gi,
    "$1"
  );
}

function bracketedRepos(text: string) {
  const slugs = text.matchAll(/[(\[<{"'“‘«]\s*([\w.-]+(?:\/[\w.-]+)+)\s*[)\]>}"'”’»]/g);
  return Array.from(slugs, ([, repo]) => repo).filter(
    (repo) => !/^(?:origin|refs)\/(?:pulls?|pr|merge[-_]requests)\/\d+\b/.test(repo)
  );
}

// Command-line hosts take precedence over a matching owner/repository.
function clientConflict(request: RequestText, host: string) {
  for (const { tool } of commandParts(request)) {
    if (tool === "glab" && /^(?:github|bitbucket|gitea|codeberg)\./.test(host)) return true;
    if (tool === "gh" && /^(?:gitlab|bitbucket|gitea|codeberg)\./.test(host)) return true;
  }
  return false;
}

function otherHost(request: RequestText, scope: RecallScope) {
  if (foreignForge(request, scope)) return true;
  const { text } = request;
  if (!/\b(?:gh|glab)(?:\.exe)?\s+/i.test(text)) return false;
  const host = checkoutHost(scope);
  if (clientConflict(request, host)) return true;
  const overrides = text.matchAll(
    /(?:\b(?:GH_HOST|GITLAB_HOST|GITLAB_URI|GL_HOST)=|--hostname(?:\s+|=))["']?(?:https?:\/\/)?([\w.-]+(?::\d+)?)/gi
  );
  return Array.from(overrides, ([, name]) => name.toLowerCase()).some((name) => name !== host);
}

function explicitTargets(text: string) {
  return text
    .replace(/["'“”‘’«»()[\]{}<>]/g, " ")
    .replace(/\b(?:GH_REPO|GITLAB_REPO)=/g, " --repo=")
    .replace(/\s-R\s*=?\s*(?=[\w.-]+\/)/g, " --repo ")
    .replace(/--repo(?:\s*=\s*|\s+)([\w.-]+\/[\w.-]+(?:\/[\w.-]+)?)\b/gi, " --repo=$1");
}

// Treat an option's whole argument as data. An unknown option cannot
// decide which of two numbers is the pull request.
const valueOption =
  /^(?:--(?:interval|reason|limit|json|jq|template|color|page|per-page|repo|branch|base|head|title|body|subject|body-file|author-email|attach|type|match-head-commit|add-(?:assignee|label|project|reviewer)|remove-(?:assignee|label|project|reviewer)|milestone)|-[AiLqtRbBFT])$/;
const switchOption =
  /^(?:--(?:comments|watch|patch|name-only|web|fail-fast|required|draft|force|detach|recurse-submodules|merge|squash|rebase|auto|disable-auto|delete-branch|remove-milestone|remove-type|admin|approve|request-changes)|-[adefstw]+)$/;

type PullCommand = { verb: string; args: string; multiple: boolean };

function consumesValue(flag: string, verb: string) {
  if (flag === "-m") return verb !== "merge";
  if (flag === "-c" || flag === "--comment") return verb === "close" || verb === "reopen";
  if (flag === "-r") return verb === "close";
  if (valueOption.test(flag)) return true;
  if (switchOption.test(flag)) return false;
}

function separateValue(word: string, { verb }: PullCommand) {
  const [flag, attached] = word.split("=", 2);
  const consumes = consumesValue(flag, verb);
  if (consumes !== undefined) return consumes && attached === undefined;
}

function* targetPositions(tokens: string[], command: PullCommand) {
  let positional = false;
  for (let i = 0; i < tokens.length; i++) {
    const word = tokens[i];
    if (positional || !word.startsWith("-")) {
      yield i;
      if (!command.multiple) return;
      continue;
    }
    if (word === "--") {
      positional = true;
      continue;
    }
    const consumes = separateValue(word, command);
    if (consumes === undefined) {
      yield undefined;
      return;
    }
    if (consumes) i++;
  }
}

const webTarget =
  /^https?:\/\/[\w.:-]+\/[\w.-]+(?:\/[\w.-]+)+\/(?:pulls?|issues|merge_requests|pull-requests)\/\d+(?=$|[/?#])/i;

// "gh issue edit" accepts a list, even when a flag and its value
// separate the issue numbers. URLs are checked with the other links.
function commandNumbers(command: PullCommand) {
  const tokens = command.args.trim().split(/\s+/);
  const targets: string[] = [];
  for (const i of targetPositions(tokens, command)) {
    if (i === undefined) return [undefined];
    const word = tokens[i];
    if (webTarget.test(word)) continue;
    const id = /^#?(\d+)[.,!?]?$/.exec(word);
    if (!id) return [undefined];
    if (!targets.length)
      targets.push(...comparedPulls({ text: tokens.slice(i).join(" ").replace(/^#?/, "#") }));
    targets.push(id[1]);
  }
  return targets;
}

function commandPulls(request: RequestText) {
  return commandParts(request).flatMap(({ tool, command }) => {
    if (tool === "git") return [];
    const words = command.replace(/"(?:\\.|[^"\\\n])*"|\x27[^\x27\n]*\x27/g, (word) =>
      word.replace(/\s+/g, "_")
    );
    const args = explicitTargets(words).match(
      /\b(pr|mr|issue)\s+(?:--repo=\S+\s+)?([\w-]+)\s+(.+)/i
    );
    if (!args || /^(?:list|ls|status|create|search)$/i.test(args[2])) return [];
    const verb = args[2].toLowerCase();
    const multiple = tool === "gh" && args[1].toLowerCase() === "issue" && verb === "edit";
    return commandNumbers({ verb, args: args[3], multiple });
  });
}

// The same number marker may introduce the first target or the next
// one in a comparison, including the spaced Portuguese ordinal.
const numberMarker = /(?:n(?:[uú]m(?:ero|\.)|umber|ro?\.?|(?:\.\s*)?[º°o]\.?|\.)|№)\s*(?::\s*)?/i;

// A host may come between a PR label and its number, e.g. "PR do GitHub nº 8".
const forgeName = /(github|gitlab|gitea|bitbucket|codeberg)(?:\.(?:com|org))?/i;
const platform =
  /(?:(?:plataforma|servidor|servi[cç]o|inst[aâ]ncia|site|portal|host|platform|server|instance|service)\s+)?/i;
const location =
  /(?:(?:hospedad[oa]|hosted)\s+)?(?:do|da|de|no|na|em|pelo|pela|on|of|from|in|at)\s+(?:(?:a|o|the)\s+)?/i;
const forgeQualifier = new RegExp("(?:" + location.source + ")?" + platform.source, "i");
const forgeLabel = new RegExp(forgeQualifier.source + forgeName.source + "[\\s:#!-]+", "i");
const ticketLabel = /prs?|mrs?|pull[ -]+requests?|merge[ -]+requests?|issues?/i;
const identifierWord = /(?:id|identificador|identifier)\b\s*[:=]?\s*/i;
const numberIntro =
  /(?:(?:identificad[oa]|registrad[oa]|identified)\s+)?(?:(?:de|do|com|sob|pelo|pela|with|under|by|of)\s+(?:(?:o|a|the)\s+)?)?/i;
const ticketMarker = new RegExp(
  numberIntro.source + "(?:" + numberMarker.source + "|" + identifierWord.source + ")",
  "i"
);
const ticketNumber = new RegExp(String.raw`(?:${ticketMarker.source})?[#!]?\s*\d+\b`, "i");

const repositoryLabel = /(?:repo|repository|reposit[oó]rio|projeto|project)/i;
// Keep nested labels ("repositório do projeto", "project repository")
// together so the ticket number and repository use the same qualifier.
const outerLabel = new RegExp(
  String.raw`(?<![\w./-])${repositoryLabel.source}\s+(?:(?:d[aoe]|of(?:\s+the)?)\s+)?(?=${repositoryLabel.source}\b(?![./-]))`,
  "gi"
);
const shortName = /[\w.-]+\b(?![-/]|\.[\w.-])/;
const qualifiedName = /[\w.-]+(?:\/[\w.-]+)+\b(?![-/]|\.[\w.-])/;
const projectName = new RegExp(qualifiedName.source + "|" + shortName.source);
const namePrefix =
  /(?:\s+(?:named|called|chamado|denominado)\b)?(?:\s+(?:do|da|de|é)\s+|\s*[:=]\s*|\s+)/i;
const explicitName = /(?:named|called|chamado|denominado|[:=])/i;
const literalProject = new RegExp(
  String.raw`(?<![\w./-])(${repositoryLabel.source})\b(?:\s+(?:named|called|chamado|denominado)\s+|\s*[:=]\s*)(${projectName.source})`,
  "gi"
);

const startsWithTicket = new RegExp(String.raw`^${ticketNumber.source}(?![-/]|\.[\w-])`, "i");
const namedRepository = new RegExp(
  String.raw`(?<!\b(?:deste|desse|neste|nesse|this|current)\s)(?<![\w./-])${repositoryLabel.source}\b(${namePrefix.source})(${projectName.source})`,
  "gi"
);
const nameInQuotes = String.raw`[\x60"'“‘«*]+(${projectName.source})[\x60"'”’»*]+`;
const quotedName = new RegExp(
  String.raw`(?<![\w./-])(${repositoryLabel.source})\b${namePrefix.source}${nameInQuotes}`,
  "gi"
);
// In **GitHub** project "name", the literal follows the label.
const qualifiedLiteral = new RegExp(
  String.raw`${nameInQuotes}\s+(${repositoryLabel.source})\s+${location.source}${platform.source}${forgeName.source}\b(?![-/]|\.[\w.-])`,
  "gi"
);
const quotedBeforeLabel = new RegExp(
  String.raw`${nameInQuotes}\s+(${repositoryLabel.source})\b(?![/-]|\.[\w.-]|${namePrefix.source}${nameInQuotes}|\s*[:=]\s*(?:${projectName.source}))`,
  "gi"
);
const precedingName = new RegExp(
  String.raw`\b(?:the|in|of|on|from|em|de)\s+(${shortName.source})\s+${repositoryLabel.source}\b(?![/-]|\.[\w.-])`,
  "gi"
);

// A label can name a project without its owner. Don't read the
// surrounding sentence ("this project with …") as a repository name.
const genericName =
  /^(?:repo|repository|projeto|project|atual|current|this|that|local|the|under|our|meu|nosso|git|github|gitlab|PRs?|MRs?|issues?|pull|merge)$/i;

// A location identifies the ticket's project. Elsewhere the label
// can be a subject ("o projeto compila") or modify a noun ("update
// the project documentation"). In an imperative, even a plain name can select a different checkout.
const namesTarget =
  /(?:(?:^|[,:;(]|#\d+)\s*|\b(?:at|in|of|from|on|em|for|para|sobre|de|[dn][ao])\s+(?:(?:the|o|a)\s+)?)$/i;
const subjectClause =
  /(?:^\s*|\b(?:se|que|como|if|whether|that|how|confirm|check|verify|ensure|does|do|will|can|would|should|did|could)\s+)(?:(?:o|the|este|esse|aquele)\s+)?$/i;
const repositoryPart =
  /^(?:docs?|documentation|changelog|files|sources|build|code|metadata|manifest|version|license|guidelines|settings|configuration|readme(?:\.md)?|tests|roadmap|history|structure|dependencies)$/i;

// In a subject, the token after "project" may itself start the
// predicate. A later adverb does not turn a project name into a verb.
const subjectPredicate =
  /^(?:ainda|sempre|nunca|não|já|às|também|está|realmente|geralmente|compila|compile|funciona|roda|passa|tem|possui|continua|continue|pode|aceita|será|estará|regularly|generally|still|already|always|never|not|often|usually|sometimes|be|builds?|compiles?|runs?|works?|passes|pass|supports?|allows?|needs?)(?![\p{L}\p{M}\d_/-]|\.[\w-])/iu;

// A participle needs an object ("using the CLI"). Its suffix alone
// would also match names like "billing" and "family".
const clauseObject = /^\s+(?:the|an?|o|os|as|um|uma|all|gh|glab|git|cli)(?=\s|[.,?!;:]|$)/i;
const projectAction = /^\s+(?:ainda|still|compila|funciona|builds?|works?)\b/i;

type ProjectPhrase = { left: string; name: string; tail: string };

function namesProject({ left, name, tail }: ProjectPhrase) {
  if (namesTarget.test(left)) return true;
  if (repositoryPart.test(name) && !projectAction.test(tail)) return false;
  if (/^(?:fails?|breaks?|falha|falhar|quebra|quebrar)$/i.test(name) && subjectClause.test(left))
    return projectAction.test(tail);
  return !subjectClause.test(left) || !subjectPredicate.test(name + tail);
}

function beginsInstruction(word: string, tail: string) {
  return clauseObject.test(tail) && startsClause(word);
}

function labeledName(match: RegExpExecArray) {
  const [phrase, intro, name] = match;
  const end = match.index + phrase.length;
  const following = match.input.slice(end);
  if (explicitName.test(intro)) return true;
  // A partial ASCII match in a word like "compatível" is not a repository.
  if (/^[\p{L}\p{M}]/u.test(following)) return false;
  if (startsWithTicket.test(match.input.slice(end - name.length))) return false;
  if (genericWord(name)) return false;
  if (intro.trim()) return true;
  if (beginsInstruction(name, following)) return false;
  return namesProject({ left: match.input.slice(0, match.index), name, tail: following });
}

function genericWord(name: string) {
  return connectorEn.test(name) || connectorPt.test(name) || genericName.test(name);
}

// A project alias can differ from its Git origin. Only a project
// label can refer to that alias, never a repository or an owner/path.
function namedRepositories({ text }: RequestText) {
  const labeled = [...text.matchAll(namedRepository)].filter(labeledName);
  const preceding = [...text.matchAll(precedingName)].filter(([, name]) => !genericWord(name));
  return [
    ...labeled.map(([phrase, , name]) => ({ name, project: /^(?:projeto|project)\b/i.test(phrase) })),
    ...preceding.map(([phrase, name]) => ({ name, project: /\s(?:projeto|project)$/i.test(phrase) })),
  ];
}

// A leading platform can scope the following clause ("On GitLab, review PR 7").
function platformScopes({ text }: RequestText) {
  const prefix = String.raw`\b(?:no|na|em|on|in|from|at)\s+(?:(?:a|o|the)\s+)?${platform.source}`;
  const words = String.raw`(?:[\p{L}-]+[ \t]+){0,8}`;
  const host = forgeName.source;
  const explicit = new RegExp(
    String.raw`(?:${prefix}${host}\b[ \t]*[,:\u2013\u2014-]?[ \t]+|(?<![\w./-])${host}[ \t]*[,:\u2013\u2014-][ \t]*)${words}(?:${ticketLabel.source})\s*${ticketNumber.source}`,
    "giu"
  );
  return Array.from(text.matchAll(explicit), ([, host, heading]) => host ?? heading);
}

function foreignForge(request: RequestText, scope: RecallScope) {
  const text = unqualifiedTargets({ text: explicitTargets(request.text) });
  const label = "(?:" + ticketLabel.source + ")";
  const number = ticketNumber.source;
  const forge = forgeLabel.source;
  const qualified = new RegExp(
    String.raw`\b${label}\s+${forge}${number}|\b${forge}${label}\s*${number}|\b${label}\s*${number}\s+${forgeQualifier.source}${forgeName.source}\b`,
    "gi"
  );
  const checkout = checkoutHost(scope).split(".")[0];
  if (platformScopes({ text }).some((host) => host.toLowerCase() !== checkout)) return true;
  for (const [, before, leading, after] of text.matchAll(qualified)) {
    if (checkout !== (before ?? leading ?? after).toLowerCase()) return true;
  }
  return false;
}

// Keep an entire numbered group attached to its label. With a singular
// label, a following count ("PR 7, 8 tests") is ordinary prose.
function numberedTargets({ text }: RequestText) {
  return explicitTargets(text).replace(
    new RegExp(
      String.raw`(?<![\w./-])(${ticketLabel.source})[\s:#!/-]*(?:${forgeLabel.source})?(?:${ticketMarker.source}[#!]?\s*)?(\d+\b)`,
      "gi"
    ),
    (_, label: string, _forge: string, number: string) =>
      label.toLowerCase().endsWith("s") ? " requests #" + number : " #" + number
  );
}

// A plural label scopes the whole list. "The" can also introduce a
// quantity, unlike a number label or an explicit PR comparison.
function explicitComparison(match: RegExpExecArray, anchor: RegExpExecArray) {
  return anchor[0].startsWith("requests") || /^\s*(?:vs\.?|versus|x)\s*/i.test(match[0]);
}

// Clauses and noun phrases can both follow a number. A preposition
// or conjunction ends the noun phrase even for a count of one.
const connectorPt =
  /^(?:o|a|e|ou|aos?|até|após|com|contra|[dn][ao]s?|de|em|[nd](?:est|ess|aquel)[ea]s?|para|por|pel[oa]s?|às?|sob|perante|sem|antes|depois|também|novamente|quanto|hoje|agora|amb[oa]s|junt[ao]s|sobre|entre|como|se|quando|enquanto|assim|logo|desde|conforme|durante|são|estão|está|é)$/iu;
const connectorEn =
  /^(?:as|at|and|or|to|by|in|on|of|for|with|without|from|after|before|across|against|through|between|versus|vs|then|also|again|today|now|together|unless|if|when|while|until|once|whenever|provided|subject|since|during|upon|given|per|via|both|each|even|whilst|except|rather|although|despite|whether|where|because|are|is|was|were|have|has|should|must|can|will|would|this|that|the)$/i;

// Only a leading participle can introduce a clause ("7 and 8 listing
// differences"). Within a compound or a noun phrase, it can instead
// modify a count ("2 non-blocking comments", "2 code scanning alerts").
const countModifier =
  /^(?:warning|finding|setting|outstanding|remaining|resulting|pending|missing|failing|working|existing|passing|blocking|running|breaking|spelling|naming|testing|formatting|logging|linting|misleading|threading|packaging|programming|tooling)$/i;

function startsClause(word: string, leading = true) {
  if (connectorPt.test(word) || connectorEn.test(word)) return true;
  if (!leading) return false;
  if (/[-/]/.test(word) || countModifier.test(word)) return false;
  return /(?:ing|mente|ando|endo|indo|ly|less)$/i.test(word);
}

// Accept descriptive words before a plural noun ("two critical bugs")
// without consuming a clause ("and 8 using the same criteria").
function countedNoun(suffix: string, match: RegExpExecArray) {
  const phrase = suffix.replace(/^\s+(?:most\s+)?[\p{L}-]+ly\s+[\p{L}-]+(?:ed|ing|en)\s+/iu, " ");
  const words = phrase
    .match(/^\s+(\p{L}[\p{L}\p{N}_/-]*(?:\s+\p{L}[\p{L}\p{N}_/-]*){0,3})/u)?.[1]
    .split(/\s+/);
  if (!words) return false;
  if (
    /^\s+(?:dad[oa]s?\s+(?:[oa]s?|que)|caso\s+(?:[oa]s?|existam?|haja|houver)|pending\s+the)\b/iu.test(
      phrase
    )
  )
    return false;
  if (/^\s+(\p{L}+)\s+(?:a|por|by)\s+\1(?!\p{L})/iu.test(phrase)) return false;
  if (/ed$/i.test(words[0]) && startsClause(words[1])) return false;
  return agreesWithCount(match, words);
}

function agreesWithCount(match: RegExpExecArray, words: string[]) {
  for (const [index, word] of words.entries()) {
    if (startsClause(word, index === 0)) return false;
    if (match[2] === "1" || /s$/i.test(word)) return true;
  }
  return false;
}

function isQuantity(match: RegExpExecArray, anchor: RegExpExecArray) {
  const suffix = match.input.slice(match.index + match[0].length);
  if (/^(?:[%ºª°]|[.,/]\d+%|[./]\d)/.test(suffix)) return true;
  if (explicitComparison(match, anchor)) return false;
  if (match[1] && !/^the\s+$/i.test(match[1]))
    return /^\s+(?:da|na|of the|in the)\s+(?:tabela|lista|table|list)\b/i.test(suffix);
  return countedNoun(suffix, match);
}

function* followingPulls(anchor: RegExpExecArray, following: RegExp) {
  let end = anchor.index + anchor[0].length;
  following.lastIndex = end;
  let next;
  while ((next = following.exec(anchor.input))) {
    if (isQuantity(next, anchor)) break;
    end = following.lastIndex;
    yield next[2];
  }
  return end;
}

function* comparedPulls({ text }: RequestText) {
  const following = new RegExp(
    String.raw`\s*(?:[,&/+↔–—-]|vs\.?|versus|against|contra|x|com|with|ao|to|through|and|or|e|ou|a|até)\s*(?:(?:depois|então|em seguida|then|also|também|revise|reveja|avalie|verifique|valide|confira|compare|review|check)\s+){0,4}((?:(?:[oa]|the)\s+)?(?:de\s+)?(?:${numberMarker.source})?#?)(\d+)\b`,
    "iy"
  );
  // A comparison can follow a qualifier or an entire clause.
  const anchors =
    /(?:requests\s+)?#\s*\d+\b|\b(?:compare(?:-[oa])?|confronte|faça\s+(?:uma\s+)?comparação)(?:\s+[\p{L}-]+){0,4}?(?=\s+(?:com|contra|ao|against|with|to)\s+)/giu;
  const first = text.search(/(?:requests\s+)?#\s*\d+\b/);
  if (first < 0) return;
  anchors.lastIndex = first;
  // A numbered list can contain more # anchors. Its suffix has already
  // been examined under the same rules when the first anchor was singular.
  let comparedThrough = first;
  for (const match of text.matchAll(anchors)) {
    if (match.index < comparedThrough && match[0].startsWith("#")) continue;
    const end = yield* followingPulls(match, following);
    if (!match[0].startsWith("requests")) comparedThrough = end;
  }
}

// A complete command can also be the first element of a comparison.
// Treat the qualified target as one unit only in the surrounding prose.
function comparisonText(text: string) {
  return text
    .replace(new RegExp(String.raw`(#\s*\d+\b)\s+${forgeLabel.source}`, "gi"), "$1 ")
    .replace(/^\s*((?:gh|glab)(?:\.exe)?[ \t]+[^\n]*)$/gim, (line, command: string) => {
      const numbers = commandPulls({ text: command });
      const last = numbers.at(-1);
      return last ? " #" + last + " " : line;
    })
    .replace(
      /(#\s*\d+\b)\s+(?:(?:em|no|na|do|da|de|in|at|on|from)\s+)?(?:(?:repo|repository|reposit[oó]rio|project|projeto)\s*[:=]?\s+)?[\w.-]+(?:\/[\w.-]+)+(?=\s|[,;!?]|$)/gi,
      "$1 "
    )
    .replace(/(#\s*\d+\b)\s*[.?;!](?=\s+(?:e|ou|and|or)\b)/gi, "$1 ");
}

function listedPulls({ text }: RequestText) {
  const numbered = text.replace(
    /\b(?:pulls?|pr|issues|merge[-_]requests|pull-requests)\/(\d+)\b(?:\/[\w./-]+)?/gi,
    "#$1"
  );
  return [
    ...comparedPulls({ text: comparisonText(numbered) }),
    ...Array.from(numbered.matchAll(/(?:#\s*|!)(\d+)\b/g), ([, number]) => number),
  ];
}

// Check the repository separately. Its qualifier may appear between
// the request label and its number, in either language.
function unqualifiedTargets({ text }: RequestText) {
  const repo = repositoryLabel;
  const join = /(?:(?:do|da|no|na|de|em|of|in|on|from)\s+(?:the\s+)?)?/i;
  const current = /(?:deste|desse|neste|nesse|this|current)\s+/i;
  const labelFirst = String.raw`${repo.source}${namePrefix.source}(?:${projectName.source})`;
  const nameFirst = String.raw`${shortName.source}\s+${repo.source}`;
  const qualified = String.raw`(?:${repo.source}\s*[:=]?\s+)?${qualifiedName.source}(?:\s+${repo.source})?`;
  const descriptor = String.raw`${join.source}(?:${current.source}${repo.source}|${qualified}|${labelFirst}|${nameFirst})(?:\s+|[:,]\s*)`;
  const label = String.raw`(?<![\w./-])(?:${ticketLabel.source})\b`;
  const before = new RegExp(
    String.raw`(${label}\s+(?:${forgeLabel.source})?)${descriptor}(?=(?:${forgeLabel.source})?${ticketNumber.source})`,
    "gi"
  );
  const after = new RegExp(
    String.raw`(${label}\s*${ticketNumber.source}\s+)${descriptor}(?=${forgeQualifier.source}${forgeName.source}\b)`,
    "gi"
  );
  return text.replace(before, "$1").replace(after, "$1");
}

// "PR#7" and "PR: 7" both denote #7. Keep a qualified owner/pr#7 intact.
function pullReferences({ text: plain, directory }: RequestText) {
  // A language version uses a space ("C# 12"). Keep owner/C#12, #12
  // and compact repository references in the usual PR parser.
  const prose = plain.replace(/(?<![\w./-])([CF])#(?=[ \t]+\d+\b)/gi, "$1Sharp");
  const text = numberedTargets({ text: prose });
  const targets = { text, directory };
  const unqualified = unqualifiedTargets({ text: explicitTargets(prose) });
  const numbered = unqualified === prose ? text : numberedTargets({ text: unqualified });

  return {
    names: namedRepositories(targets),
    repositories: repositoryReferences(targets, bracketedRepos(plain)),
    pulls: [...listedPulls({ text: numbered }), ...commandPulls({ text: plain })],
  };
}

// A branch label can look like owner/repository. Exclude only an
// explicit mention of the exact branch that was checked on disk.
function checkoutMentions({ text, branch }: RequestText) {
  if (!branch) return text;
  let other = false;
  const plain = text.replace(
    /(?<![\w./-])(?:(?:(?:na|da|em|on|in|from)\s+)?branch(?:\s+atual)?(?:\s*[:=]\s*|\s+)["'“‘]?|(?=refs\/heads\/))([\w.-]+(?:\/[\w.-]+)*)\b(?![\w/#-])["'”’]?/gi,
    (phrase: string, ref: string) => {
      const name = ref.replace(/^refs\/heads\//, "");
      if (!name.includes("/") && !branchPulls({ text: name }).length) return phrase;
      if (name !== branch) other = true;
      return " ";
    }
  );
  if (!other) return plain;
}

// The host can qualify either side of a repository label. Resolve it
// before extracting the project and the ticket number from the prose.
const hostedRepository = new RegExp(
  String.raw`(?<![\w./-])(?:(${repositoryLabel.source})\s+(?:${location.source})?${forgeName.source}|${forgeName.source}\s+(${repositoryLabel.source}))\b(?![./-])`,
  "gi"
);

function localProjects(text: string, scope: RecallScope) {
  const host = checkoutHost(scope).split(".")[0];
  let foreign = false;
  const local = text.replace(hostedRepository, (_, label, after, before, trailing) => {
    if ((after ?? before).toLowerCase() !== host) foreign = true;
    return label ?? trailing;
  });
  if (!foreign) return local;
}

function promptText({ text }: RequestText) {
  return text
    .replace(/\x60[ \t]*((?:gh|glab|git)(?:\.exe)?\s+[^\x60\n]*)\x60/gi, "\n$1\n")
    .replace(/[*~`]/g, "")
    .replace(/(?<![\w./-])(__?)(?=\S)([^\n]*?\S)\1(?![\w/-])/g, "$2");
}

function issueReferences({ text: plain }: RequestText) {
  const keys =
    plain
      .replace(advisory, " ")
      .replace(languageRelease, "$1")
      .match(/(?<![A-Z0-9])[A-Z][A-Z0-9]*-\d+(?![A-Z0-9])/gi) ?? [];
  const issues = plain.matchAll(/\b(?:issue|tarefa|ticket)[\s/:#]+([A-Z][A-Z0-9]*-\d+)\b/gi);
  return { keys, issues: [...issues].map(([, key]) => key.toUpperCase()) };
}

const labelOnly = new RegExp("^" + repositoryLabel.source + "$", "i");
const singleName = new RegExp("^(?:" + projectName.source + ")$", "i");

const namingWord = /^(?:named|called|chamado|denominado)$/i;
const forgeOnly = new RegExp("^" + forgeName.source + "$", "i");

type ProjectMention = { label: string; name: string };
type CaptureProject = (mention: ProjectMention) => string;

function concreteProject({ label, name }: ProjectMention) {
  if (namingWord.test(name) || genericWord(name)) return false;
  return labelOnly.test(label) && singleName.test(name);
}

// A qualified target has one host, a category and a name. Resolve these
// as one phrase before a name such as PR-22 can look like another ticket.
function qualifiedProject(host: RegExpExecArray, first: RegExpExecArray, last: RegExpExecArray) {
  const nameOrLabel = last[0].replace(/[.,:;!?)]*$/, "");
  const end = last.index + nameOrLabel.length;
  const leading = labelOnly.test(first[0]);
  const label = leading ? first[0] : nameOrLabel;
  const name = leading ? nameOrLabel : first[0];
  if (!concreteProject({ label, name })) return;
  if (leading) {
    const tail = last.input.slice(end);
    const left = host.input.slice(0, host.index);
    if (beginsInstruction(name, tail) || !namesProject({ left, name, tail })) return;
  }
  return { label, name, end };
}

function hostedMention(words: RegExpExecArray[], i: number, capture: CaptureProject) {
  const match = words[i];
  const host = match[0].replace(/^(\*{1,2}|__?|~~|\x60)(.+)\1$/, "$2");
  if (!forgeOnly.test(host) || startsWithTicket.test(words[i + 2][0])) return;
  const project = qualifiedProject(match, words[i + 1], words[i + 2]);
  if (project) return { phrase: host + " " + capture(project), end: project.end };
  // A styled platform before a label still qualifies an explicit name.
  if (labelOnly.test(words[i + 1][0])) return { phrase: host, end: match.index + match[0].length };
}

function hostedTargets({ text }: RequestText, capture: CaptureProject) {
  if (!forgeName.test(text)) return text;
  const words = [...text.matchAll(/\S+/g)];
  let offset = 0;
  const result: string[] = [];
  for (const [i, match] of words.entries()) {
    if (match.index < offset || !words[i + 2]) continue;
    const mention = hostedMention(words, i, capture);
    if (!mention) continue;
    result.push(text.slice(offset, match.index), mention.phrase);
    offset = mention.end;
  }
  return result.join("") + text.slice(offset);
}

function shellSpan({ text, substitution }: { text: string; substitution: boolean }) {
  if (substitution) return true;
  const command = /^(?:gh|glab|git)(?:\.exe)?\s+/i.exec(text);
  return command && !labelOnly.test(text.slice(command[0].length));
}

// Strip styling on the phrase before resolving a name like PR-22.
// Leave individual names quoted and keep shell substitutions opaque.
function projectText(request: RequestText) {
  const text = requestProse(request);
  if (!text?.match(repositoryLabel)) return text;
  const substitution = /\x60[^\x60\n]+\x60/.test(markdownCommands({ text }));
  return text.replace(
    /(?<![\w./-])(\*{1,2}|__?|~~|\x60)(?=\S)([^\n]*?\S)\1(?![\w/-])/g,
    (raw, mark: string, span: string) => {
      if (mark === "\x60" && shellSpan({ text: span, substitution })) return raw;
      if (labelOnly.test(span) || !singleName.test(span)) return span;
      // Keep individual styled names visible to the same literal parser.
      return ["_", "__", "~~"].includes(mark) ? "*" + span + "*" : raw;
    }
  );
}

function projectLiterals(request: RequestText) {
  const plain = projectText(request);
  if (plain === undefined) return;
  const literals: { name: string; project: boolean }[] = [];
  // A literal such as "PR-22" is a name here, not a ticket. Keep
  // the qualifier in place so the following number stays with its PR.
  function capture({ label, name }: ProjectMention) {
    literals.push({ name, project: /^(?:projeto|project)$/i.test(label) });
    return label + " current";
  }

  // A separately qualified repository already has a host. Its leading
  // literal is a name, even if the name itself is "github".
  const qualified = plain
    .replace(outerLabel, "")
    .replace(qualifiedLiteral, (_, name, label, host) => host + " " + capture({ label, name }));
  const text = hostedTargets({ text: qualified }, capture)
    .replace(quotedBeforeLabel, (_, name, label) => capture({ label, name }))
    .replace(quotedName, (_, label, name) => capture({ label, name }))
    .replace(literalProject, (_, label, name) => capture({ label, name }));
  return { literals, text };
}

function taskReferences(
  { text, directory, branch }: RequestText,
  literals: NonNullable<ReturnType<typeof projectLiterals>>["literals"]
) {
  const targets = checkoutMentions({ text, branch });
  return {
    otherBranch: targets === undefined,
    literals,
    ...issueReferences({ text }),
    ...pullReferences({ text: targets ?? text, directory }),
  };
}

type References = ReturnType<typeof taskReferences>;
type Task = Pick<RecallScope, "issue" | "pull_request">;

function conflictsWithIssue(refs: ReturnType<typeof issueReferences>, { issue }: Task) {
  if (!issue) return false;
  if (refs.issues.some((id) => id !== issue)) return true;
  const team = issue.split("-")[0] + "-";
  return refs.keys.some((key) => {
    const id = key.toUpperCase();
    return id !== issue && (id.startsWith(team) || !technicalLabel.test(key));
  });
}

function otherRepository(refs: References, scope: RecallScope) {
  const repo = scope.repository.toLowerCase();
  const full = repo.split("/").length === 2 ? "github.com/" + repo : repo;
  const names = new Set([full, full.slice(full.indexOf("/") + 1), full.split("/").at(-1)]);
  if (refs.repositories.some((ref) => !names.has(ref))) return true;
  const projects = new Set(names);
  if (!scope.project.includes("/")) projects.add(scope.project.toLowerCase());
  return [...refs.literals, ...refs.names].some(({ name, project }) => {
    const aliases = project ? projects : names;
    return !aliases.has(name.toLowerCase().replace(/\.git$/, ""));
  });
}

const targetWord = new RegExp(String.raw`\b(?:gh|glab|git|${repositoryLabel.source})\b`, "i");

export function conflicts(request: RequestText, scope: RecallScope) {
  // A request made up of words can still name another project.
  // Keep even unnumbered Git commands on the full resolution path.
  if (/^[\p{L}\p{M}\s,.?!]+$/u.test(request.text) && !targetWord.test(request.text)) return false;
  const resolved = resolveEndpoints(request, scope);
  if (resolved === undefined) return true;
  const source = { ...request, text: resolved.text };
  if (otherHost(source, scope)) return true;
  const refs = taskReferences(source, resolved.literals);
  if (refs.otherBranch || conflictsWithIssue(refs, scope)) return true;

  return otherRepository(refs, scope) || otherPull(refs, scope);
}

function branchPulls({ text }: RequestText) {
  const pulls = text.matchAll(
    /(?:^|[./_-])(?:pr|mr|pull(?:[-_]requests?)?|merge[-_]requests?)[#./_-]*(\d+)(?=$|[./_-])/gi
  );
  return Array.from(pulls, ([, number]) => number);
}

export function branchConflicts(branch: string, scope: Task) {
  const request = { text: promptText({ text: branch }) };
  if (!scope.pull_request) return conflictsWithIssue(issueReferences(request), scope);
  const refs = taskReferences(request, []);
  refs.pulls.push(...branchPulls({ text: branch }));
  return conflictsWithIssue(refs, scope) || otherPull(refs, scope);
}

function otherPull(refs: References, scope: Task) {
  return Boolean(scope.pull_request) && refs.pulls.some((number) => number !== scope.pull_request);
}

export function fromBranch(meta: Record<string, string>) {
  const key = meta.branch
    ?.replace(advisory, "_")
    .match(/(?:^|\/)([A-Z][A-Z0-9]*-\d+)(?=$|[./_-])/i);
  if (key && !technicalLabel.test(key[1])) return key[1].toUpperCase();
}
