"use client";

import { Fragment, useEffect, useState } from "react";
import { ArrowLeft, Search } from "lucide-react";
import { FEATURE_ICONS } from "@/lib/feature-icons";
import {
  client,
  type SessionDetail as Session,
  type SessionFlags,
  type SessionSearchResponse,
  type SessionTurn,
} from "@/lib/api";
import { useBank } from "@/lib/bank-context";
import { relativeTime, type LoadedRange } from "@/lib/sessions";
import { resolveHarnessLogo } from "@/lib/harness-logo";
import { Button } from "@/components/ui/button";
import { HarnessLogo } from "@/components/ui/harness-logo";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";
import { HitRow, SessionStatusDot, sessionHarness } from "./sessions-view";
import { SessionTrace } from "./session-trace";
import { errorText, FLAGS, untilNextSave, type Translate } from "./session-detail-model";
import { Section } from "./session-detail-rows";

export function BackButton({ label, onBack }: { label: string; onBack: () => void }) {
  return (
    <button
      type="button"
      onClick={onBack}
      className="mb-3 inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground"
    >
      <ArrowLeft className="h-4 w-4" />
      {label}
    </button>
  );
}

function SessionStatusBadges({ session, t }: { session: Session; t: Translate }) {
  const thoughtsBadgeClass = session.settings.thoughts
    ? "bg-emerald-500/15 font-medium text-emerald-700 dark:text-emerald-400"
    : "border border-border text-muted-foreground";
  return (
    <>
      <span className={cn("rounded-full px-2.5 py-0.5 text-xs", thoughtsBadgeClass)}>
        {session.settings.thoughts ? t("thoughtsOn") : t("thoughtsOff")}
      </span>
      <span className="rounded-full border border-border px-2.5 py-0.5 text-xs text-muted-foreground">
        {session.settings.document ? t("documentOn") : t("documentOff")}
      </span>
      {session.checking && (
        <span className="rounded-full bg-primary/10 px-2.5 py-0.5 text-xs font-medium text-primary">
          {t("checking")}
        </span>
      )}
    </>
  );
}

function SessionMetaStrip({
  session,
  harnessLabel,
  now,
  locale,
  t,
}: {
  session: Session;
  harnessLabel: string | undefined;
  now: number;
  locale: string;
  t: Translate;
}) {
  return (
    <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
      {harnessLabel && <span>{harnessLabel}</span>}
      <span>{t("turnCount", { count: session.turn_count })}</span>
      <span title={new Date(session.created_at).toLocaleString(locale)}>
        {t("startedAt", { when: relativeTime(session.created_at, locale, now) })}
      </span>
      {session.last_event_at && (
        <span title={new Date(session.last_event_at).toLocaleString(locale)}>
          {t("lastActivityAt", { when: relativeTime(session.last_event_at, locale, now) })}
        </span>
      )}
    </div>
  );
}

export function SessionHeader({
  session,
  now,
  locale,
  t,
  onOpenDocument,
}: {
  session: Session;
  now: number;
  locale: string;
  t: Translate;
  onOpenDocument: (id: string) => void;
}) {
  const harness = sessionHarness(session);
  const harnessLabel = resolveHarnessLogo(harness)?.label;
  return (
    <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
      <div className="min-w-0 flex-1">
        <div className="flex min-w-0 flex-wrap items-center gap-2.5">
          <SessionStatusDot session={session} now={now} className="shrink-0" />
          <HarnessLogo harness={harness} size={22} />
          <h1 className="min-w-0 break-all font-mono text-lg font-semibold text-foreground">
            {session.session_id}
          </h1>
          <SessionStatusBadges session={session} t={t} />
        </div>
        <SessionMetaStrip
          session={session}
          harnessLabel={harnessLabel}
          now={now}
          locale={locale}
          t={t}
        />
      </div>
      {session.saved_turn_count > 0 && (
        <Button
          variant="outline"
          size="sm"
          className="self-start"
          onClick={() => onOpenDocument(session.document_id)}
        >
          <FEATURE_ICONS.documents />
          {t("openDocument")}
        </Button>
      )}
    </div>
  );
}

export function TraceTabPanel({
  sessionId,
  request,
  turns,
  focus,
  range,
  canLoadOlder,
  loadingMore,
  running,
  turnsError,
  locale,
  t,
  onPick,
  onLoadMore,
}: {
  sessionId: string;
  request: string;
  turns: SessionTurn[];
  focus: number | null;
  range: LoadedRange | null;
  canLoadOlder: boolean;
  loadingMore: "older" | "newer" | null;
  running: boolean;
  turnsError: string | null;
  locale: string;
  t: Translate;
  onPick: (seq: number) => void;
  onLoadMore: (dir: "older" | "newer") => void;
}) {
  return (
    <div className="space-y-3">
      <TurnSearch sessionId={sessionId} locale={locale} t={t} onPick={onPick} />
      {turnsError && (
        <div className="rounded-lg border border-dashed border-border px-3 py-2 text-xs text-muted-foreground">
          {t("turnsError", { message: turnsError })}
        </div>
      )}
      {!range ? (
        <Spinner size="sm" />
      ) : (
        <SessionTrace
          turns={turns}
          focusSeq={focus}
          canLoadOlder={canLoadOlder}
          canLoadNewer={!range.end}
          loading={loadingMore}
          onLoad={onLoadMore}
          request={request}
          running={running}
          t={t}
          locale={locale}
        />
      )}
    </div>
  );
}

export function ThoughtsOffEmptyState({
  t,
  onOpenSettings,
}: {
  t: Translate;
  onOpenSettings: () => void;
}) {
  return (
    <div className="rounded-xl border border-dashed border-border px-4 py-12 text-center">
      <div className="text-sm font-medium">{t("thoughtsOffTitle")}</div>
      <p className="mx-auto mt-1 max-w-md text-xs text-muted-foreground">{t("thoughtsOffHint")}</p>
      <Button variant="outline" size="sm" className="mt-3" onClick={onOpenSettings}>
        {t("tabSettings")}
      </Button>
    </div>
  );
}

function SearchResults({
  hits,
  query,
  locale,
  t,
  onPick,
}: {
  hits: SessionSearchResponse;
  query: string;
  locale: string;
  t: Translate;
  onPick: (seq: number) => void;
}) {
  if (hits.hits.length === 0) {
    return <p className="mt-2 text-xs text-muted-foreground">{t("emptySearch")}</p>;
  }
  return (
    <ul className="mt-2 max-h-80 space-y-1.5 overflow-y-auto pr-1">
      {hits.hits.map((hit) => (
        <li key={hit.seq}>
          <HitRow
            hit={hit}
            query={query}
            locale={locale}
            inSession
            onOpen={(_, seq) => seq !== undefined && onPick(seq)}
          />
        </li>
      ))}
    </ul>
  );
}

function useDebouncedSessionSearch(currentBank: string | null, sessionId: string, trimmed: string) {
  const [hits, setHits] = useState<SessionSearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!currentBank || !trimmed) return;
    let live = true;
    const id = window.setTimeout(() => {
      client.searchSessions(currentBank, trimmed, { sessionIds: [sessionId], limit: 25 }).then(
        (response) => {
          if (!live) return;
          setHits(response);
          setError(null);
        },
        (e) => live && setError(errorText(e))
      );
    }, 250);
    return () => {
      live = false;
      window.clearTimeout(id);
    };
  }, [currentBank, sessionId, trimmed]);

  const clearHits = () => setHits(null);
  const visibleHits = currentBank && trimmed ? hits : null;
  return { visibleHits, error, clearHits };
}

export function TurnSearch({
  sessionId,
  locale,
  t,
  onPick,
}: {
  sessionId: string;
  locale: string;
  t: Translate;
  onPick: (seq: number) => void;
}) {
  const { currentBank } = useBank();
  const [query, setQuery] = useState("");
  const trimmed = query.trim();
  const { visibleHits, error, clearHits } = useDebouncedSessionSearch(
    currentBank,
    sessionId,
    trimmed
  );

  const handleChange = (next: string) => {
    setQuery(next);
    if (!next.trim()) clearHits();
  };

  return (
    <div>
      <div className="relative w-full sm:w-96">
        <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
        <Input
          value={query}
          onChange={(e) => handleChange(e.target.value)}
          placeholder={t("traceSearchPlaceholder")}
          aria-label={t("traceSearchPlaceholder")}
          className="pl-8"
        />
      </div>
      {error && <p className="mt-2 text-xs text-red-600 dark:text-red-400">{error}</p>}
      {visibleHits && (
        <SearchResults hits={visibleHits} query={trimmed} locale={locale} t={t} onPick={onPick} />
      )}
    </div>
  );
}

function FlagRow({
  flag,
  msgKey,
  session,
  untilSave,
  busy,
  t,
  onToggle,
}: {
  flag: keyof SessionFlags;
  msgKey: (typeof FLAGS)[number][1];
  session: Session;
  untilSave: number | null;
  busy: boolean;
  t: Translate;
  onToggle: (flag: keyof SessionFlags, value: boolean) => void;
}) {
  const showSaveInfo = flag === "document" && session.settings.document;
  return (
    <li className="flex items-start justify-between gap-4 py-3 first:pt-0">
      <div className="min-w-0">
        <label htmlFor={`flag-${flag}`} className="text-sm font-medium">
          {t(`flag.${msgKey}.label`)}
        </label>
        <p className="text-xs text-muted-foreground">{t(`flag.${msgKey}.hint`)}</p>
        {showSaveInfo && (
          <p className="mt-1 text-xs text-muted-foreground">
            {t("savedTurns", {
              saved: session.saved_turn_count,
              unsaved: session.unsaved_turn_count,
            })}
            {untilSave !== null && ` · ${t("nextSave", { count: untilSave })}`}
          </p>
        )}
      </div>
      <Switch
        id={`flag-${flag}`}
        checked={session.settings[flag]}
        disabled={busy}
        onCheckedChange={(v) => onToggle(flag, v)}
      />
    </li>
  );
}

export function FlagsPanel({
  session,
  t,
  onChanged,
}: {
  session: Session;
  t: Translate;
  onChanged: (summary: Partial<Session>) => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { currentBank } = useBank();
  const untilSave = untilNextSave(session);

  const handleToggle = async (flag: keyof SessionFlags, value: boolean) => {
    if (!currentBank) return;
    setBusy(true);
    setError(null);
    try {
      onChanged(await client.updateSession(currentBank, session.session_id, { [flag]: value }));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Section title={t("flagsTitle")}>
      <ul className="divide-y divide-border/60">
        {FLAGS.map(([flag, msgKey]) => (
          <FlagRow
            key={flag}
            flag={flag}
            msgKey={msgKey}
            session={session}
            untilSave={untilSave}
            busy={busy}
            t={t}
            onToggle={handleToggle}
          />
        ))}
      </ul>
      {error && (
        <p className="mt-2 text-xs text-red-600 dark:text-red-400">
          {t("flagsError", { message: error })}
        </p>
      )}
    </Section>
  );
}

export function MetadataPanel({
  metadata,
  t,
}: {
  metadata: Record<string, unknown>;
  t: Translate;
}) {
  const entries = Object.entries(metadata ?? {});
  return (
    <Section title={t("metadataTitle")}>
      {entries.length === 0 ? (
        <p className="text-xs text-muted-foreground">{t("metadataEmpty")}</p>
      ) : (
        <dl className="grid grid-cols-[minmax(0,auto)_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-sm">
          {entries.map(([k, v]) => (
            <Fragment key={k}>
              <dt className="truncate text-muted-foreground">{k}</dt>
              <dd className="break-all font-mono text-xs leading-5">
                {typeof v === "string" ? v : JSON.stringify(v)}
              </dd>
            </Fragment>
          ))}
        </dl>
      )}
    </Section>
  );
}
