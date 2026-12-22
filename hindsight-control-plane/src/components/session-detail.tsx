"use client";

import { useState } from "react";
import { useLocale, useTranslations } from "next-intl";
import { useRouter } from "next/navigation";
import type { SessionDetail as Session } from "@/lib/api";
import { useBank } from "@/lib/bank-context";
import { bankRoute } from "@/lib/bank-url";
import { Spinner } from "@/components/ui/spinner";
import { UnderlineTabs } from "@/components/ui/underline-tabs";
import { useSessionDetailData, type SessionDetailData } from "./session-detail-hooks";
import type { Opened, PageTab, Translate } from "./session-detail-model";
import { Cycles } from "./session-detail-cycles";
import { ItemDialog } from "./session-detail-dialog";
import {
  BackButton,
  FlagsPanel,
  MetadataPanel,
  SessionHeader,
  TraceTabPanel,
} from "./session-detail-panels";
import { Pipeline } from "./session-detail-pipeline";
import { ThoughtsOff } from "./session-thoughts-off";
import { SessionsRidgeline } from "./sessions-ridgeline";

function scrollToCycles() {
  document.getElementById("session-cycles")?.scrollIntoView({ behavior: "smooth" });
}

function isUnavailable(notFound: boolean, session: Session | null, error: string | null): boolean {
  if (notFound) return true;
  return !session && Boolean(error);
}

function SessionUnavailableState({
  notFound,
  error,
  t,
  onBack,
}: {
  notFound: boolean;
  error: string | null;
  t: Translate;
  onBack: () => void;
}) {
  return (
    <div>
      <BackButton label={t("backToSessions")} onBack={onBack} />
      <div className="rounded-xl border border-dashed border-border py-16 text-center text-sm text-muted-foreground">
        {notFound ? t("notFound") : error}
      </div>
    </div>
  );
}

function ThoughtsTabPanel({
  session,
  data,
  locale,
  t,
  onOpen,
  onOpenSettings,
  bankId,
}: {
  bankId: string | null;
  session: Session;
  data: SessionDetailData;
  locale: string;
  t: Translate;
  onOpen: (item: Opened) => void;
  onOpenSettings: () => void;
}) {
  // Off with nothing sent yet: what it would add. Off after some were sent: those stay readable.
  if (!session.settings.thoughts && session.thoughts.length === 0 && bankId) {
    return (
      <ThoughtsOff
        bankId={bankId}
        sessionId={session.session_id}
        onEnabled={data.applySummary}
        onSettings={onOpenSettings}
      />
    );
  }
  return (
    <div className="space-y-4">
      <Pipeline
        session={session}
        t={t}
        locale={locale}
        onOpen={onOpen}
        onJumpToTimeline={scrollToCycles}
      />
      <Cycles
        session={session}
        trace={{
          turns: data.turns,
          focusSeq: null,
          canLoadOlder: data.canLoadOlder,
          canLoadNewer: Boolean(data.range && !data.range.end),
          loading: data.loadingMore,
          onLoad: data.loadMore,
          request: session.request,
          running: data.running,
        }}
        t={t}
        locale={locale}
        onOpen={onOpen}
      />
    </div>
  );
}

function SessionTabContent({
  bankId,
  tab,
  sessionId,
  session,
  data,
  locale,
  t,
  onOpen,
  onSelectTab,
}: {
  bankId: string | null;
  tab: PageTab;
  sessionId: string;
  session: Session;
  data: SessionDetailData;
  locale: string;
  t: Translate;
  onOpen: (item: Opened) => void;
  onSelectTab: (tab: PageTab) => void;
}) {
  if (tab === "trace") {
    return (
      <TraceTabPanel
        sessionId={sessionId}
        request={session.request}
        turns={data.turns}
        focus={data.focus}
        range={data.range}
        canLoadOlder={data.canLoadOlder}
        loadingMore={data.loadingMore}
        running={data.running}
        turnsError={data.turnsError}
        locale={locale}
        t={t}
        onPick={data.jumpTo}
        onLoadMore={data.loadMore}
      />
    );
  }
  if (tab === "thoughts") {
    return (
      <ThoughtsTabPanel
        bankId={bankId}
        session={session}
        data={data}
        locale={locale}
        t={t}
        onOpen={onOpen}
        onOpenSettings={() => onSelectTab("settings")}
      />
    );
  }
  return (
    <div className="space-y-4">
      <FlagsPanel session={session} t={t} onChanged={data.applySummary} />
      <MetadataPanel metadata={session.metadata} t={t} />
    </div>
  );
}

function buildPageTabs(t: Translate, thoughtsEnabled: boolean) {
  return [
    { id: "trace" as const, label: t("tabTrace") },
    { id: "thoughts" as const, label: t("tabThoughts"), off: !thoughtsEnabled },
    { id: "settings" as const, label: t("tabSettings") },
  ];
}

/**
 * One session, read as a story: what was said turn by turn, and, with thoughts on, how
 * Hindsight followed along (each check and each thought, and how every thought was made).
 * `focusSeq` (a search hit) opens it around that turn and marks it.
 */
export function SessionDetail({
  sessionId,
  focusSeq,
  onBack,
}: {
  sessionId: string;
  focusSeq: number | null;
  onBack: () => void;
}) {
  const t = useTranslations("sessionsView");
  const locale = useLocale();
  const { currentBank } = useBank();
  const router = useRouter();
  const [opened, setOpened] = useState<Opened | null>(null);
  const [tab, setTab] = useState<PageTab>("trace");

  const data = useSessionDetailData({ sessionId, focusSeq, currentBank, tab });
  const { session, notFound, error } = data;

  const openDocument = (id: string) =>
    currentBank &&
    router.push(bankRoute(currentBank, `?view=documents&document=${encodeURIComponent(id)}`));

  if (isUnavailable(notFound, session, error)) {
    return <SessionUnavailableState notFound={notFound} error={error} t={t} onBack={onBack} />;
  }

  if (!session) {
    return (
      <div className="flex justify-center py-16">
        <Spinner size="lg" />
      </div>
    );
  }

  return (
    <div>
      <BackButton label={t("backToSessions")} onBack={onBack} />
      <SessionHeader
        session={session}
        now={data.now}
        locale={locale}
        t={t}
        onOpenDocument={openDocument}
      />
      {error && (
        <div className="mb-3 text-xs text-amber-700 dark:text-amber-400">
          {t("pollError", { message: error })}
        </div>
      )}
      {currentBank && (
        <SessionsRidgeline
          bankId={currentBank}
          sessionId={sessionId}
          refreshKey={session.turn_count}
        />
      )}
      <UnderlineTabs
        tabs={buildPageTabs(t, session.settings.thoughts)}
        value={tab}
        onChange={setTab}
        className="mb-4"
      />
      <SessionTabContent
        bankId={currentBank}
        tab={tab}
        sessionId={sessionId}
        session={session}
        data={data}
        locale={locale}
        t={t}
        onOpen={setOpened}
        onSelectTab={setTab}
      />
      <ItemDialog
        sessionId={sessionId}
        opened={opened}
        notes={session.thoughts}
        moments={session.recent_moments ?? []}
        t={t}
        locale={locale}
        onOpen={setOpened}
        onClose={() => setOpened(null)}
        onOpenDocument={openDocument}
      />
    </div>
  );
}
