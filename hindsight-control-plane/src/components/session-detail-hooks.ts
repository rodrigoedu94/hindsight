"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type MutableRefObject,
  type SetStateAction,
} from "react";
import { client, type SessionDetail as Session, type SessionTurn } from "@/lib/api";
import { useBank } from "@/lib/bank-context";
import { mergeTurns, MOMENT_AFTER, MOMENT_BEFORE, type LoadedRange } from "@/lib/sessions";
import {
  errorText,
  isNotFoundError,
  isSeqInRange,
  isSessionRunning,
  mergeLoadedRange,
  MOMENT_TURNS_MAX,
  moreFetchBounds,
  nextFetchBounds,
  REFRESH_MS,
  shouldFollowSession,
  type MomentTurns,
  type PageTab,
} from "./session-detail-model";

const NO_MOMENT: MomentTurns = { turns: [], failed: false };
const EMPTY_RANGE: LoadedRange = { lo: 1, hi: 0, start: true, end: true };

async function fetchTurnsRange(params: {
  bank: string;
  sessionId: string;
  from: number;
  to: number;
}): Promise<SessionTurn[]> {
  const { bank, sessionId, from, to } = params;
  const page = await client.getSessionTurns(bank, sessionId, {
    fromSeq: from,
    toSeq: to,
    limit: to - from + 1,
  });
  return page.items;
}

function useSessionPolling(follow: boolean, load: () => Promise<void>) {
  useEffect(() => {
    if (!follow) return;
    const onVisible = () => {
      if (document.visibilityState === "visible") load();
    };
    const id = window.setInterval(onVisible, REFRESH_MS);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [follow, load]);
}

function canScrollFocus(focus: number | null, scrolled: boolean, tab: PageTab): boolean {
  if (focus === null) return false;
  return !scrolled && tab === "trace";
}

function useFocusScroll(params: {
  focus: number | null;
  turns: SessionTurn[];
  tab: PageTab;
  scrolledRef: MutableRefObject<boolean>;
}) {
  const { focus, turns, tab, scrolledRef } = params;
  useEffect(() => {
    if (!canScrollFocus(focus, scrolledRef.current, tab)) return;
    const matches = [...document.querySelectorAll<HTMLElement>(`[data-seq="${focus}"]`)];
    const visible = matches.find((el) => el.offsetParent !== null);
    if (!visible) return;
    visible.scrollIntoView({ block: "center" });
    scrolledRef.current = true;
  }, [focus, turns, tab, scrolledRef]);
}

type RangeUpdater = (updater: (r: LoadedRange | null) => LoadedRange | null) => void;

function useTurnsSync(params: {
  sessionId: string;
  focus: number | null;
  requestRef: MutableRefObject<number>;
  rangeRef: MutableRefObject<LoadedRange | null>;
  updateRange: RangeUpdater;
  setTurns: Dispatch<SetStateAction<SessionTurn[]>>;
  setTurnsError: Dispatch<SetStateAction<string | null>>;
}) {
  const { sessionId, focus, requestRef, rangeRef, updateRange, setTurns, setTurnsError } = params;
  return useCallback(
    async (bank: string, detail: Session, req: number) => {
      const bounds = nextFetchBounds({
        range: rangeRef.current,
        turnCount: detail.turn_count,
        focus,
      });
      if (!bounds) return;
      if (bounds.to < bounds.from) {
        updateRange(() => EMPTY_RANGE);
        return;
      }
      try {
        const items = await fetchTurnsRange({ bank, sessionId, ...bounds });
        if (req !== requestRef.current) return;
        setTurns((prev) => mergeTurns(prev, items));
        updateRange((cur) =>
          mergeLoadedRange(cur, { ...bounds, items, turnCount: detail.turn_count })
        );
        setTurnsError(null);
      } catch (e) {
        if (req === requestRef.current) setTurnsError(errorText(e));
      }
    },
    [focus, rangeRef, requestRef, sessionId, setTurns, setTurnsError, updateRange]
  );
}

function hasLoadMorePrereqs(params: {
  currentBank: string | null;
  session: Session | null;
  currentRange: LoadedRange | null;
  loadingMore: "older" | "newer" | null;
}): boolean {
  if (!params.currentBank || !params.session) return false;
  return Boolean(params.currentRange) && !params.loadingMore;
}

function useLoadMoreTurns(params: {
  currentBank: string | null;
  session: Session | null;
  sessionId: string;
  rangeRef: MutableRefObject<LoadedRange | null>;
  loadingMore: "older" | "newer" | null;
  setLoadingMore: Dispatch<SetStateAction<"older" | "newer" | null>>;
  setTurns: Dispatch<SetStateAction<SessionTurn[]>>;
  updateRange: RangeUpdater;
  setTurnsError: Dispatch<SetStateAction<string | null>>;
}) {
  const {
    currentBank,
    session,
    sessionId,
    rangeRef,
    loadingMore,
    setLoadingMore,
    setTurns,
    updateRange,
    setTurnsError,
  } = params;

  return useCallback(
    async (dir: "older" | "newer") => {
      const currentRange = rangeRef.current;
      if (!hasLoadMorePrereqs({ currentBank, session, currentRange, loadingMore })) return;
      const bounds = moreFetchBounds({ range: currentRange!, turnCount: session!.turn_count, dir });
      if (!bounds) return;
      setLoadingMore(dir);
      try {
        const items = await fetchTurnsRange({ bank: currentBank!, sessionId, ...bounds });
        setTurns((prev) => mergeTurns(prev, items));
        updateRange((cur) =>
          mergeLoadedRange(cur, { ...bounds, items, turnCount: session!.turn_count, dir })
        );
      } catch (e) {
        setTurnsError(errorText(e));
      } finally {
        setLoadingMore(null);
      }
    },
    [
      currentBank,
      loadingMore,
      rangeRef,
      session,
      sessionId,
      setLoadingMore,
      setTurns,
      setTurnsError,
      updateRange,
    ]
  );
}

function useSessionLoader(params: {
  currentBank: string | null;
  sessionId: string;
  requestRef: MutableRefObject<number>;
  syncTurns: (bank: string, detail: Session, req: number) => Promise<void>;
  setSession: Dispatch<SetStateAction<Session | null>>;
  setNotFound: Dispatch<SetStateAction<boolean>>;
  setError: Dispatch<SetStateAction<string | null>>;
  setNow: Dispatch<SetStateAction<number>>;
}) {
  const {
    currentBank,
    sessionId,
    requestRef,
    syncTurns,
    setSession,
    setNotFound,
    setError,
    setNow,
  } = params;

  return useCallback(async () => {
    if (!currentBank) return;
    const req = ++requestRef.current;
    try {
      const detail = await client.getSession(currentBank, sessionId);
      if (req !== requestRef.current) return;
      setSession(detail);
      setError(null);
      setNow(Date.now());
      await syncTurns(currentBank, detail, req);
    } catch (e) {
      if (req !== requestRef.current) return;
      if (isNotFoundError(e)) setNotFound(true);
      else setError(errorText(e));
    }
  }, [currentBank, requestRef, sessionId, setError, setNotFound, setNow, setSession, syncTurns]);
}

export function useSessionDetailData(params: {
  sessionId: string;
  focusSeq: number | null;
  currentBank: string | null;
  tab: PageTab;
}) {
  const { sessionId, focusSeq, currentBank, tab } = params;
  const [session, setSession] = useState<Session | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [focus, setFocus] = useState<number | null>(focusSeq);
  const [turns, setTurns] = useState<SessionTurn[]>([]);
  const [range, setRange] = useState<LoadedRange | null>(null);
  const [turnsError, setTurnsError] = useState<string | null>(null);
  const [loadingMore, setLoadingMore] = useState<"older" | "newer" | null>(null);

  const requestRef = useRef(0);
  const rangeRef = useRef<LoadedRange | null>(null);
  const scrolledRef = useRef(false);

  const updateRange = useCallback<RangeUpdater>((updater) => {
    rangeRef.current = updater(rangeRef.current);
    setRange(rangeRef.current);
  }, []);

  const syncTurns = useTurnsSync({
    sessionId,
    focus,
    requestRef,
    rangeRef,
    updateRange,
    setTurns,
    setTurnsError,
  });

  const load = useSessionLoader({
    currentBank,
    sessionId,
    requestRef,
    syncTurns,
    setSession,
    setNotFound,
    setError,
    setNow,
  });

  const loadMore = useLoadMoreTurns({
    currentBank,
    session,
    sessionId,
    rangeRef,
    loadingMore,
    setLoadingMore,
    setTurns,
    updateRange,
    setTurnsError,
  });

  useEffect(() => {
    load();
  }, [load]);

  useSessionPolling(shouldFollowSession(session, now), load);
  useFocusScroll({ focus, turns, tab, scrolledRef });

  const jumpTo = useCallback(
    (seq: number) => {
      scrolledRef.current = false;
      if (!isSeqInRange(rangeRef.current, seq)) {
        updateRange(() => null);
        setTurns([]);
      }
      setFocus(seq);
    },
    [updateRange]
  );

  const applySummary = useCallback((summary: Partial<Session>) => {
    setSession((prev) => (prev ? { ...prev, ...summary } : prev));
  }, []);

  return {
    session,
    notFound,
    error,
    now,
    focus,
    turns,
    range,
    turnsError,
    loadingMore,
    running: isSessionRunning(session, now),
    canLoadOlder: Boolean(range && !range.start),
    loadMore,
    jumpTo,
    applySummary,
  };
}

export type SessionDetailData = ReturnType<typeof useSessionDetailData>;

export function useMomentTurns(
  sessionId: string,
  turnSeq: number | null | undefined,
  fromSeq?: number | null
): MomentTurns | null {
  const { currentBank } = useBank();
  const [data, setData] = useState<MomentTurns | null>(null);

  useEffect(() => {
    if (!currentBank || turnSeq == null) return;
    let live = true;
    const from = Math.max(
      1,
      turnSeq - MOMENT_TURNS_MAX,
      Math.min(fromSeq ?? turnSeq, turnSeq - MOMENT_BEFORE)
    );
    const to = turnSeq + MOMENT_AFTER;
    fetchTurnsRange({ bank: currentBank, sessionId, from, to }).then(
      (items) => live && setData({ turns: items, failed: false }),
      () => live && setData({ turns: [], failed: true })
    );
    return () => {
      live = false;
    };
  }, [currentBank, sessionId, turnSeq, fromSeq]);

  return turnSeq == null ? NO_MOMENT : data;
}
