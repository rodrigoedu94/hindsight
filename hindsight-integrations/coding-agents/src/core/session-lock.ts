import { closeSync, fstatSync, futimesSync, openSync, rmSync, statSync } from "node:fs";
import { dirname } from "node:path";
import { acquireLease, LEASE_HEARTBEAT_MS, releaseLease } from "./survey-lease";
import { sleep } from "./util";

const STALE_MS = 60_000;

function stale(path: string): boolean {
  const file = statSync(path, { throwIfNoEntry: false });
  return !!file && Date.now() - file.mtimeMs > STALE_MS;
}

/** Keep session.lock compatible with older hooks. Serialize competing stale-lock
 * cleanups and re-check the age so a second reclaimer cannot remove the winner. */
function reclaim(path: string): void {
  if (!stale(path)) return;
  const guard = acquireLease(dirname(path), "session-recovery");
  if (!guard) return;
  try {
    if (stale(path)) rmSync(path, { force: true });
  } finally {
    releaseLease(guard);
  }
}

function claim(path: string): number | undefined {
  try {
    return openSync(path, "wx", 0o600);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    reclaim(path);
  }
}

/** The open descriptor pins this generation even if another owner replaces the path.
 * A delayed heartbeat can only touch our own file. */
function hold(path: string, fd: number) {
  const owner = fstatSync(fd, { bigint: true });
  const ownsPath = () => {
    const current = statSync(path, { bigint: true, throwIfNoEntry: false });
    return current?.ino === owner.ino && current.dev === owner.dev;
  };
  const refresh = () => {
    const now = new Date();
    futimesSync(fd, now, now);
  };
  const timer = setInterval(() => {
    try {
      refresh();
    } catch {
      // Check synchronously before the next send or checkpoint.
    }
  }, LEASE_HEARTBEAT_MS);
  timer.unref();
  return {
    check() {
      if (!ownsPath()) throw new Error("Session lock ownership lost");
      refresh();
    },
    release() {
      clearInterval(timer);
      try {
        if (ownsPath()) rmSync(path, { force: true });
      } finally {
        closeSync(fd);
      }
    },
  };
}

export async function sessionLock(path: string, waitMs: number) {
  const deadline = Date.now() + waitMs;
  for (;;) {
    const fd = claim(path);
    if (fd !== undefined) return hold(path, fd);
    if (Date.now() >= deadline) return;
    await sleep(50);
  }
}
