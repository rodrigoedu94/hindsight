"""Keep unconfirmed Hermes session appends separate from per-turn retains.

Only the sessions endpoint recognizes these message IDs. Replay the original request before
sending newer turns so the server's bounded deduplication window cannot move past it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
import urllib.error
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

logger = logging.getLogger(__name__)


def delivery_refused(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        # A server error can occur after the append committed, while waking the sync.
        return exc.code < 500 and exc.code != 408
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(reason, ConnectionRefusedError)


class SessionRetries:
    def __init__(self, root: Path | None, url: str, api_key: str) -> None:
        # The URL includes bank and session. Never write the endpoint or credentials to disk.
        target = hashlib.sha256(json.dumps([url, api_key]).encode()).hexdigest()
        self._folder = root / target if root else None
        self._pending: deque[Path | bytes] = deque()
        if self._folder:
            self._pending.extend(sorted(self._folder.glob("*.json")))

    def __bool__(self) -> bool:
        return bool(self._pending)

    @staticmethod
    def _write(folder: Path, data: bytes) -> Path:
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        f = tempfile.NamedTemporaryFile(dir=folder, delete=False)
        tmp = Path(f.name)
        try:
            with f:
                f.write(data)
            path = tmp.with_name(f"{time.time_ns()}-{tmp.name}.json")
            os.replace(tmp, path)
            return path
        finally:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)

    def _save(self, data: bytes) -> None:
        if not self._folder:
            return  # thoughts only, including multi-bank fan-out
        try:
            path = self._write(self._folder, data)
        except OSError as exc:
            logger.warning("Hindsight session: retry kept in memory only, could not write to disk: %s", exc)
            self._pending.append(data)
        else:
            self._pending.append(path)
            logger.warning("Hindsight session: saved unconfirmed turn for retry in %s", path)

    @staticmethod
    def _park_rejected(entry: Path | bytes, code: int) -> None:
        # Replaying a permanently invalid request would block every subsequent turn.
        if isinstance(entry, Path):
            parked = entry.replace(entry.with_suffix(".rejected"))
            logger.error("Hindsight session: rejected batch (%d) kept in %s", code, parked)
        else:
            logger.error("Hindsight session: server refused in-memory retry (%d)", code)

    def _retry(self, entry: Path | bytes, send: Callable[[bytes], bool]) -> bool:
        try:
            data = entry.read_bytes() if isinstance(entry, Path) else entry
        except FileNotFoundError:
            return True  # another link already replayed it
        try:
            if not send(data):
                return False
        except urllib.error.HTTPError as exc:
            if exc.code not in (400, 413, 422):
                raise
            self._park_rejected(entry, exc.code)
            return True
        if isinstance(entry, Path):
            entry.unlink(missing_ok=True)
        return True

    def _replay(self, send: Callable[[bytes], bool]) -> bool:
        while self._pending:
            if not self._retry(self._pending[0], send):
                return False
            self._pending.popleft()
        return True

    def submit(self, build: Callable[[], bytes], send: Callable[[bytes], bool]) -> bool:
        """Return False only when the current turn can safely use per-turn retain."""
        try:
            if not self._replay(send):
                return False
        except Exception as exc:
            logger.warning("Hindsight session: previous turn still unconfirmed: %s", exc)
            self._save(build())
            return True

        data = build()
        uncertain = False
        for _ in range(2):
            try:
                if send(data):
                    return True
                break  # unsupported
            except Exception as exc:
                uncertain |= not delivery_refused(exc)
                logger.warning("Hindsight session: turn append failed: %s", exc)
        # A refusal on the second attempt cannot rule out success on the first.
        if uncertain:
            self._save(data)
        return uncertain
