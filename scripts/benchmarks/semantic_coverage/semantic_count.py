"""Run once on a fresh, dedicated read-only Oracle connection. Return aggregates or fail."""

from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

SQL = Path(__file__).with_name("coverage.sql").read_text()
LIMITS = {"memory_units": 120_000, "memory_links": 500_000}


def _remaining(deadline):
    ms = int((deadline - monotonic()) * 1000)
    if ms < 1:
        raise TimeoutError("Coverage budget exhausted")
    return ms


def _check_groups(rows):
    for row in rows:
        if row[2] != sum(row[3:7]) or row[7] > row[2] - row[3]:
            raise ValueError("Inconsistent coverage groups")
        if row[11] > min(row[3], row[10]) or row[10] - row[11] > row[2] - row[3]:
            raise ValueError("Inconsistent historical counts")


def _check_totals(rows, units):
    _check_groups(rows)
    if sum(row[2] for row in rows) != units or sum(row[8] - row[9] for row in rows):
        raise ValueError("Inconsistent unit or edge totals")


def measure(conn, cutoff: datetime):
    if cutoff.utcoffset() is None:
        raise ValueError("Deployment cutoff requires a time zone")
    instant = cutoff.astimezone(UTC).isoformat(timespec="microseconds")
    deadline = monotonic() + 3
    with conn.cursor() as cur:
        cur.prefetchrows = 10
        conn.call_timeout = _remaining(deadline)
        cur.execute("SET TRANSACTION READ ONLY")
        counts = {}
        for table, cap in LIMITS.items():
            conn.call_timeout = _remaining(deadline)
            cur.execute(f"SELECT /*+ NO_PARALLEL */ COUNT(*) FROM {table} WHERE ROWNUM <= :n", n=cap + 1)
            counts[table] = cur.fetchone()[0]
            if counts[table] > cap:
                raise OverflowError(f"Coverage cap exceeded for {table}")
        conn.call_timeout = _remaining(deadline)
        cur.execute(SQL, cutoff=instant)
        rows = cur.fetchall()
        _remaining(deadline)
        _check_totals(rows, counts["memory_units"])
        return rows
