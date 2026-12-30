import random
import sqlite3
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

from semantic_count import LIMITS, SQL, measure

REFERENCE = Path(__file__).with_name("reference.sql").read_text()
CUTOFF = datetime(2026, 1, 1, tzinfo=UTC)


class CoverageTest(unittest.TestCase):
    def test_only_old_units_count_but_either_endpoint_can_be_new(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.create_function("TO_TIMESTAMP_TZ", 2, lambda value, fmt: value)
        db.executescript("""
            CREATE TABLE memory_units(id PRIMARY KEY, bank_id, fact_type, embedding, created_at);
            CREATE TABLE memory_links(from_unit_id, to_unit_id, link_type, bank_id);
            INSERT INTO memory_units VALUES (1,'a','world',1,1), (2,'a','world',1,1),
                (3,'a','world',1,1), (4,'a','world',1,2), (5,'a','world',1,3), (6,'a','world',1,3);
            INSERT INTO memory_links VALUES (4,1,'semantic',NULL), (2,5,'semantic','a'), (3,3,'semantic','a');
        """)
        rows = db.execute(SQL, {"cutoff": 2}).fetchall()
        self.assertEqual(rows, [("world", 1, 6, 2, 2, 2, 0, 2, 2, 2, 3, 1)])

    def test_reject_naive_cutoff_before_query(self):
        conn = MagicMock()
        with self.assertRaises(ValueError):
            measure(conn, CUTOFF.replace(tzinfo=None))
        conn.cursor.assert_not_called()

    def test_equivalence(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.create_function("TO_TIMESTAMP_TZ", 2, lambda value, fmt: value)
        db.executescript("""
            CREATE TABLE memory_units(id PRIMARY KEY, bank_id, fact_type, embedding, created_at DEFAULT 1);
            CREATE TABLE memory_links(from_unit_id, to_unit_id, link_type, bank_id);
        """)
        for seed in range(259):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                db.execute("DELETE FROM memory_links")
                db.execute("DELETE FROM memory_units")
                types = ["world", "experience", "observation", "unknown"]
                db.executemany(
                    "INSERT INTO memory_units(id,bank_id,fact_type,embedding) VALUES(?,?,?,?)",
                    [(i, rng.choice("ab"), rng.choice(types), rng.choice([None, 1])) for i in range(seed % 31)],
                )
                db.executemany(
                    "INSERT INTO memory_links VALUES(?,?,?,?)",
                    [
                        (
                            rng.randrange(32),
                            rng.randrange(32),
                            rng.choice(["semantic", "temporal"]),
                            rng.choice(["a", "b", None]),
                        )
                        for _ in range(seed)
                    ],
                )
                expected = [row + (row[2], row[3]) for row in db.execute(REFERENCE)]
                self.assertEqual(db.execute(SQL, {"cutoff": 2}).fetchall(), expected)

    def test_caps(self):
        for units, links in ((120001, 0), (1, 500001)):
            conn = MagicMock()
            cur = conn.cursor.return_value.__enter__.return_value
            cur.fetchone.side_effect = [(units,), (links,)]
            with self.assertRaises(OverflowError):
                measure(conn, CUTOFF)
            cur.fetchall.assert_not_called()

    def test_deadline_includes_fetch(self):
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        cur.fetchone.side_effect = [(cap,) for cap in LIMITS.values()]
        with patch("semantic_count.monotonic", side_effect=[0, 0, 0.1, 0.2, 1, 3.1]), self.assertRaises(TimeoutError):
            measure(conn, CUTOFF)
        cur.fetchall.assert_called_once()
        self.assertEqual(conn.call_timeout, 2000)


if __name__ == "__main__":
    unittest.main()
