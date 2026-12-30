import random
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from semantic_count import LIMITS, SQL, measure

REFERENCE = Path(__file__).with_name("reference.sql").read_text()


class CoverageTest(unittest.TestCase):
    def test_equivalence(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE dual(dummy);
            INSERT INTO dual VALUES(1);
            CREATE TABLE memory_units(id PRIMARY KEY, bank_id, fact_type, embedding);
            CREATE TABLE memory_links(from_unit_id, to_unit_id, link_type, bank_id);
        """)
        for seed in range(259):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                db.execute("DELETE FROM memory_links")
                db.execute("DELETE FROM memory_units")
                types = ["world", "experience", "observation", "unknown"]
                db.executemany(
                    "INSERT INTO memory_units VALUES(?,?,?,?)",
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
                self.assertEqual(db.execute(SQL).fetchall(), db.execute(REFERENCE).fetchall())

    def test_caps(self):
        for units, links in ((120001, 0), (1, 500001)):
            conn = MagicMock()
            cur = conn.cursor.return_value.__enter__.return_value
            cur.fetchone.side_effect = [(units,), (links,)]
            with self.assertRaises(OverflowError):
                measure(conn)
            cur.fetchall.assert_not_called()

    def test_deadline_includes_fetch(self):
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        cur.fetchone.side_effect = [(cap,) for cap in LIMITS.values()]
        with patch("semantic_count.monotonic", side_effect=[0, 0, 0.1, 0.2, 1, 3.1]), self.assertRaises(TimeoutError):
            measure(conn)
        cur.fetchall.assert_called_once()
        self.assertEqual(conn.call_timeout, 2000)


if __name__ == "__main__":
    unittest.main()
