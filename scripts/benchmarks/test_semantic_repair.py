"""Rehearse one frozen ANN proposal on fictitious data only. No Oracle connection."""

import sqlite3
import unittest

FIXTURE = """
CREATE TABLE units(id INTEGER PRIMARY KEY, bank TEXT, kind TEXT, has_vector INTEGER);
INSERT INTO units VALUES (1,'a','world',1), (2,'a','world',1), (3,'a','world',1),
    (4,'a','world',1), (5,'b','world',1), (6,'a','experience',1), (7,'a','world',0);
CREATE TABLE links(
    version INTEGER PRIMARY KEY AUTOINCREMENT, src INTEGER, dst INTEGER, kind TEXT, weight REAL,
    UNIQUE(src,dst,kind));
INSERT INTO links(src,dst,kind,weight) VALUES (1,1,'semantic',1), (1,2,'temporal',0.5);
CREATE TABLE proposed(src INTEGER, dst INTEGER, weight REAL);
INSERT INTO proposed VALUES (1,1,1), (1,2,0.9), (1,2,0.9), (1,5,0.9),
    (2,1,0.9), (3,6,0.9), (3,4,0.95), (4,7,0.8);
CREATE TABLE pending(id INTEGER PRIMARY KEY);
INSERT INTO pending VALUES (1),(2),(3),(4);
CREATE TABLE journal(version INTEGER PRIMARY KEY, src INTEGER, dst INTEGER, weight REAL);
CREATE VIEW candidates AS
    SELECT DISTINCT p.src,p.dst,p.weight FROM proposed p
    JOIN pending q ON q.id=p.src
    JOIN units a ON a.id=p.src JOIN units b ON b.id=p.dst
    WHERE a.id<>b.id AND a.bank=b.bank AND a.kind=b.kind AND a.has_vector AND b.has_vector
      AND NOT EXISTS (SELECT 1 FROM links l WHERE l.kind='semantic' AND l.src=p.src AND l.dst=p.dst);
"""


def apply_batch(db, size):
    with db:
        seeds = db.execute("SELECT id FROM pending ORDER BY id LIMIT ?", (size,)).fetchall()
        for (seed,) in seeds:
            rows = db.execute("SELECT * FROM candidates WHERE src=?", (seed,)).fetchall()
            for edge in rows:
                inserted = db.execute(
                    "INSERT INTO links(src,dst,kind,weight) VALUES (?,?,'semantic',?) "
                    "ON CONFLICT DO NOTHING RETURNING version,src,dst,weight",
                    edge,
                ).fetchone()
                if inserted:
                    db.execute("INSERT INTO journal VALUES (?,?,?,?)", inserted)
            db.execute("DELETE FROM pending WHERE id=?", (seed,))
    return len(seeds)


def undo(db):
    with db:
        db.execute("""DELETE FROM links WHERE kind='semantic' AND (version,src,dst,weight)
                      IN (SELECT version,src,dst,weight FROM journal)""")
        db.execute("DELETE FROM pending")


class RepairTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(FIXTURE)

    def links(self):
        return self.db.execute("SELECT * FROM links ORDER BY version").fetchall()

    def test_resume_repeat_and_undo(self):
        db = self.db
        original = self.links()
        self.assertEqual(db.execute("SELECT COUNT(*) FROM candidates").fetchone(), (3,))
        self.assertEqual(self.links(), original)
        self.assertEqual(apply_batch(db, 2), 2)
        db.execute("INSERT INTO links(src,dst,kind,weight) VALUES (3,4,'semantic',0.8)")
        db.commit()
        self.assertEqual(apply_batch(db, 2), 2)
        self.assertEqual(apply_batch(db, 2), 0)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM journal").fetchone(), (2,))
        self.assertEqual(len(self.links()), 5)
        undo(db)
        undo(db)
        self.assertEqual(self.links(), original + [(5, 3, 4, "semantic", 0.8)])

    def test_interruption_before_checkpoint(self):
        db = self.db
        db.execute("CREATE TRIGGER fail BEFORE DELETE ON pending BEGIN SELECT RAISE(ABORT,'stop'); END")
        before = self.links()
        with self.assertRaises(sqlite3.IntegrityError):
            apply_batch(db, 1)
        self.assertEqual(self.links(), before)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM journal").fetchone(), (0,))
        db.execute("DROP TRIGGER fail")
        self.assertEqual(apply_batch(db, 4), 4)
        self.assertEqual(len(self.links()), 5)

    def test_undo_preserves_modified_and_recreated_links(self):
        db = self.db
        apply_batch(db, 4)
        db.executescript("""
            UPDATE links SET weight=0.7 WHERE src=1 AND dst=2 AND kind='semantic';
            DELETE FROM links WHERE src=2 AND dst=1;
            INSERT INTO links(src,dst,kind,weight) VALUES (2,1,'semantic',0.9);
        """)
        undo(db)
        self.assertEqual(len(self.links()), 4)
        self.assertEqual(self.links()[-1][1:], (2, 1, "semantic", 0.9))


if __name__ == "__main__":
    unittest.main()
