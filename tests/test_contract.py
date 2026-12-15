import sqlite3

from canon import create_app
from canon.db import Passage, add_source, db
from tests.support import Workspace


class ContractTests(Workspace):
    def test_persistence_and_indexes(self):
        self.sample()
        with create_app(self.config).app_context():
            conn = db()
            self.assertEqual(conn.execute("SELECT count(*) FROM sources").fetchone()[0], 2)
            conn.execute("INSERT INTO passage_index(passage_index,rank) VALUES('integrity-check',1)")
            self.assertFalse(conn.execute("PRAGMA foreign_key_check").fetchall())
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)

    def test_evidence_and_invalidation(self):
        self.sample()
        with self.app.app_context():
            conn = db()
            with conn:
                add_source(conn, 1, kind="book", title="A", digest="test",
                           page_count=1, passages=[Passage(1, "X", "Reading")])
            with self.assertRaises(sqlite3.IntegrityError), conn:
                conn.execute("INSERT INTO evidence SELECT min(l.id),max(p.id) FROM lessons l, passages p")
            with conn:
                add_source(conn, 2, kind="book", title="B", digest="test",
                           page_count=1, passages=[Passage(1, "Y", "Study")])
            self.assertEqual(conn.execute("SELECT count(*) FROM lessons").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT count(*) FROM evidence").fetchone()[0], 0)

    def test_project_and_navigation(self):
        response = self.client.post("/projects", data={"name": "Physics"}, follow_redirects=True)
        self.assertIn(b"Physics", response.data)
        for page in ("", "search", "curriculum", "team"):
            self.assertEqual(self.client.get("/projects/2/" + page).status_code, 200)
        self.assertEqual(self.client.get("/projects/999/").status_code, 404)
