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

    def test_single_library_and_legacy_navigation(self):
        self.assertEqual(self.client.get("/").location, "/library/1/")
        self.assertEqual(self.client.post("/projects", data={"name": "Physics"}).status_code, 404)
        self.assertEqual(self.client.post("/sample").status_code, 404)
        first = self.client.get("/", follow_redirects=True).text
        self.assertNotIn("Other saved libraries", first)
        self.assertNotIn("project", first.lower())
        self.sample()
        self.assertEqual(self.client.get("/").location, "/library/2/")
        for page in ("", "search", "curriculum", "team"):
            self.assertEqual(self.client.get("/projects/2/" + page).status_code, 200)
        self.assertEqual(self.client.get("/projects/999/").status_code, 404)
        self.assertEqual(self.client.get("/library/999/").status_code, 404)

    def test_legacy_libraries_remain_accessible_but_separate(self):
        with self.app.app_context(), db() as conn:
            conn.execute("UPDATE projects SET name='My first project' WHERE id=1")
            add_source(conn, 1, kind="book", title="Physics", digest="physics", page_count=1,
                       passages=[Passage(1, "Gravity", "Mass attracts other mass.")])
        self.sample()
        latest = self.client.get("/", follow_redirects=True)
        self.assertIn('href="/library/1/"', latest.text)
        self.assertNotIn('My first project', latest.text)
        self.assertNotIn('Mass attracts', self.client.get('/library/2/search?q=gravity').text)
        self.assertIn('Mass attracts', self.client.get('/library/1/search?q=gravity').text)

    def test_reader_navigation_and_old_team_bookmarks(self):
        path = self.sample()
        for suffix in ('', 'search?q=retrieval', 'curriculum', 'editions/'):
            with self.subTest(suffix=suffix):
                page = self.client.get(path + suffix)
                self.assertEqual(page.status_code, 200)
                for term in ('>Library</a>', '>Search</a>', '>Lessons</a>', '>My books</a>'):
                    self.assertIn(term, page.text)
                self.assertNotIn("project", page.text.lower())
                self.assertNotIn("kaggle", page.text.lower())
                for term in ('Copy Codex', '/team"', 'gpu-test', 'pip install', 'Sync search index',
                             'Checking Kaggle', 'BM25', 'Hybrid search', '% match', 'GitHub'):
                    self.assertNotIn(term, page.text)
        self.assertIn('Your library', self.client.get('/projects/2/team').text)
