from io import BytesIO

from canon.curriculum import build
from canon.db import db
from canon.intake import parse_pdf
from canon.search import retrieve
from tests.support import Workspace, make_pdf


class IntakeTests(Workspace):
    def test_pdf_citations_survive_search_and_curriculum_export(self):
        """Check the same source pages across intake, retrieval and lesson export."""
        first = make_pdf("Spacing\nReview daily.", "",
                         "Retrieval Practice\nRecall the lighthouse from memory.")
        second = make_pdf("", "Retrieval Practice\nRecall the compass from memory.")
        response = self.client.post("/projects/1/", data={"books": [
            (BytesIO(first), "Atlas.pdf"), (BytesIO(second), "Voyage.pdf")
        ]}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        with self.app.app_context():
            conn = db()
            for term, source, page in [("lighthouse", "Atlas", 3), ("compass", "Voyage", 2)]:
                hits = retrieve(conn, 1, term)
                self.assertEqual([(h["title"], h["page_no"]) for h in hits
                                  if term in h["body"]], [(source, page)])
            with conn:
                build(conn, 1)
            evidence = conn.execute(
                """SELECT s.title, p.page_no, s.project_id FROM evidence e
                   JOIN lessons l ON l.id=e.lesson_id
                   JOIN passages p ON p.id=e.passage_id
                   JOIN sources s ON s.id=p.source_id WHERE l.project_id=?""", (1,))
            self.assertCountEqual([tuple(row) for row in evidence],
                                  [("Atlas", 1, 1), ("Atlas", 3, 1), ("Voyage", 2, 1)])
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])

        exported = self.client.get("/projects/1/curriculum.md")
        self.assertEqual(exported.status_code, 200)
        citations = [line for line in exported.text.splitlines() if line.startswith("- ")]
        self.assertCountEqual(citations, ["- Atlas · p. 1", "- Atlas · p. 3", "- Voyage · p. 2"])

    def test_pages_and_duplicate_upload(self):
        data = make_pdf("", "Spacing\nStudy across several days")
        for _ in range(2):
            result = self.client.post("/projects/1/", data={"books": (BytesIO(data), "guide.pdf")},
                                      follow_redirects=True)
            self.assertEqual(result.status_code, 200)
        with self.app.app_context():
            self.assertEqual(db().execute("SELECT count(*) FROM sources").fetchone()[0], 1)
            row = db().execute("SELECT * FROM passages").fetchone()
            self.assertEqual(row["page_no"], 2)
            self.assertIn("several days", row["body"])

    def test_running_edges_and_physical_pages(self):
        data = make_pdf("Study Guide\nFirst Steps\nRead the Study Guide carefully.\nPage 1",
                        "", "Study   Guide\nRecall\nReview the previous lesson.\nPage 3")
        count, chunks = parse_pdf(data)
        self.assertEqual(count, 3)
        self.assertEqual([(p.page_no, p.heading, p.body) for p in chunks], [
            (1, "First Steps", "First Steps Read the Study Guide carefully."),
            (3, "Recall", "Recall Review the previous lesson.")])
        result = self.client.post("/projects/1/", data={"books": (BytesIO(data), "guide.pdf")},
                                  follow_redirects=True)
        self.assertIn(b"1 skipped (no selectable text)", result.data)

    def test_short_pages_and_chapter_titles(self):
        _, chunks = parse_pdf(make_pdf("Chapter 1\nAlpha", "Chapter 1\nBeta"))
        self.assertEqual([p.heading for p in chunks], ["Chapter 1", "Chapter 1"])
        _, chunks = parse_pdf(make_pdf("Echo", "Echo"))
        self.assertEqual([p.body for p in chunks], ["Echo", "Echo"])

    def test_bad_pdf(self):
        for data in (b"not a PDF", make_pdf("")):
            with self.assertRaises(ValueError):
                parse_pdf(data)

    def test_running_edges_and_chapters(self):
        data = make_pdf(
            "Research handbook\nChapter 1\nSpacing\nStudy over time.\nHandbook | 1",
            "Research handbook\nResearch handbook\nThis is body text.\nHandbook | 2",
            "",
            "Research handbook\nChapter 2\nRecall\nTest your memory.\nHandbook | 4",
        )
        response = self.client.post("/projects/1/", data={"books": (BytesIO(data), "Notes.pdf")},
                                    follow_redirects=True)
        self.assertIn(b"skipped 1 page", response.data)
        with self.app.app_context():
            rows = db().execute("SELECT * FROM passages ORDER BY position").fetchall()
            self.assertEqual([r["page_no"] for r in rows], [1, 2, 4])
            self.assertIn("Spacing", rows[0]["heading"])
            self.assertIn("Recall", rows[2]["heading"])
            self.assertNotIn("Research handbook", rows[0]["body"])
            self.assertIn("Research handbook", rows[1]["body"])
            self.assertNotIn("Handbook |", rows[-1]["body"])
            hit = db().execute("SELECT p.page_no FROM passage_index f JOIN passages p "
                               "ON p.id=f.rowid WHERE passage_index MATCH 'memory'").fetchone()
            self.assertEqual(hit[0], 4)

    def test_two_sections_on_one_page_and_continuation(self):
        count, chunks = parse_pdf(make_pdf(
            "1.1 Study\nReview with examples.\n1.2 Practice\nUse spaced sessions.",
            "and check your progress every week."))
        self.assertEqual(count, 2)
        self.assertEqual([p.heading for p in chunks], ["1.1 Study", "1.2 Practice", "1.2 Practice"])
        self.assertEqual(chunks[-1].page_no, 2)

    def test_short_documents_retain_text_and_numbered_chapters(self):
        _, chunks = parse_pdf(make_pdf("Chapter 1\nPractice.", "Chapter 2\nPractice."))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1].heading, "Chapter 2")
        self.assertIn("Practice.", chunks[0].body)
