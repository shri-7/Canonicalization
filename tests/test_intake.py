from io import BytesIO

from canon.db import db
from canon.intake import parse_pdf
from tests.support import Workspace, make_pdf


class IntakeTests(Workspace):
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
