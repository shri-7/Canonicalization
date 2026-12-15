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

    def test_bad_pdf(self):
        for data in (b"not a PDF", make_pdf("")):
            with self.assertRaises(ValueError):
                parse_pdf(data)
