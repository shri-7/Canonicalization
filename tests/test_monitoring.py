"""Offline import monitoring, publication milestones and preview contracts."""

from io import BytesIO
from unittest.mock import patch

from pypdf import PdfReader

from canon import imports, textbooks
from canon.db import db
from tests.support import Workspace, make_pdf


class MonitoringTests(Workspace):
    def upload(self, *files):
        return self.client.post(
            "/library/1/?monitor=1", data={"books": [(BytesIO(data), name) for name, data in files]}
        )

    def test_processing_uses_pages_and_reserves_commit(self):
        files = [
            ("long.pdf", make_pdf(*[f"Research\nSource passage number {i}." for i in range(9)])),
            ("short.pdf", make_pdf("Short topic\nA different sentence.")),
        ]
        with patch.object(imports._worker, "submit") as submit:
            response = self.upload(*files)
            self.assertEqual(response.status_code, 202)
            token = response.json["id"]
            url = "/library/1/?import=" + token
            self.assertEqual(self.client.get(url).json["state"], "queued")
            self.assertIn(token, self.client.get("/library/1/").text)
            self.assertEqual(self.upload(*files).status_code, 409)
            self.sample()
            self.assertEqual(self.client.get(url.replace("/1/", "/2/")).status_code, 404)
            worker, app, pid, job, payload, process = submit.call_args.args
            readings = []

            def capture(conn, pid, name, data, notify, progress):
                def tracked(*args):
                    progress(*args)
                    readings.append((job["stage"], job["percent"]))

                return process(conn, pid, name, data, notify, tracked)

            worker(app, pid, job, payload, capture)
        self.assertIn(("Reading pages", 75), readings)
        self.assertIn(("Indexing and saving", 91), readings)
        values = [v for _, v in readings]
        self.assertEqual(values, sorted(values))
        self.assertLess(max(values), 100)
        final = self.client.get(url)
        self.assertIn("no-store", final.headers["Cache-Control"])
        self.assertEqual(
            (final.json["state"], final.json["added"], final.json["percent"]), ("ready", 2, 100)
        )
        self.assertIn("Added 2 of 2", self.client.get("/library/1/?finished=" + token).text)
        with patch("canon.imports.monotonic", return_value=float("inf")):
            self.assertEqual(self.client.get(url).status_code, 404)

    def test_partial_failure_duplicate_and_invalid_inputs(self):
        def run_now(func, *args):
            func(*args)

        valid = ("notes.txt", b"A useful note on the properties of triangles.")
        with patch.object(imports._worker, "submit", side_effect=run_now):
            response = self.upload(("blank.pdf", b""), valid, ("damaged.pdf", b"invalid"))
            status = self.client.get("/library/1/?import=" + response.json["id"]).json
            self.assertEqual(status["added"], 1)
            self.assertEqual(len(status["messages"]), 2)
            duplicate = self.upload(valid)
            status = self.client.get("/library/1/?import=" + duplicate.json["id"]).json
            self.assertEqual(status["state"], "failed")
            self.assertIn("already", status["messages"][0])
            self.assertLess(status["percent"], 100)
            self.assertEqual(self.upload().status_code, 400)
        with self.app.app_context():
            self.assertEqual(db().execute("SELECT count(*) FROM sources").fetchone()[0], 1)

    def test_failed_index_rolls_back_and_allows_retry(self):
        with patch.object(imports._worker, "submit", side_effect=lambda f, *args: f(*args)):
            with (
                patch("canon.intake.ensure_project_vectors", side_effect=RuntimeError),
                self.assertLogs(self.app.logger, level="ERROR"),
            ):
                response = self.upload(("file.txt", b"Source text."))
            status = self.client.get("/library/1/?import=" + response.json["id"]).json
            self.assertEqual(status["state"], "failed")
            with self.app.app_context():
                self.assertEqual(db().execute("SELECT count(*) FROM sources").fetchone()[0], 0)
            response = self.upload(("file.txt", b"Source text."))
            self.assertEqual(
                self.client.get("/library/1/?import=" + response.json["id"]).json["added"], 1
            )

    def test_preview_uses_published_pdf_and_is_library_scoped(self):
        root = self.sample()
        path = self.client.post(root + "textbooks/", data={"source": "1"}).location
        self.assertIn("PDF preview", self.client.get(path).text)
        self.assertEqual(self.client.get(path + "?status=1").json["percent"], 100)
        inline = self.client.get(path + "?preview=pdf")
        download = self.client.get(path + "?download=pdf")
        self.assertTrue(inline.headers["Content-Disposition"].startswith("inline"))
        self.assertTrue(download.headers["Content-Disposition"].startswith("attachment"))
        self.assertEqual(download.data, inline.data)
        count = len(PdfReader(BytesIO(download.data)).pages)
        page = self.client.get(path + f"?preview=page&page={count}")
        self.assertEqual(page.headers["X-Page-Count"], str(count))
        self.assertTrue(page.data.startswith(b"\x89PNG"))
        for bad in (0, count + 1, "xyz"):
            self.assertEqual(self.client.get(path + f"?preview=page&page={bad}").status_code, 404)
        for kind in ("page", "pdf"):
            self.assertEqual(
                self.client.get(path.replace("/2/", "/1/") + "?preview=" + kind).status_code, 404
            )

    def test_unfinished_books_and_generation_progress(self):
        root = self.sample()
        with patch("canon.textbooks.run"):
            path = self.client.post(root + "textbooks/", data={"source": "1"}).location
        self.assertIn("book-progress", self.client.get(path).text)
        self.assertEqual(self.client.get(path + "?status=1").json["percent"], 0)
        self.assertEqual(self.client.get(path + "?preview=page").status_code, 409)
        self.assertEqual(self.client.get(path + "?preview=pdf").status_code, 409)
        stages = [
            "Reading source pages",
            "Checking the local index",
            "Grouping concepts",
            "Checking duplicates",
            "Ordering chapters",
            "Training on the selected chapters",
            "Fitting the book to 45 pages · pass 1",
            "Fitting the book to 45 pages · pass 2",
            "Saving the textbook",
        ]
        values = [textbooks.completion("running", stage) for stage in stages]
        self.assertEqual(values, sorted(values))
        self.assertEqual(values[-2], 75)
        self.assertLess(max(values), 100)
        self.assertLess(textbooks.completion("failed", stages[-1]), 100)

    def test_secondary_pdf_preview_links(self):
        root = self.sample()
        url = self.client.post(root + "editions/", data={"source": "1", "mode": "summary"}).location
        self.assertIn("Preview PDF", self.client.get(url).text)
        for path in [url, root + "book.pdf"]:
            preview = self.client.get(path + "?preview=pdf")
            self.assertEqual(preview.mimetype, "application/pdf")
            self.assertTrue(preview.headers["Content-Disposition"].startswith("inline"))
            self.assertGreater(len(PdfReader(BytesIO(preview.data)).pages), 0)
