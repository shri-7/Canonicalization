from contextlib import closing
from io import BytesIO
import os
import sqlite3
from unittest.mock import patch

from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas

from canon import create_app, documents, embeddings
from canon.db import Passage, add_source, db
from canon.canonical import assemble
from .support import Workspace, make_pdf
from .evaluate_textbook import evaluate, generate, stress_pairs, upload
from .textbook_fixture import corpus, FACTS


def metrics(w):
    path, pdf = generate(w.client)
    with w.app.app_context():
        return evaluate(db(), path, pdf)


@patch("canon.documents.shutil.which", return_value=None)
class TextbookTests(Workspace):
    def test_complete_book_and_page_citations(self, _):
        upload(self.client, corpus())
        path, pdf = generate(self.client)
        report = self.client.get(path).text
        self.assertIn("OCR unavailable", report)
        self.assertIn("Explicit prerequisite", report)
        self.assertIn("Same definition", report)
        self.assertIn("w_next = w - rate * gradient", report)
        self.assertIn("Trial | Rate", report)
        with self.app.app_context():
            c = db()
            m = evaluate(c, path, pdf)
            self.assertFalse(c.execute("PRAGMA foreign_key_check").fetchall())
            self.assertEqual(
                c.execute("SELECT count(*) FROM book_ledger WHERE disposition='conflicting'").fetchone()[0],
                4,
            )
            self.assertEqual(
                c.execute(
                    "SELECT count(*) FROM book_ledger WHERE part=2 AND concept<>'Pollination'"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                c.execute("""SELECT count(*) FROM block_chunks x JOIN content_blocks b ON b.id=x.block
               JOIN passages p ON p.id=x.passage WHERE substr(b.normalized,x.start_char+1,x.end_char-x.start_char)<>p.body""").fetchone()[
                    0
                ],
                0,
            )
        self.assertEqual(m["page_status"], dict(text=5, visual=1))
        self.assertEqual(m["blocks"], m["ledger"])
        self.assertEqual(m["unique_facts"], (19, 19))
        self.assertEqual(m["correct_citations"], (19, 19))
        self.assertEqual(m["duplicate_tp_predicted_gold"], (2, 2, 2))
        self.assertEqual(m["concept_tp_predicted_gold"], (6, 6, 6))
        self.assertEqual(m["ordered_edges"], 2)
        self.assertEqual(m["differing_claims"], 4)
        self.assertEqual(m["unique_visuals"], 2)
        self.assertEqual(m["image_objects"], 4)
        self.assertEqual(
            m["chapter_order"], ["Derivatives", "Gradient Descent", "Neural Networks", "Pollination"]
        )
        self.assertIn("Contents", PdfReader(BytesIO(pdf)).pages[0].extract_text())

    def test_shuffled_upload_and_repeated_files(self, _):
        files = dict(reversed(list(corpus().items())))
        upload(self.client, files)
        upload(self.client, files)
        m = metrics(self)
        self.assertEqual(m["physical_pages"], 6)
        self.assertEqual(m["unique_visuals"], 2)
        self.assertEqual(m["merged"], 4)
        self.assertEqual(m["correct_citations"], (19, 19))
        self.assertEqual(
            m["chapter_order"], ["Derivatives", "Gradient Descent", "Neural Networks", "Pollination"]
        )

    def test_selection_legacy_access_and_cascade(self, _):
        upload(self.client, corpus())
        path, pdf = generate(self.client, ("1", "2"))
        self.assertNotIn("Pollination", self.client.get(path).text)
        self.assertNotIn("Field Notes", "".join(p.extract_text() for p in PdfReader(BytesIO(pdf)).pages))
        self.sample()
        self.assertEqual(self.client.get(path.replace("/1/", "/2/") + "?download=pdf").status_code, 404)
        self.assertEqual(self.client.post("/library/2/textbooks/", data={"source": 1}).status_code, 404)
        self.assertEqual(self.client.post("/library/1/textbooks/", data={}).status_code, 400)
        self.client.post("/library/1/sources/1/delete")
        self.assertEqual(self.client.get(path).status_code, 404)
        with self.app.app_context():
            self.assertFalse(db().execute("SELECT * FROM book_ledger").fetchall())
            self.assertFalse(db().execute("PRAGMA foreign_key_check").fetchall())

    def test_no_sentence_cap_and_legacy_migration(self, _):
        with self.app.app_context(), db() as conn:
            add_source(
                conn,
                1,
                kind="book",
                title="Archive",
                digest="old",
                page_count=2,
                passages=[
                    Passage(1, "Record", f"Observation number {i} is preserved.") for i in range(410)
                ],
            )
        path, pdf = generate(self.client, ("1",))
        text = " ".join(" ".join(p.extract_text().split()) for p in PdfReader(BytesIO(pdf)).pages)
        for i in range(410):
            self.assertIn(f"Observation number {i} is preserved.", text)
        self.assertIn("Earlier import", self.client.get(path).text)
        self.assertIn("1 failed", self.client.get(path).text)

    def test_rescue_image_if_layout_unavailable(self, _):
        with patch("canon.documents.pdfplumber.open", side_effect=ValueError):
            page = documents.extract(corpus()["Field Notes"])[1]
            self.assertEqual(page.status, "visual")
            self.assertTrue(page.blocks[0].picture.startswith(b"\x89PNG"))

    def test_scan_only_pdf_and_ocr(self, _):
        from .textbook_fixture import diagram

        out = BytesIO()
        c = Canvas(out)
        c.drawImage(diagram(True), 50, 150, 450, 180)
        c.save()
        upload(self.client, {"Sketch": out.getvalue()})
        path, pdf = generate(self.client, ("1",))
        self.assertIn("image-only", self.client.get(path).text)
        self.assertEqual(len(PdfReader(BytesIO(pdf)).pages[1].images), 1)
        with (
            patch("canon.documents.shutil.which", return_value="/local/tesseract"),
            patch("canon.documents.subprocess.run") as ocr,
        ):
            ocr.return_value.stdout = b"Field sketch"
            page = documents.extract(out.getvalue())[0]
            self.assertEqual(page.status, "ocr")
            self.assertEqual(page.blocks[0].original, "Field sketch")
            self.assertIsNotNone(page.blocks[0].picture)

    def test_alias_needs_corroboration_and_negated_prerequisite(self, _):
        facts = [
            ("Optimization", "A loss function can have many local minima."),
            (
                "Optimization basics",
                "A loss function can have many local minima. Review the initial point.",
            ),
            ("Introduction to Optimization", "A different perspective."),
            ("Geometry", "This proof does not require Optimization."),
        ]
        blocks = [
            dict(
                id=i,
                source_id=i,
                page_no=1,
                ordinal=0,
                heading=h,
                section="",
                normalized=t,
                category="paragraph",
            )
            for i, (h, t) in enumerate(facts)
        ]
        chapters, edges, _ = assemble(blocks)
        self.assertEqual(len(chapters), 3)
        self.assertEqual(len(chapters[0]["items"]), 2)
        self.assertFalse(edges)
        self.assertEqual(stress_pairs()[1], 0)

    def test_visual_scope_and_html_escaping(self, _):
        upload(self.client, corpus())
        path, pdf = generate(self.client)
        import re

        url = re.search(r'src="([^"]+/visual/\d+)"', self.client.get(path).text)[1]
        self.assertEqual(self.client.get(url).mimetype, "image/png")
        self.sample()
        self.assertEqual(self.client.get(url.replace("/1/", "/2/", 1)).status_code, 404)
        attempt = self.client.post(
            "/library/1/textbooks/", data={"source": 1, "title": "<script>test</script>"}
        )
        self.assertNotIn("<script>test</script>", self.client.get(attempt.location).text)

    def test_columns_and_blank_page(self, _):
        out = BytesIO()
        c = Canvas(out, pagesize=(600, 800))
        for pos, side in [(30, "Left"), (330, "Right")]:
            for i in range(4):
                c.drawString(pos, 720 - i * 26, f"{side} sentence {i}.")
        c.showPage()
        c.showPage()
        c.save()
        pages = documents.extract(out.getvalue())
        self.assertEqual(
            [b.original for b in pages[0].blocks],
            [f"{s} sentence {i}." for s in ["Left", "Right"] for i in range(4)],
        )
        self.assertEqual(pages[1].status, "failed")

    def test_failed_export_no_partial_download(self, _):
        upload(self.client, {"Test": make_pdf("Mechanics\nA sample explanation.")})
        with (
            patch("canon.textbooks.textbook_pdf.render", side_effect=ValueError),
            self.assertLogs(level="ERROR"),
        ):
            path = self.client.post("/library/1/textbooks/", data={"source": "1"}).location
        self.assertEqual(self.client.get(path + "?status=1").json["state"], "failed")
        self.assertEqual(self.client.get(path + "?download=pdf").status_code, 409)

    def test_cycles_uncertain_matches_and_math(self, _):
        data = [
            ("Algebra", "Prerequisite: Geometry."),
            ("Geometry", "Prerequisite: Algebra."),
            ("Algebra", "A small step lowers the loss."),
            ("Algebra", "Taking a short step reduces loss."),
            ("Algebra", "x = 2"),
            ("Algebra", "x = -2"),
        ]
        blocks = [
            dict(
                id=i,
                source_id=1,
                page_no=1,
                ordinal=i,
                heading=h,
                section="",
                normalized=t,
                category="equation" if "=" in t else "paragraph",
            )
            for i, (h, t) in enumerate(data)
        ]
        chapters, edges, _ = assemble(blocks)
        self.assertEqual(len(edges), 2)
        self.assertTrue(all(c["cycle"] for c in chapters))
        self.assertEqual([c["name"] for c in chapters], ["Algebra", "Geometry"])
        self.assertEqual(sum(len(c["items"]) for c in chapters), len(blocks))


class VectorTests(Workspace):
    def test_migrate_old_vectors_and_reindex_entire_library(self):
        with closing(sqlite3.connect(self.config["DATABASE"])) as c, c:
            c.execute("ALTER TABLE passage_vectors DROP COLUMN revision")
            c.execute("ALTER TABLE passage_vectors DROP COLUMN preprocessing")
        with create_app(self.config).app_context(), db() as c:
            add_source(
                c,
                1,
                kind="book",
                title="A",
                digest="foo",
                page_count=1,
                passages=[Passage(1, "Observations", f"Observation {i}") for i in range(1025)],
            )
            c.execute(
                "INSERT INTO passage_vectors(passage_id,model,dims,vector) VALUES(1,?,384,?)",
                (embeddings.MODEL_MINILM, b"broken"),
            )
            with patch("canon.embeddings._load_minilm", return_value=None):
                added = embeddings.ensure_project_vectors(c, 1, embeddings.MODEL_MINILM, batch_limit=7)
            self.assertEqual(added, 1025)
            self.assertEqual(
                c.execute("""SELECT count(*) FROM passage_vectors WHERE model='hash-384'
                    AND length(vector)=1536 AND revision<>'' AND preprocessing<>''""").fetchone()[0],
                1025,
            )
            with patch("canon.embeddings.embed_texts", side_effect=AssertionError):
                self.assertEqual(embeddings.ensure_project_vectors(c, 1), 0)
            c.execute("UPDATE passages SET body='Changed content.' WHERE id=1")
            c.execute("UPDATE passage_vectors SET preprocessing='old' WHERE passage_id=2")
            c.execute("UPDATE passage_vectors SET dims=42 WHERE passage_id=3")
            self.assertEqual(embeddings.ensure_project_vectors(c, 1), 3)

    def test_late_model_failure_rebuilds_earlier_batches(self):
        original = embeddings.embed_texts
        calls = []

        def flaky(texts, model):
            if model == embeddings.MODEL_MINILM:
                calls.append(model)
                if len(calls) > 1:
                    raise embeddings.Unavailable()
                return embeddings.np.ones((len(texts), 384), dtype="float32")
            return original(texts, model)

        with self.app.app_context(), db() as conn:
            add_source(
                conn,
                1,
                kind="book",
                title="Test",
                digest="one",
                page_count=1,
                passages=[Passage(1, "Test", t) for t in FACTS],
            )
            with (
                patch("canon.embeddings.model_revision", return_value="test"),
                patch("canon.embeddings.embed_texts", side_effect=flaky),
            ):
                embeddings.ensure_project_vectors(conn, 1, embeddings.MODEL_MINILM, 3)
            self.assertEqual(len(calls), 2)
            self.assertEqual(
                conn.execute("SELECT count(*) FROM passage_vectors WHERE model='hash-384'").fetchone()[0],
                len(FACTS),
            )

    def test_textbook_never_calls_remote(self):
        with (
            patch.dict(
                os.environ,
                {
                    "CANON_EMBED_URL": "https://example.invalid",
                    "CANON_ALLOW_REMOTE_INDEX": "1",
                    "CANON_EMBED_REVISION": "example",
                },
            ),
            patch("canon.embeddings._remote_embed") as remote,
        ):
            self.app.config["TESTING"] = False
            with self.app.test_request_context("/library/1/textbooks/", method="POST"):
                self.assertEqual(embeddings.remote_embed_url(), "")
            remote.assert_not_called()
