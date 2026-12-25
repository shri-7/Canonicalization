from io import BytesIO
from unittest.mock import patch

from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas

from canon import latex_book
from canon.db import db
from tests.support import Workspace


class ReadingTests(Workspace):
    def test_slide_reflow_ledger_and_offline_fallback(self):
        pdf = BytesIO()
        canvas = Canvas(pdf, pagesize=(720, 540))
        for i in range(12):
            canvas.setFont("Helvetica-Bold", 26)
            canvas.drawString(30, 490, "Search strategies:" if i < 6 else "Evaluation:")
            canvas.setFont("Helvetica", 21)
            canvas.drawString(30, 430, "Frontiers:" if i < 6 else "Metrics:")
            canvas.drawString(30, 385, f"Observation {chr(65 + i)} begins with a useful")
            canvas.drawString(30, 360, "explanation of a search algorithm.")
            canvas.drawString(
                30, 310, f"Extra detail for case {chr(65 + i)} is available in the source."
            )
            canvas.showPage()
        canvas.save()
        self.client.post("/library/1/", data={"books": (BytesIO(pdf.getvalue()), "Lecture.pdf")})
        with patch("canon.latex_book.shutil.which", return_value=None):
            path = self.client.post(
                "/library/1/textbooks/", data={"source": "1", "length": "concise"}
            ).location
        result = PdfReader(BytesIO(self.client.get(path + "?download=pdf").data))
        self.assertLess(len(result.pages), 12)
        self.assertTrue(all(p.extract_text().strip() for p in result.pages))
        with self.app.app_context():
            conn = db()
            self.assertEqual(
                conn.execute("SELECT count(DISTINCT chapter) FROM book_ledger").fetchone()[0], 2
            )
            self.assertEqual(
                conn.execute("SELECT count(*) FROM book_ledger").fetchone()[0],
                conn.execute("SELECT count(*) FROM content_blocks").fetchone()[0],
            )
            self.assertTrue(
                conn.execute("SELECT 1 FROM book_ledger WHERE disposition='abridged'").fetchone()
            )
            self.assertTrue(
                conn.execute("SELECT 1 FROM book_ledger WHERE disposition='joined'").fetchone()
            )

    def test_tex_input_is_literal_and_uses_only_cached_resources(self):
        text = latex_book.escape(r"\end{document} #1 $x$ & 30% _ ^ ~")
        self.assertNotIn(r"\end{document}", text)
        self.assertIn(r"\%", text)
        self.assertIn(r"\textbackslash{}", text)
        with (
            patch("canon.latex_book.shutil.which", return_value="/local/tectonic"),
            patch("canon.latex_book.subprocess.run") as run,
        ):
            run.return_value.returncode = 1
            self.assertIsNone(latex_book.compile_pdf("Example", [], []))
            self.assertIn("--only-cached", run.call_args.args[0])
            self.assertIn("--untrusted", run.call_args.args[0])

    def test_research_is_library_default_and_download_uses_selected_book(self):
        from tests.support import make_pdf

        for name, phrase in (
            ("Weather", "Rain forms when droplets in clouds grow heavy enough to fall."),
            ("Private", "Saturn has multiple rings of ice and dust."),
        ):
            self.client.post("/library/1/", data={"books": (BytesIO(make_pdf(phrase)), name + ".pdf")})
        self.assertIn('value="research" selected', self.client.get("/library/1/").text)
        with patch("canon.latex_book.shutil.which", return_value=None):
            url = self.client.post(
                "/library/1/textbooks/", data={"source": "1", "length": "research"}
            ).location
        result = PdfReader(BytesIO(self.client.get(url + "?download=pdf").data))
        text = " ".join(p.extract_text() for p in result.pages)
        self.assertIn("Rain forms", text)
        self.assertNotIn("Saturn", text)
        self.assertEqual(len(result.pages), 1)

    def test_worked_example_validates_input_and_recomputes_edge_costs(self):
        from canon.guide import worked_examples

        def solve(s):
            return worked_examples(
                [dict(id=2, source_id=1, page_no=2, heading="Paths", section="", normalized=s)]
            )

        raw = "h(X)=5 h(Y)=1 h(Z)=0 edge costs: X-Y: 3 Y-Z: 8"
        self.assertIn("3 + 8 = 11", str(solve(raw).elements))
        self.assertIn("3 + 4 = 7", str(solve(raw[:-1] + "4").elements))
        for invalid in (raw + " Y-Z: 1", raw + " Z-X: 2", raw.replace("=1", "=0"), raw + " X-A: -1"):
            self.assertIsNone(solve(invalid))

    def test_bookmark_recovery_and_guide_preserve_page_evidence(self):
        from pypdf import PdfWriter
        from tests.support import make_pdf
        from canon import documents

        pages = [
            f"Study {word}\nRegular observation of {word} helps scientists understand how plants adapt to changes in their environment."
            for word in ("flowers", "seeds", "roots")
        ]
        writer = PdfWriter(clone_from=BytesIO(make_pdf(*pages)))
        for n in range(3):
            writer.add_outline_item(f"Chapter {n + 1} Botanical process {n + 1}", n)
        buf = BytesIO()
        writer.write(buf)
        self.assertEqual(
            documents.extract(buf.getvalue())[2].blocks[0].heading, "Chapter 3 Botanical process 3"
        )
        buf.seek(0)
        self.client.post("/library/1/", data={"books": (buf, "Plants.pdf")})
        with patch("canon.latex_book.shutil.which", return_value=None):
            url = self.client.post(
                "/library/1/textbooks/", data={"length": "research", "source": "1"}
            ).location
        pdf = PdfReader(BytesIO(self.client.get(url + "?download=pdf").data))
        text = " ".join(p.extract_text() for p in pdf.pages)
        self.assertIn("Contents", text)
        self.assertIn("Regular observation", text)
        with self.app.app_context():
            self.assertEqual(
                db().execute("select count(*) from content_blocks").fetchone()[0],
                db().execute("select count(*) from book_ledger").fetchone()[0],
            )

    def test_chapter_agreement_counts_and_zero_denominators(self):
        from tests.evaluate_guide import scores

        self.assertEqual(
            scores([(True, True), (True, False), (False, True), (False, False)]),
            dict(TP=1, TN=1, FP=1, FN=1, accuracy=50, precision=50, recall=50, F1=50),
        )
        self.assertIsNone(scores([(False, False)])["precision"])

    def test_study_targets_and_measured_pagination(self):
        from canon.study_book import bounds
        from tests.support import make_pdf

        for mode, target in (("third", 394), ("research", 473), ("half", 591)):
            self.assertEqual(bounds(1182, mode), (394, target, 591))
        data = make_pdf(
            *[
                f"Experiment series\nObservation {i} confirms the relationship between soil and plant growth."
                for i in range(30)
            ]
        )
        self.client.post("/library/1/", data={"books": (BytesIO(data), "Observations.pdf")})
        sizes = iter([17, 12])

        def simulated_layout(builder):
            # The exported pages must be visible to the PDF preview renderer.
            out = BytesIO()
            canvas = Canvas(out)
            for _ in range(next(sizes)):
                canvas.drawString(72, 650, "Measured passage")
                canvas.showPage()
            canvas.save()
            return out.getvalue()

        with patch("canon.latex_book.compile_layout", side_effect=simulated_layout) as render:
            url = self.client.post(
                "/library/1/textbooks/", data={"length": "research", "source": "1"}
            ).location
        self.assertEqual(render.call_count, 2)
        self.assertEqual(self.client.get(url + "?status=1").json["state"], "ready")
        self.assertIn("target 12", self.client.get(url).text)
        self.assertIn("PDF text or citation mismatches", self.client.get(url).text)
        tasks = [t["name"] for t in self.client.get(url + "?status=1").json["tasks"]]
        self.assertIn("Checking passages against source pages", tasks)
        self.assertIn("Fitting the book to 12 pages · pass 2", tasks)
        self.assertEqual(tasks[-2:], ["Checking PDF pages", "Saving the textbook"])
        self.assertEqual(len(PdfReader(BytesIO(self.client.get(url + "?download=pdf").data)).pages), 12)
        self.assertEqual(
            self.client.post(
                "/library/1/textbooks/", data={"length": "invalid", "source": "1"}
            ).status_code,
            400,
        )

    def test_chapter_model_learns_only_from_training_pages(self):
        from canon.study_book import fit, Passage

        groups = []
        for n, topic in enumerate(("chlorophyll sunlight photosynthesis", "weather storms rainfall")):
            pool = [Passage(topic, dict(source_id=1, page_no=p + n * 10)) for p in range(1, 6)]
            groups.append((topic, {}, pool, []))
        actual, predicted = fit(groups, holdout=True)
        self.assertEqual(actual.tolist(), [0, 1])
        self.assertEqual(predicted.tolist(), [0, 1])
        groups[0][2][-1].body = "rainfall weather storms"
        self.assertEqual(fit(groups, holdout=True)[1].tolist(), [1, 1])

    def test_local_study_edition_and_ledger(self):
        from tests.support import make_pdf

        pages = [
            f"Biology\nThe greenhouse contains {i} flowers and plants which require sunlight for photosynthesis."
            for i in range(15)
        ]
        self.client.post("/library/1/", data={"books": (BytesIO(make_pdf(*pages)), "Greenhouse.pdf")})
        with patch("canon.latex_book.shutil.which", return_value=None):
            url = self.client.post(
                "/library/1/textbooks/", data={"source": "1", "length": "third"}
            ).location
        pdf = PdfReader(BytesIO(self.client.get(url + "?download=pdf").data))
        self.assertIn("photosynthesis", " ".join(p.extract_text() for p in pdf.pages))
        with self.app.app_context():
            self.assertEqual(
                db().execute("select count(*) from book_ledger").fetchone()[0],
                db().execute("select count(*) from content_blocks").fetchone()[0],
            )

    def test_study_support_preserves_numbers_qualifiers_and_page_identity(self):
        from canon.study_book import Passage, source_index, supported, passages

        raw = "The change was not 1.25 percent. 12 studies found no further effect."
        b = dict(id=8, source_id=1, page_no=3, ordinal=1, category="paragraph",
                 original=raw, normalized=raw, article=True)
        index = source_index([dict(blocks=[b])])
        self.assertEqual(next(passages([b])).body, raw)
        self.assertTrue(supported(Passage(raw, b), index))
        for change in (raw.replace("not ", ""), raw.replace("1.25", "125"), "2 studies found no further effect."):
            self.assertFalse(supported(Passage(change, b), index))
        for other in (dict(b, source_id=2), dict(b, page_no=4), dict(b, id=9)):
            self.assertFalse(supported(Passage(raw, other), index))

    def test_pdf_check_catches_changed_values_markers_and_blank_pages(self):
        from canon.guide import Page
        from canon.study_book import check_pdf

        def render(text):
            buf = BytesIO()
            canvas = Canvas(buf)
            if text:
                canvas.drawString(72, 720, text)
            canvas.showPage()
            canvas.save()
            return buf.getvalue()

        plan = Page("Scale")
        plan.add("excerpt", ("The value is -4.5.", 2))
        def verify(text):
            return check_pdf(render(text), [plan], lambda stage: None)

        self.assertEqual(verify("The value is -4.5. p. 2"), (1, 0))
        for text in ("The value is 4.5. p. 2", "The value is -4.5. p. 20", "Other text"):
            self.assertEqual(verify(text), (1, 1))
        with self.assertRaisesRegex(ValueError, "Empty PDF page 1"):
            verify("")

    def test_chapter_terms_outweigh_unrelated_text_and_folds_hold_out_pages(self):
        from canon.study_book import Passage, relevance, fit

        pool = [Passage(t, dict(source_id=1, page_no=1)) for t in (
            "Spaced practice improves retrieval.", "Retrieval practice improves long term memory.",
            "Clouds gather before a storm.")]
        groups = [("Retrieval practice", {}, pool, [])]
        relevance(groups)
        self.assertGreater(pool[0].score, pool[-1].score)
        self.assertIsNone(fit(groups, holdout=True))
        with patch("canon.study_book.MultinomialNB.fit") as model:
            fit(groups)
            model.assert_not_called()


    def test_live_study_progress_only_finishes_after_publication(self):
        from canon import textbooks
        from tests.support import make_pdf

        data = make_pdf(*[f"Plants\nExperiment {i} measured plant growth and leaf color." for i in range(16)])
        self.client.post("/library/1/", data={"books": (BytesIO(data), "Plants.pdf")})
        events = []
        original = textbooks.study_book.check_pdf

        def observe(pdf, plan, progress):
            def update(stage):
                progress(stage)
                job = db().execute("SELECT id FROM textbooks").fetchone()[0]
                response = self.client.get(f"/library/1/textbooks/{job}?status=1")
                events.append(response.json)
            return original(pdf, plan, update)

        with patch.object(textbooks.study_book, "check_pdf", side_effect=observe), \
             patch("canon.latex_book.shutil.which", return_value=None):
            path = self.client.post("/library/1/textbooks/", data={"length":"research", "source":"1"}).location
        self.assertEqual(events[0]["percent"], 80)
        self.assertEqual(events[-1]["percent"], 97)
        self.assertTrue(all(e["state"] == "running" for e in events))
        self.assertIn("Checking PDF pages", events[-1]["stage"])
        self.assertTrue(events[-1]["tasks"])
        final = self.client.get(path + "?status=1").json
        self.assertEqual(final["percent"], 100)
        self.assertNotIn("mismatches", final["stage"])
        self.assertEqual(sum(t["name"] == "Checking PDF pages" for t in final["tasks"]), 1)
