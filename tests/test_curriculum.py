from io import BytesIO

from canon.curriculum import build, outline
from canon.db import Passage, add_source, db
from tests.support import Workspace, make_pdf


class CurriculumTests(Workspace):
    def add_source(self, title, passages, *, project_id=1, kind="book", uri=None):
        with self.app.app_context(), db() as conn:
            add_source(conn, project_id, title=title, digest=title, kind=kind, uri=uri,
                       page_count=max(passage.page_no for passage in passages), passages=passages)

    def test_outline_and_export(self):
        path = self.sample() + "curriculum"
        self.client.post(path)
        first = self.client.get(path + ".md").data
        self.assertIn(b"Retrieval practice", first)
        self.assertIn(b"Study strategies", first)
        self.assertIn(b"Memory workshop", first)
        self.assertIn(b"p. 1", first)
        self.assertIn(b"**Study point**", first)
        self.assertEqual(
            [line for line in first.splitlines() if line.startswith(b"## ")],
            [b"## 1. Retrieval practice", b"## 2. Spacing", b"## 3. Interleaving"],
        )
        self.client.post(path)
        self.assertEqual(first, self.client.get(path + ".md").data)
        self.assertNotIn(b"Memory workshop", self.client.get("/projects/1/curriculum.md").data)

    def test_merges_headings_conservatively_and_preserves_pages(self):
        self.add_source("First book", [
            Passage(1, "Retrieval practice", "Recall an answer from memory."),
            Passage(2, "Cognitive Load", "Worked examples reduce demands on limited working memory."),
            Passage(3, "Positive reinforcement", "A consequence changes the frequency of a behavior."),
            Passage(4, "Introduction", "The author presents a plan for the book."),
            Passage(5, "Linear regression", "Fit a straight line to observed measurements."),
            Passage(6, "Net force > 0", "The applied force exceeds resistance."),
        ])
        self.add_source("Second book", [
            Passage(6, "CHAPTER IV — RETRIEVAL-PRACTICE!", "Check gaps with a closed-book self-test."),
            Passage(8, "Overview of cognitive load",
                    "Worked examples lower working memory demands for novices."),
            Passage(9, "Negative reinforcement", "A consequence changes the frequency of a behavior."),
            Passage(10, "Introduction", "The author presents a plan for the book."),
            Passage(11, "Linear regression techniques", "Teleportation through a distant galaxy."),
            Passage(12, "Visual search", "Scan a crowded display to locate targets."),
            Passage(13, "Net force < 0", "Resistance exceeds the applied force."),
        ])
        path = "/projects/1/curriculum"
        self.assertEqual(self.client.post(path).status_code, 302)
        with self.app.app_context():
            lessons = outline(db(), 1)
        self.assertEqual([lesson["title"] for lesson in lessons], [
            "Retrieval practice", "Cognitive Load", "Positive reinforcement", "Introduction",
            "Linear regression", "Net force > 0", "Negative reinforcement", "Introduction",
            "Linear regression techniques", "Visual search", "Net force < 0",
        ])
        self.assertEqual(
            [[(ref["title"], ref["page_no"]) for ref in lesson["refs"]] for lesson in lessons[:2]],
            [[("First book", 1), ("Second book", 6)], [("First book", 2), ("Second book", 8)]],
        )
        first = self.client.get(path + ".md").data
        self.assertIn("First book · p. 2".encode(), first)
        self.assertIn("Second book · p. 8".encode(), first)
        self.client.post(path)
        self.assertEqual(first, self.client.get(path + ".md").data)

    def test_ambiguous_variant_keeps_its_own_lesson(self):
        first_terms = "Working memory holds visual details"
        second_terms = "Verbal rehearsal maintains spoken language"
        self.add_source("Visual memory", [Passage(1, "Working memory", first_terms)])
        self.add_source("Speech", [Passage(1, "Working memory techniques", second_terms)])
        self.add_source("Memory review", [
            Passage(1, "Overview of working memory", first_terms + ". " + second_terms + "."),
        ])
        self.client.post("/projects/1/curriculum")
        with self.app.app_context():
            lessons = outline(db(), 1)
        self.assertEqual([len(lesson["refs"]) for lesson in lessons], [1, 1, 1])

    def test_citations_and_untrusted_text_in_both_formats(self):
        with self.app.app_context(), db() as conn:
            conn.execute("INSERT INTO projects(name) VALUES(?)", ("<b>Project</b>\n# Heading",))
        path = "/library/2/curriculum"
        self.add_source("[Book](https://example.org)", [
            Passage(4, "Learning <em>methods</em>",
                    "<script>Extractive point</script> " + "Long evidence " * 24 + "End of excerpt."),
        ], project_id=2)
        url = "https://en.wikipedia.org/wiki/Memory_(psychology)"
        self.add_source("Web reading", [
            Passage(1, "Learning <em>methods</em>", "This web passage supports the topic."),
        ], project_id=2, kind="web", uri=url)
        self.add_source("Invalid citation", [
            Passage(1, "Learning <em>methods</em>", "This source has a malformed citation."),
        ], project_id=2, kind="web", uri="https://")

        self.client.post(path)
        page = self.client.get(path).get_data(as_text=True)
        self.assertIn("&lt;script&gt;Extractive point&lt;/script&gt;", page)
        self.assertNotIn("<script>Extractive point", page)
        self.assertIn("p. 4", page)
        self.assertIn(f'href="{url}"', page)
        self.assertNotIn('href="https://"', page)
        self.assertIn("End of excerpt.", page)

        response = self.client.get(path + ".md")
        self.assertEqual(response.mimetype, "text/markdown")
        self.assertEqual(response.headers["Content-Disposition"], "attachment; filename=curriculum.md")
        markdown = response.get_data(as_text=True)
        self.assertTrue(markdown.startswith(r"# \<b\>Project\</b\> \# Heading"))
        self.assertIn(r"Learning \<em\>methods\</em\>", markdown)
        self.assertIn(r"\[Book\]\(https\://example.org\) · p. 4", markdown)
        self.assertIn(f"Web reading · Web · <{url}>", markdown)
        self.assertIn("Invalid citation · Web source", markdown)
        self.assertNotIn("p. 1", markdown)
        self.assertNotIn("End of excerpt.", markdown)
        point = next(line for line in markdown.splitlines() if line.startswith("**Study point**"))
        self.assertIn(r"\<script\>Extractive point\</script\>", point)
        self.assertTrue(point.endswith("…"))

    def test_sources_merge_in_order_with_page_evidence(self):
        books = [
            make_pdf("Chapter 2: Retrieval practice\nTest recall using short quizzes and feedback.",
                     "", "Spacing\nSpread sessions across days."),
            make_pdf("", "Unit 3 - Retrieval practice strategies\nShort quizzes test recall with feedback.",
                     "Retrieval cues\nUse context clues to prompt memory."),
        ]
        response = self.client.post("/projects/1/",
            data={"books": [(BytesIO(data), f"Book {i}.pdf") for i,data in enumerate(books)]},
            follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.client.post("/projects/1/curriculum")
        with self.app.app_context():
            lessons = outline(db(), 1)
            self.assertEqual([l["title"] for l in lessons],
                             ["Retrieval practice", "Spacing", "Retrieval cues"])
            self.assertEqual([(r["title"],r["page_no"]) for r in lessons[0]["refs"]],
                             [("Book 0",1),("Book 1",2)])
            self.assertEqual(lessons[0]["source_count"], 2)
            self.assertIn(lessons[0]["study_point"], lessons[0]["source"]["body"])
        body = self.client.get("/projects/1/curriculum").data
        self.assertIn(b"Search this lesson", body)
        self.assertIn(b'id="source-', body)

    def test_opposing_claims_and_ambiguous_titles_kept_separate(self):
        with self.app.app_context(), db() as conn:
            for i, (heading, text) in enumerate([
                ("Active recall", "Testing improves memory."),
                ("ACTIVE RECALL!", "Testing improves memory."),
                ("Active recall", "Testing does not improve memory."),
                ("Introduction", "Plants use sunlight and water."),
                ("Introduction", "Computer networks connect servers."),
            ]):
                add_source(conn, 1, kind="book", title=str(i), digest=str(i), page_count=1,
                           passages=[Passage(1, heading, text)])
            self.assertEqual(build(conn, 1), 4)
            lessons = outline(conn, 1)
            self.assertEqual([len(l["refs"]) for l in lessons], [2,1,1,1])
            self.assertEqual(sum(len(l["refs"]) for l in lessons), 5)

    def test_web_and_untrusted_markdown(self):
        with self.app.app_context(), db() as conn:
            add_source(conn, 1, kind="web", title="[link](evil)", digest="wiki", page_count=1,
                       uri="https://en.wikipedia.org/wiki/Memory",
                       passages=[Passage(1,"<b>Memory</b>", "Short lessons promote [review](evil).")])
            build(conn,1)
        html = self.client.get("/projects/1/curriculum").text
        md = self.client.get("/projects/1/curriculum.md").text
        for text in (html, md):
            self.assertIn("https://en.wikipedia.org/wiki/Memory", text)
            self.assertNotIn("<b>Memory</b>", text)
        self.assertNotIn("[link](evil)", md)
        self.assertNotIn("[review](evil)", md)
        self.assertNotIn("p. 1", md)

    def test_new_content_invalidates_stale_links(self):
        path = self.sample()
        self.assertIn(b"Download Markdown",self.client.get(path+"curriculum").data)
        self.client.post(path, data={"books": (BytesIO(make_pdf("Another topic\nMore ideas.")), "third.pdf")})
        self.assertNotIn(b"Download Markdown",self.client.get(path+"curriculum").data)
        self.client.post(path+"curriculum")
        self.assertIn(b"third",self.client.get(path+"curriculum.md").data)
