from canon.curriculum import outline
from canon.db import Passage, add_source, db
from tests.support import Workspace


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
        project = self.client.post("/projects", data={"name": "<b>Project</b>\n# Heading"})
        path = project.headers["Location"] + "curriculum"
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
