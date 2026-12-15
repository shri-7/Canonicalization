from io import BytesIO

from canon.curriculum import build, outline
from canon.db import Passage, add_source, db
from tests.support import Workspace, make_pdf


class CurriculumTests(Workspace):
    def test_outline_and_export(self):
        path = self.sample() + "curriculum"
        self.client.post(path)
        first = self.client.get(path + ".md").data
        self.assertIn(b"Retrieval practice", first)
        self.assertIn(b"Study strategies", first)
        self.assertIn(b"Memory workshop", first)
        self.assertIn(b"p. 1", first)
        self.client.post(path)
        self.assertEqual(first, self.client.get(path + ".md").data)
        self.assertNotIn(b"Memory workshop", self.client.get("/projects/1/curriculum.md").data)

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
            self.assertIn(lessons[0]["point"], lessons[0]["source"]["body"])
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
