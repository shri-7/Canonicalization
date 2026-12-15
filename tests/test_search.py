import json
from io import BytesIO
from unittest.mock import patch

from canon.db import Passage, add_source, db
from canon.search import MAX_BYTES, MAX_PARAGRAPHS, _rerank, _vector, retrieve
from canon.search import TRAINING_PAIRS, WEIGHTS, check_citations, fit_model, prepare_evidence
from tests.support import Workspace, make_pdf


class SearchTests(Workspace):
    def test_search_and_isolation(self):
        self.sample()
        with self.app.app_context():
            self.assertFalse(retrieve(db(), 1, "memory"))
            hits = retrieve(db(), 2, 'retrieval " *')
            self.assertGreaterEqual(len(hits), 2)
            self.assertFalse(retrieve(db(), 2, "!!"))

    @patch("canon.generation.http.client.HTTPConnection")
    def test_model_is_optional(self, client):
        path = self.sample() + "search"
        result = self.client.get(path + "?q=retrieval")
        self.assertIn(b"Study strategies", result.data)
        client.assert_not_called()
        client.return_value.request.side_effect = ConnectionRefusedError()
        result = self.client.post(path, data={"q": "retrieval", "generate": "1"})
        self.assertIn(b"Local model unavailable", result.data)
        self.assertIn(b"Memory workshop", result.data)

    def test_rank_fusion_and_ties(self):
        # Simulated BM25 order. A passage containing both words should rise
        # above passages that repeat a single term out of context.
        candidates = [
            {"id": 1, "heading": "retrieval", "body": "unrelated repeated retrieval " * 20},
            {"id": 2, "heading": "practice", "body": "football practice " * 10},
            {"id": 3, "heading": "retrieval", "body": "practice memory"},
            {"id": 4, "heading": "practice", "body": "retrieval of learning material"},
        ]
        query = _vector(["retrieval", "practice"])
        self.assertEqual(_rerank(candidates, query)[0]["id"], 3)
        same = [dict(candidates[0], id=i) for i in range(4)]
        self.assertEqual(_rerank(same, query), same)

    def test_local_first_and_web_available_for_model(self):
        with self.app.app_context(), db() as conn:
            for kind in ("book", "web"):
                add_source(conn, 1, kind=kind, title=kind, digest=kind, page_count=1,
                           uri="https://en.wikipedia.org/wiki/Memory" if kind == "web" else None,
                           passages=[Passage(1, "Memory", "Recall exercises") for _ in range(7)])
            hits = retrieve(conn, 1, "recall")
            self.assertEqual([row["kind"] for row in hits],
                             ["book", "book", "book", "web", "book", "book"])
            self.assertEqual(hits[:2], retrieve(conn, 1, "recall", limit=2))
            self.assertEqual([], retrieve(conn, 1, "recall", limit=0))


ARTICLE = b"""<body><p>Outside</p><main>
<nav><p>Menu</p></nav><style>unwanted</style><script>unwanted</script>
<div class="mw-parser-output"><p><b>Retrieval</b> supports
<i>memory</i><sup>[1]</sup> &amp; learning.<script>unwanted</script></p>
<aside><p>Sidebar</p></aside><p hidden>Hidden</p><p class="hatnote">Note</p>
<table><tr><td><p>Box</p></td></tr></table>
<p>Try <a href="/wiki/Practice">practice</a> sessions.</p>
</div></main><footer><p>Footer</p></footer></body>"""


class WikipediaTests(Workspace):
    def setUp(self):
        super().setUp()
        self.path = self.sample() + "search"
        patcher = patch("canon.search.http.client.HTTPSConnection")
        self.https = patcher.start()
        self.addCleanup(patcher.stop)
        self.client_https = self.https.return_value
        self.response = self.client_https.getresponse.return_value
        self.response.status = 200
        self.response.length = None
        self.response.getheader.return_value = "text/html; charset=utf-8"
        self.response.read.return_value = ARTICLE

    def submit(self, title, q="retrieval"):
        return self.client.post(self.path, data={
            "q": q, "article": title, "import_wiki": "1",
        }, follow_redirects=True)

    def assert_unchanged(self):
        with self.app.app_context():
            self.assertEqual(db().execute("SELECT count(*) FROM sources").fetchone()[0], 2)
            self.assertGreater(db().execute("SELECT count(*) FROM lessons").fetchone()[0], 0)

    def test_success_isolation_attribution_and_idempotence(self):
        result = self.submit("working_memory", q="private retrieval question")
        self.assertEqual(result.status_code, 200)
        self.assertIn(b"Study strategies", result.data)
        self.assertIn(b"Wikipedia contributors", result.data)
        self.assertIn(b"https://en.wikipedia.org/wiki/Working_memory", result.data)
        self.assertIn(b"Web supplement", result.data)
        self.assertEqual(self.https.call_args.args, ("en.wikipedia.org",))
        self.assertLessEqual(self.https.call_args.kwargs["timeout"], 5)
        self.assertEqual(self.client_https.request.call_args.args, ("GET", "/wiki/Working_memory"))
        self.assertNotIn("private", str(self.client_https.request.call_args))
        self.response.read.assert_called_once_with(MAX_BYTES + 1)
        self.client_https.close.assert_called_once()
        with self.app.app_context():
            conn = db()
            rows = conn.execute("SELECT p.* FROM passages p JOIN sources s ON s.id=p.source_id "
                                "WHERE s.kind='web' ORDER BY p.position").fetchall()
            self.assertEqual([p["body"] for p in rows],
                             ["Retrieval supports memory & learning.", "Try practice sessions."])
            self.assertFalse(retrieve(conn, 1, "working"))
            self.assertFalse(conn.execute("SELECT 1 FROM lessons WHERE project_id=2").fetchone())
        self.client.post("/projects/2/curriculum")
        duplicate = self.submit(" Working  memory ")
        self.assertIn(b"already in the project", duplicate.data)
        self.https.assert_called_once()
        with self.app.app_context():
            self.assertEqual(db().execute("SELECT count(*) FROM sources").fetchone()[0], 3)
            self.assertTrue(db().execute("SELECT 1 FROM lessons WHERE project_id=2").fetchone())

    def test_search_does_not_fetch_and_bad_titles_stay_local(self):
        self.client.get(self.path + "?q=memory&import_wiki=1&article=Test")
        self.client.post(self.path, data={"article": "Memory"})
        for title in ("", "A" * 101, "https://example.org", "example.com", "a/b",
                      "a\\b", "a%2fb", "../abc", "File:Test", "A?b", "A#b", "a／b"):
            with self.subTest(title=title):
                self.assertIn(b"without a URL", self.submit(title).data)
        self.https.assert_not_called()
        self.assert_unchanged()

    def test_timeout_preserves_results(self):
        self.client_https.request.side_effect = TimeoutError()
        result = self.submit("Memory")
        self.assertIn(b"timed out", result.data)
        self.assertIn(b"Memory workshop", result.data)
        self.client_https.close.assert_called_once()
        self.assert_unchanged()

    @patch("canon.generation.http.client.HTTPConnection")
    def test_model_sees_the_numbered_excerpts_only_on_request(self, local):
        self.submit("Working memory")
        local.assert_not_called()
        response = local.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"choices":[{"message":{"content":"Test answer [3]"}}]}'
        page = self.client.post(self.path, data={"q": "retrieval", "generate": "1"})
        local.assert_called_once_with("127.0.0.1", 8080, timeout=90)
        payload = json.loads(local.return_value.request.call_args.args[2])
        context = payload["messages"][1]["content"]
        self.assertIn("[3] Retrieval supports memory", context)
        self.assertIn(b"Test answer [3]", page.data)
        self.assertIn(b"[3] Wikipedia contributors", page.data)
        self.https.assert_called_once()

    def test_redirect_and_non_html_rejected_before_read(self):
        self.response.status = 302
        self.assertIn(b"Redirects are disabled", self.submit("Memory").data)
        self.client_https.request.assert_called_once()
        self.response.status = 200
        self.response.getheader.return_value = "application/octet-stream"
        self.assertIn(b"did not return an HTML article", self.submit("Memory").data)
        self.response.read.assert_not_called()
        self.assert_unchanged()

    def test_byte_cap_and_missing_paragraphs(self):
        self.response.length = MAX_BYTES + 1
        self.assertIn(b"download limit", self.submit("Memory").data)
        self.response.read.assert_not_called()
        self.response.length = len(ARTICLE) + 10
        self.assertIn(b"download was incomplete", self.submit("Memory").data)
        self.response.length = None
        self.response.read.return_value = b"x" * (MAX_BYTES + 1)
        self.assertIn(b"download limit", self.submit("Memory").data)
        self.response.read.return_value = b"<nav><p>Only a menu</p></nav>"
        self.assertIn(b"No readable article", self.submit("Memory").data)
        self.assert_unchanged()

    def test_encoded_title_paragraph_cap_and_escaping(self):
        self.response.read.return_value = (
            b'<article>' + b'<p>Test &lt;em&gt;memory&lt;/em&gt;</p>' * 20 + b'</article>'
        )
        result = self.submit("Test (example)", q="")
        self.assertEqual(self.client_https.request.call_args.args[1], "/wiki/Test_%28example%29")
        self.assertIn(b"&lt;em&gt;memory&lt;/em&gt;", result.data)
        self.assertNotIn(b"<em>memory</em>", result.data)
        with self.app.app_context():
            count = db().execute("SELECT count(*) FROM passages JOIN sources s "
                                 "ON s.id=source_id WHERE s.kind='web'").fetchone()[0]
            self.assertEqual(count, MAX_PARAGRAPHS)


class EvidenceModelTests(Workspace):
    """Independent test documents go through the same PDF and SQLite paths as the UI."""

    def test_training_is_repeatable_and_label_sensitive(self):
        self.assertEqual(fit_model(TRAINING_PAIRS), WEIGHTS)
        self.assertNotEqual(fit_model(TRAINING_PAIRS, epochs=0), WEIGHTS)
        reversed_pairs = [(q, b, a) for q, a, b in TRAINING_PAIRS]
        self.assertEqual(tuple(-w for w in WEIGHTS), fit_model(reversed_pairs))

    def test_evidence_survives_context_limit_and_keeps_source_id(self):
        body = ("The introduction concerns plants. " * 36 +
                "The colony contains 72 nests. " + "The next topic is pollination. " * 24)
        hits = [{"body": "The colony was observed."}, {"body": body}]
        evidence, contexts = prepare_evidence("How many nests does the colony contain?", hits)
        self.assertEqual(evidence, (2, "The colony contains 72 nests."))
        self.assertIn(evidence[1], contexts[1]["body"])
        self.assertLessEqual(len(contexts[1]["body"]), 850)
        self.assertEqual(hits[1]["body"], body)
        self.assertIsNone(prepare_evidence("Ocean depth?", hits)[0])

    def test_independent_two_pdf_questions(self):
        books = [
            ("habitats", make_pdf(
                "Mountain research\nA camera monitors the pass. Snow leopards live in alpine terrain.",
                "The wetlands\nThe survey began in 2003. Researchers counted 68 herons in the wetlands.",
                "Fresh water\nEvaporation turns water into vapour. Cold air causes condensation.")),
            ("transport", make_pdf(
                "Cycle paths\nThe pilot lasted a month. The new route has 16 crossings.",
                "Electric trains\nA battery stores energy. Braking recovers energy for the battery.",
                "Harbour\nThe first ferry departed in 1984. The ferry carries bicycles.")),
        ]
        files = [(BytesIO(data), name + ".pdf") for name, data in books]
        self.client.post("/projects/1/", data={"books": files})
        examples = [
            ("Where do snow leopards live?", "habitats", 1, "alpine terrain"),
            ("How many herons were counted?", "habitats", 2, "68 herons"),
            ("What causes condensation?", "habitats", 3, "Cold air"),
            ("How many crossings does the route have?", "transport", 1, "16 crossings"),
            ("What recovers energy for the battery?", "transport", 2, "Braking"),
            ("When did the first ferry depart?", "transport", 3, "1984"),
        ]
        with self.app.app_context():
            for query, title, page, answer in examples:
                with self.subTest(query=query):
                    hits = retrieve(db(), 1, query)
                    evidence, _ = prepare_evidence(query, hits)
                    number, text = evidence
                    source = hits[number - 1]
                    self.assertIn(answer, text)
                    self.assertIn(text, source["body"])
                    self.assertEqual((source["title"], source["page_no"]), (title, page))
        response = self.client.get("/projects/1/search", query_string={"q": examples[0][0]})
        self.assertIn(b"Best matching excerpt", response.data)
        self.assertIn(b'href="#passage-1"', response.data)
        self.assertIn(b"alpine terrain", response.data)

    def test_unrelated_question_has_no_answer(self):
        page = self.client.get(self.sample() + "search?q=Which+planet+has+the+most+moons")
        self.assertNotIn(b"Best matching excerpt", page.data)
        self.assertIn(b"No matching passages", page.data)

    def test_citation_checks_keep_the_original_references(self):
        contexts = [{"body": "The museum has 20 rooms."},
                    {"body": "The exhibition features green pottery and handwoven rugs."}]
        refs, warning = check_citations("How many rooms?", "30 rooms [1]", contexts)
        self.assertEqual(refs, [1])
        self.assertIn("number", warning)
        refs, warning = check_citations("What is on display?", "Green pottery and handwoven rugs [1]", contexts)
        self.assertEqual(refs, [1])
        self.assertIn("Passage [2]", warning)
        self.assertEqual(check_citations("Rooms?", "20 rooms [1]", contexts), ([1], ""))
        refs, warning = check_citations("Rooms?", "Eight rooms [5]", contexts)
        self.assertFalse(refs)
        self.assertIn("out-of-range", warning)


class SearchHandoffTests(Workspace):
    def test_scoped_search_and_existing_citation_links(self):
        path = self.sample() + "search"
        with self.app.app_context():
            row = db().execute("SELECT id FROM lessons WHERE project_id=2 AND title='Spacing'").fetchone()
            lesson_id = row[0]
        local = self.client.get(path, query_string={"q": "spacing", "lesson": lesson_id})
        self.assertIn(b"Searching lesson", local.data)
        self.assertIn(b"/projects/2/curriculum#source-", local.data)
        other = self.client.get(path, query_string={"q": "retrieval", "lesson": lesson_id})
        self.assertIn(b"No matching passages", other.data)
        self.assertNotIn(b"Memory workshop", other.data)
        foreign = self.client.get("/projects/1/search", query_string={"q": "spacing", "lesson": lesson_id})
        self.assertEqual(foreign.status_code, 303)
        self.assertEqual(foreign.location, "/projects/1/curriculum")

    @patch("canon.search.generate")
    def test_model_only_receives_lesson_text(self, model):
        model.return_value = "One source [1]."
        path = self.sample() + "search"
        with self.app.app_context():
            row = db().execute("SELECT id FROM lessons WHERE project_id=2 AND title='Spacing'").fetchone()
        self.client.post(path, data={"q": "spacing retrieval", "generate":"1", "lesson":row[0]})
        self.assertEqual([p["heading"] for p in model.call_args.args[1]], ["Spacing"])
