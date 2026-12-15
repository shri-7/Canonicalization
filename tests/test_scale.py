import json
import os
import re
from io import BytesIO
from unittest.mock import MagicMock, patch

import numpy as np
from pypdf import PdfReader

from canon.author import author_chapter
from canon.book_compiler import compile_book_plan
from canon.curriculum import build, outline
from canon.db import Passage, add_source, db, project_stats
from canon.discourse import actions_compatible, analyze_frames, frame_alignment, prewarm_frames, weave_human_paragraph
from canon.embeddings import MODEL_HASH, _remote_embed, compute_backend_label, embed_texts, ensure_project_vectors, semantic_search
from canon.generation import generate_with_provider
from canon.intake import _split_chunks, chunk_pages
from canon.search import retrieve, synthesize_brief
from canon.summarizer import is_back_or_front_matter, summarize_source
from tests.support import Workspace


class ScaleAndSemanticTests(Workspace):
    def test_markdown_and_text_intake_and_source_removal(self):
        md = b"# Spaced Repetition\nReviewing at expanding intervals strengthens recall.\n\n## Active Recall\nSelf-testing exposes weak memory traces."
        txt = b"Distributed practice improves long-term retention across study sessions."
        res = self.client.post(
            "/projects/1/",
            data={
                "books": [
                    (BytesIO(md), "notes.md"),
                    (BytesIO(txt), "summary.txt"),
                ]
            },
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"notes", res.data)
        self.assertIn(b"summary", res.data)

        with self.app.app_context():
            stats = project_stats(db(), 1)
            self.assertEqual(stats["sources"], 2)
            self.assertEqual(stats["embedded"], stats["passages"])
            sid = db().execute("SELECT id FROM sources WHERE project_id=1 LIMIT 1").fetchone()[0]

        res = self.client.post(f"/projects/1/sources/{sid}/delete", follow_redirects=True)
        self.assertIn(b"Removed source", res.data)
        with self.app.app_context():
            self.assertEqual(project_stats(db(), 1)["sources"], 1)

    def test_sentence_boundary_chunking(self):
        long_text = " ".join(f"Sentence number {i} explains how memory consolidation works." for i in range(60))
        chunks = _split_chunks(long_text, max_words=220)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.split()), 220)
            self.assertTrue(chunk.endswith("."))

    def test_vector_embeddings_semantic_retrieval_and_kind_filter(self):
        with self.app.app_context(), db() as conn:
            add_source(
                conn, 1, kind="book", title="Book A", digest="book-a", page_count=1,
                passages=[Passage(1, "Sleep", "Deep sleep consolidates newly encoded memories.")],
            )
            add_source(
                conn, 1, kind="web", title="Wiki B", digest="wiki-b", page_count=1,
                uri="https://en.wikipedia.org/wiki/Memory",
                passages=[Passage(1, "Memory", "Sleep supports memory consolidation in humans.")],
            )
            added = ensure_project_vectors(conn, 1)
            self.assertEqual(added, 2)
            sem_hits = semantic_search(conn, 1, "sleep consolidation", top_k=5)
            self.assertEqual(len(sem_hits), 2)
            vecs = embed_texts(["retrieval practice", "retrieval practice"], model_name=MODEL_HASH)
            self.assertEqual(vecs.shape, (2, 384))
            self.assertAlmostEqual(float(np.dot(vecs[0], vecs[1])), 1.0, places=5)

            book_only = retrieve(conn, 1, "sleep", kind="book")
            self.assertTrue(all(h["kind"] != "web" for h in book_only))
            web_only = retrieve(conn, 1, "sleep", kind="web")
            self.assertTrue(all(h["kind"] == "web" for h in web_only))

    def test_semantic_cross_book_curriculum_merge_and_flashcards(self):
        with self.app.app_context(), db() as conn:
            add_source(
                conn, 1, kind="book", title="Cognitive Guide", digest="cog", page_count=1,
                passages=[
                    Passage(1, "Spaced repetition", "Spacing review sessions across days strengthens long-term memory retention and recall."),
                ],
            )
            add_source(
                conn, 1, kind="book", title="Study Manual", digest="man", page_count=1,
                passages=[
                    Passage(3, "Distributed practice", "Spacing study sessions across days strengthens long-term memory recall and retention."),
                ],
            )
            with patch("canon.curriculum.active_model_name", return_value="sentence-transformers/all-MiniLM-L6-v2"):
                # Provide aligned unit vectors so semantic Tier 3 merges synonymous headings deterministically.
                rows = conn.execute("SELECT id FROM passages ORDER BY id").fetchall()
                v = np.zeros(384, dtype=np.float32)
                v[0] = 1.0
                with patch("canon.curriculum.project_passage_vectors", return_value={r["id"]: v for r in rows}):
                    count = build(conn, 1)
            self.assertEqual(count, 1)
            lessons = outline(conn, 1)
            self.assertEqual(lessons[0]["source_count"], 2)
            self.assertTrue(lessons[0]["keywords"])
            self.assertTrue(lessons[0]["questions"])

        csv_res = self.client.get("/projects/1/flashcards.csv")
        self.assertEqual(csv_res.status_code, 200)
        self.assertEqual(csv_res.mimetype, "text/csv")
        self.assertIn(b"Question,Answer,Sources,Tags", csv_res.data)
        self.assertIn(b"Cognitive Guide", csv_res.data)

    def test_json_apis_and_extractive_brief(self):
        path = self.sample()
        pid = int(path.strip("/").split("/")[-1])
        stats = self.client.get(f"/api/projects/{pid}/stats")
        self.assertEqual(stats.status_code, 200)
        self.assertEqual(stats.get_json()["sources"], 2)

        srch = self.client.get(f"/api/projects/{pid}/search?q=retrieval+practice")
        self.assertEqual(srch.status_code, 200)
        payload = srch.get_json()
        self.assertGreaterEqual(payload["count"], 2)
        self.assertTrue(payload["brief"])

        curr = self.client.get(f"/api/projects/{pid}/curriculum")
        self.assertEqual(curr.status_code, 200)
        self.assertEqual(curr.get_json()["count"], 3)

        brief = synthesize_brief("retrieval practice", payload["hits"])
        self.assertGreaterEqual(len(brief), 1)

    @patch("canon.generation.http.client.HTTPConnection")
    def test_ollama_fallback_when_llama_server_offline(self, conn_cls):
        def side_effect(host, port, timeout=90):
            mock_conn = MagicMock()
            if port == 8080:
                mock_conn.request.side_effect = ConnectionRefusedError()
            else:
                def handle_req(method, path, *args, **kwargs):
                    resp = MagicMock()
                    resp.status = 200
                    if path == "/api/tags":
                        resp.read.return_value = json.dumps({"models": [{"name": "llama3.2:1b"}]}).encode()
                    else:
                        resp.read.return_value = json.dumps({
                            "choices": [{"message": {"content": "Retrieval builds memory [1]."}}]
                        }).encode()
                    mock_conn.getresponse.return_value = resp
                mock_conn.request.side_effect = handle_req
            return mock_conn

        conn_cls.side_effect = side_effect
        ans, provider = generate_with_provider(
            "What does retrieval do?",
            [{"title": "Book", "kind": "book", "page_no": 1, "body": "Retrieval builds memory."}],
        )
        self.assertEqual(ans, "Retrieval builds memory [1].")
        self.assertEqual(provider, "Ollama (llama3.2:1b)")

    def test_authored_book_view_and_humanized_export(self):
        path = self.sample()
        book_html = self.client.get(path + "book")
        self.assertEqual(book_html.status_code, 200)
        self.assertIn(b"Course book", book_html.data)
        self.assertIn(b"Chapter 1", book_html.data)
        self.assertIn(b"Core Scientific Principle", book_html.data)
        self.assertIn(b"Converging evidence from", book_html.data)

        book_md = self.client.get(path + "book.md")
        self.assertEqual(book_md.status_code, 200)
        self.assertIn(b"## Chapter 1: Retrieval practice", book_md.data)
        self.assertIn(b"> **Core Scientific Principle:**", book_md.data)

        srch = self.client.get(path + "search?q=retrieval+practice")
        self.assertIn(b"<h2>Overview</h2>", srch.data)
        self.assertIn(b"[1]", srch.data)

    def test_chunk_pages_book_chapter_numbers_and_dash_repair(self):
        pages = [
            "1\nLearning Is Misunderstood\nRereading gives an illusion of mastery.\n1\nEvidence\ufffdbased retrieval strengthens durable memory traces.",
            "2\nTo Learn, Retrieve\nEffortful testing consolidates neural pathways across sessions.",
        ]
        passages = chunk_pages(pages)
        headings = [p.heading for p in passages]
        bodies = " ".join(p.body for p in passages)
        self.assertIn("Learning Is Misunderstood", headings)
        self.assertIn("To Learn, Retrieve", headings)
        self.assertIn("Evidence-based retrieval strengthens durable memory traces.", bodies)
        self.assertNotIn("\ufffd", bodies)

    def test_per_book_summary_back_matter_filtering_and_routes(self):
        with self.app.app_context():
            conn = db()
            with conn:
                pages = [
                    Passage(1, "Copyright", "Library of Congress Cataloging-in-Publication Data. ALL RIGHTS RESERVED."),
                    Passage(2, "Retrieval Practice", "Active recall is defined as reconstructing knowledge from memory without cues. Empirical studies demonstrate that repeated testing improves delayed recall by 50 percent."),
                    Passage(3, "Spacing Effect", "Distributed practice leads to stronger memory consolidation because sleep strengthens synaptic pathways between study trials."),
                    Passage(14, "Notes", "1. Roediger, H. L., & Karpicke, J. D. (2006). Test-enhanced learning."),
                    Passage(15, "Index", "Active recall, 12-18, 45, 72-80, 95, 102, 114, 130, 145."),
                ]
                add_source(conn, 1, kind="book", title="Cognitive Science Volume", digest="cov1", page_count=15, passages=pages)
                sid = conn.execute("SELECT id FROM sources WHERE project_id=1 AND digest='cov1'").fetchone()["id"]
                ensure_project_vectors(conn, 1)
                summary = summarize_source(conn, 1, sid)

            self.assertEqual(summary["grounding_score"], 1.0)
            sec_heads = [s["heading"] for s in summary["sections"]]
            self.assertIn("Retrieval Practice", sec_heads)
            self.assertIn("Spacing Effect", sec_heads)
            self.assertNotIn("Notes", sec_heads)
            self.assertNotIn("Index", sec_heads)
            self.assertTrue(is_back_or_front_matter("Index", pages[-1].body, 15, 15))
            self.assertTrue(any(p["role"] in {"definition", "evidence", "mechanism"} for s in summary["sections"] for p in s["points"]))

        page = self.client.get(f"/projects/1/sources/{sid}/summary")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn(b"Source-Verified", page.data)
        self.assertIn(b"Active recall is defined", page.data)
        self.assertIn(b"Cognitive Science Volume", page.data)
        self.assertNotIn(b"Cataloging-in-Publication", page.data)

        api = self.client.get("/api/projects/1/summaries")
        self.assertEqual(api.status_code, 200)
        self.assertEqual(api.get_json()["count"], 1)

    def test_ten_book_canonical_textbook_synthesis_and_grounding(self):
        topics = [
            ("Retrieval Practice", "Testing memory actively forces reconstruction of cues and doubles long-term recall performance over passive rereading."),
            ("Spacing Consolidation", "Spaced sessions allow initial forgetting and subsequent reconsolidation, strengthening durable neural representations."),
            ("Interleaved Practice", "Mixing distinct problem categories trains discrimination between underlying structural features rather than mechanical repetition."),
        ]
        with self.app.app_context():
            conn = db()
            with conn:
                for b_idx in range(1, 11):
                    p_list = []
                    for pos, (head, body) in enumerate(topics, 1):
                        p_list.append(Passage(pos * 10, head, f"{body} Study {b_idx} with {20 + b_idx} participants demonstrated significant gains across {pos + 2} weeks."))
                    add_source(
                        conn,
                        1,
                        kind="book",
                        title=f"Handbook Volume {b_idx}",
                        digest=f"handbook-{b_idx}",
                        page_count=40,
                        passages=p_list,
                    )
                ensure_project_vectors(conn, 1)
                count = build(conn, 1)
            self.assertEqual(count, 3)
            lessons = outline(conn, 1)
            for l in lessons:
                self.assertEqual(l["source_count"], 10)
                ch = author_chapter(l, 1)
                self.assertGreaterEqual(ch["grounding_score"], 0.90)
                joined = " ".join(ch["paragraphs"])
                self.assertNotIn("is central to explaining how", joined)

        book_html = self.client.get("/projects/1/book")
        self.assertEqual(book_html.status_code, 200)
        self.assertIn(b"10 book digests", book_html.data)
        self.assertIn(b"Part I", book_html.data)
        self.assertIn(b"Part II", book_html.data)

        book_md = self.client.get("/projects/1/book.md")
        self.assertEqual(book_md.status_code, 200)
        self.assertIn(b"## Part I: Per-Book Executive Digests", book_md.data)
        self.assertIn(b"### Book 10: Handbook Volume 10", book_md.data)
        self.assertIn(b"## Part II: Unified Master Textbook", book_md.data)

    def test_grammatical_action_context_disambiguation_and_synthesis(self):
        static_frames = analyze_frames("The ball is there.")
        kick_frames = analyze_frames("The man kicked the ball.")
        self.assertEqual(static_frames[0]["agent"], "ball")
        self.assertEqual(static_frames[0]["predicate_type"], "existential_state")
        self.assertEqual(kick_frames[0]["agent"], "man")
        self.assertEqual(kick_frames[0]["action"], "kick")
        self.assertEqual(kick_frames[0]["patient"], "ball")
        self.assertEqual(kick_frames[0]["predicate_type"], "transitive_action")

        align_kick = frame_alignment("man kicked the ball", "The man kicked the red ball across the grass.")
        align_static = frame_alignment("man kicked the ball", "The ball is there beside the door.")
        self.assertGreater(align_kick, align_static)
        self.assertFalse(actions_compatible("Sports Ball", "The ball is there on the table.", "Sports Ball", "The man kicked the ball with force."))

        woven = weave_human_paragraph([
            "Retrieval practice strengthens long-term memory pathways.",
            "Retrieval practice forces effortful recall from cue networks.",
        ])
        self.assertIn("It forces effortful recall", woven)

        with self.app.app_context():
            conn = db()
            with conn:
                add_source(conn, 1, kind="book", title="Room Inventory", digest="ball-static", page_count=1,
                           passages=[Passage(1, "Sports Ball", "The ball is there beside the wooden bench in the storage room.")])
                add_source(conn, 1, kind="book", title="Biomechanics Notes", digest="ball-kick", page_count=1,
                           passages=[Passage(1, "Sports Ball", "The man kicked the ball with rapid leg velocity toward the goal.")])
                ensure_project_vectors(conn, 1)
                count = build(conn, 1)
            # Diverging action contexts ('ball is there' vs 'man kicked ball') stay cleanly separated.
            self.assertEqual(count, 2)
            hits = retrieve(conn, 1, "man kicked the ball", limit=2)
            self.assertEqual(hits[0]["title"], "Biomechanics Notes")

    def test_book_compiler_macro_chapters_boxes_and_pdf_export(self):
        topics = [
            (
                "Retrieval Practice",
                "Retrieval practice is the deliberate recall of ideas from memory without notes. "
                "Try setting a timer for 25 minutes and closing your textbook to write every principle you remember. "
                "Researchers found that participants using flashcards and Anki improved delayed recall by 45%.",
                "Immersive practice in real contexts builds deeper transfer than isolated flashcards or passive rereading. "
                "For example, clinicians practicing full diagnostic interviews retain clinical skills longer.",
                "In 2021, memory scientists demonstrated that active recall strengthens retrieval routes across weeks.",
            ),
            (
                "Spaced Repetition",
                "Spaced repetition is the scheduling of study sessions across expanding multi-day intervals. "
                "Test yourself with closed-book recall before checking software flashcards or Anki decks. "
                "Study found that distributed intervals double retention compared with massed cramming.",
                "Spaced immersion in authentic problems trains flexible timing better than isolated drill software. "
                "Participants revisiting real projects across three weeks showed durable mastery.",
                "Ultimately, spacing allows initial forgetting and subsequent reconsolidation of neural pathways.",
            ),
            (
                "Interleaved Practice",
                "Interleaved practice is the mixing of distinct problem categories during a single session. "
                "Try mixing three different problem types in one practice set rather than repeating one template.",
                "Blocked repetition builds short-term fluency, whereas interleaved drills sharpen structural discrimination.",
                "Experiments with students learning geometry formulas confirmed higher test accuracy after interleaving.",
            ),
            (
                "Elaborative Interrogation",
                "Elaborative interrogation is the habit of asking why a stated fact or mechanism holds true. "
                "Try explaining why each step works aloud before moving to the next example.",
                "Generating causal explanations links new concepts to prior schemas more reliably than highlighting.",
                "Cognitive trials showed that self-explanation boosts conceptual transfer on novel tasks.",
            ),
            (
                "Dual Coding",
                "Dual coding is the pairing of concise verbal explanations with spatial diagrams or sketches. "
                "Visual representations reduce verbal bottlenecks when learning complex systems.",
                "Sketching mechanism arrows alongside prose creates two independent retrieval paths.",
                "Students who combined diagrams with brief captions outperformed prose-only readers.",
            ),
            (
                "Metacognitive Monitoring",
                "Metacognitive monitoring is the accurate calibration of what you know versus what only feels familiar. "
                "Test yourself before grading your own readiness so fluency illusions do not mislead you.",
                "Objective feedback exposes blind spots that subjective rereading confidence conceals.",
                "Accurate self-monitoring guides study time toward the weakest mental models.",
            ),
            (
                "Working Memory Load",
                "Working memory is the limited temporary workspace that holds active thoughts during problem solving. "
                "Breaking procedures into small chunks prevents cognitive overload for novices.",
                "Worked examples lower extraneous load so learners focus attention on core solution structure.",
                "Careful load management accelerates transition from slow effort to fluent execution.",
            ),
            (
                "Chunking Schemas",
                "Chunking is the grouping of isolated elements into meaningful higher-order memory schemas. "
                "Expert performers recognize large structural patterns rather than individual details.",
                "Building rich mental schemas expands effective capacity during complex reasoning.",
                "Structured domain chunks turn overwhelming problems into familiar recognizable steps.",
            ),
            (
                "Transfer Analogies",
                "Analogous transfer is the application of deep principles learned in one domain to a new context. "
                "Comparing two surface-different cases highlights the shared underlying structure.",
                "Abstracting rules across varied examples prevents knowledge from staying trapped in one setting.",
                "Cross-context comparison unlocks flexible creative problem solving under pressure.",
            ),
            (
                "Deliberate Practice",
                "Deliberate practice is targeted effort aimed squarely at skills just beyond current competence. "
                "Try isolating the hardest sub-skill for 15 focused minutes with immediate error feedback.",
                "Mindless repetition reinforces plateaus, whereas coached feedback drives rapid refinement.",
                "Sustained deliberate practice reshapes performance across music, medicine, and mathematics.",
            ),
            (
                "Error Correction",
                "Corrective feedback is the timely diagnosis and repair of mistakes right after an attempt. "
                "Pausing to inspect why an error occurred prevents repeating faulty habits.",
                "Generative guessing followed by immediate feedback yields stronger memory than errorless copying.",
                "Errors serve as diagnostic signals that sharpen mental models when reviewed carefully.",
            ),
            (
                "Sleep Consolidation",
                "Sleep consolidation is the offline stabilization and integration of daytime memories during rest. "
                "Reviewing key concepts shortly before sleep supports hippocampal replay overnight.",
                "Slow-wave and REM sleep reorganize fragile traces into durable cortical networks.",
                "Consistent sleep schedules protect both declarative recall and procedural motor skills.",
            ),
            (
                "Attention Control",
                "Focused attention is the sustained allocation of mental resources without task-switching interference. "
                "Try silencing notifications for one study block to protect deep encoding.",
                "Alternating between focused blocks and diffuse rest allows subconscious insight to surface.",
                "Protecting uninterrupted attention doubles effective encoding per hour of study.",
            ),
            (
                "Conceptual Mapping",
                "Concept mapping is the explicit graphing of causal links between core principles in a field. "
                "Draw a closed-book concept map from memory before checking your notes for gaps.",
                "Relational mapping exposes missing bridges between isolated definitions and mechanisms.",
                "Visualizing concept hierarchies consolidates big-picture understanding across chapters.",
            ),
            (
                "Generation Effect",
                "The generation effect is the memory advantage gained by producing an answer before seeing it. "
                "Attempt a rough solution on paper prior to reading the worked demonstration.",
                "Struggling to generate a response primes attention for the corrective explanation that follows.",
                "Active generation outperforms passive reading even when initial guesses miss the mark.",
            ),
            (
                "Desirable Difficulty",
                "Desirable difficulty is the intentional introduction of effortful challenges that boost long-term learning. "
                "Spacing, interleaving, and closed-book testing feel harder now yet produce lasting retention.",
                "Reducing artificial fluency during practice strengthens durable mastery over months.",
                "Ultimately, the key to lasting mastery is embracing productive struggle with clear feedback.",
            ),
        ]

        with self.app.app_context():
            conn = db()
            with conn:
                b1_passages = [Passage(idx, head, body1) for idx, (head, body1, _, _) in enumerate(topics, 1)]
                b2_passages = [Passage(idx, head, body2) for idx, (head, _, body2, _) in enumerate(topics, 1)]
                b3_passages = [Passage(idx, head, body3) for idx, (head, _, _, body3) in enumerate(topics, 1)]
                add_source(conn, 1, kind="book", title="Active Learning Manual", digest="alm-1", page_count=20, passages=b1_passages)
                add_source(conn, 1, kind="book", title="Cognitive Science Guide", digest="csg-2", page_count=20, passages=b2_passages)
                add_source(conn, 1, kind="book", title="Immersive Mastery", digest="im-3", page_count=20, passages=b3_passages)
                ensure_project_vectors(conn, 1)
                count = build(conn, 1)
                self.assertGreaterEqual(count, 16)
                book_plan = compile_book_plan(conn, 1, "My library")

            self.assertLess(len(book_plan["chapters"]), 16)
            self.assertGreaterEqual(len(book_plan["chapters"]), 8)

            all_sections = [sec for ch in book_plan["chapters"] for sec in ch["sections"]]
            other_boxes = [ob for sec in all_sections for ob in sec["from_other_books"]]
            diff_boxes = [sec["where_books_differ"] for sec in all_sections if sec["where_books_differ"]]
            exercises = [ex for sec in all_sections for ex in sec["exercises"]]

            self.assertGreater(len(other_boxes), 0)
            self.assertGreater(len(diff_boxes), 0)
            self.assertGreater(len(exercises), 0)
            self.assertTrue(any("NOW YOU TRY!" in ex["title"] for ex in exercises))
            self.assertTrue(any("25 minutes" in ex["body"] or "closed-book" in ex["body"] for ex in exercises))

            self.assertTrue(book_plan["introduction"]["paragraphs"])
            self.assertEqual(len(book_plan["introduction"]["arcs"]), 3)
            self.assertTrue(book_plan["conclusion"]["passages"])
            self.assertTrue(book_plan["glossary"])
            self.assertTrue(book_plan["index_terms"])

        book_html = self.client.get("/projects/1/book")
        self.assertEqual(book_html.status_code, 200)
        self.assertIn(b"My library", book_html.data)
        self.assertIn(b"From the Other Books", book_html.data)
        self.assertIn(b"Where the Books Differ", book_html.data)
        self.assertIn(b"Now You Try!", book_html.data)
        self.assertIn(b"Glossary", book_html.data)
        self.assertIn(b"Subject Index", book_html.data)

        book_md = self.client.get("/projects/1/book.md")
        self.assertEqual(book_md.status_code, 200)
        self.assertIn(b"# My library", book_md.data)
        self.assertIn(b"**FROM THE OTHER BOOKS**", book_md.data)
        self.assertIn(b"**WHERE THE BOOKS DIFFER**", book_md.data)
        self.assertIn(b"**NOW YOU TRY!", book_md.data)
        self.assertIn(b"## Conclusion", book_md.data)
        self.assertIn(b"## Glossary", book_md.data)
        self.assertIn(b"## Index", book_md.data)

        book_pdf = self.client.get("/projects/1/book.pdf")
        self.assertEqual(book_pdf.status_code, 200)
        self.assertEqual(book_pdf.mimetype, "application/pdf")
        self.assertTrue(book_pdf.data.startswith(b"%PDF-"))

        reader = PdfReader(BytesIO(book_pdf.data))
        self.assertGreaterEqual(len(reader.pages), 4)
        pdf_text = " ".join(" ".join((page.extract_text() or "").split()) for page in reader.pages)
        self.assertIn("My library", pdf_text)
        first_ch_title = book_plan["chapters"][0]["title"]
        self.assertIn(first_ch_title, pdf_text)

    def test_intake_real_book_quirks_dropcaps_braces_toc_and_headers(self):
        pages = [
            "Contents\nChapter 1 Open the Door 3\nChapter 2 Retrieval Cues 5\nChapter 3 Spacing Curve 7\nChapter 4 Strong Habits 9\nChapter 5 Mastery 11",
            "WHY LEARN? 3\n{ 1 }\nopen the door\nW\nhat are the odds of remembering this opening example across weeks?",
            "WHY LEARN? 5\nChapter 2\nRetrieval Cues\nQ\nuestion: How do retrieval cues strengthen long-term memory?",
            "WHY LEARN? 7\nQ\nuestion: How does spaced practice alter forgetting curves over time?",
            "WHY LEARN? 9\n{ 3 }\nbuild strong habits\nS\npaced practice makes durable learning effortless over many sessions.",
        ]
        chunks = chunk_pages(pages)
        headings = [p.heading for p in chunks]
        bodies = [p.body for p in chunks]

        self.assertIn("Contents", headings)
        self.assertIn("Chapter 1 · open the door", headings)
        self.assertIn("Chapter 2 · Retrieval Cues", headings)
        self.assertIn("Chapter 3 · build strong habits", headings)

        joined_bodies = " ".join(bodies)
        self.assertIn("What are the odds", joined_bodies)
        self.assertIn("Question: How do retrieval cues", joined_bodies)
        self.assertIn("Question: How does spaced practice", joined_bodies)
        self.assertIn("Spaced practice makes durable learning", joined_bodies)

        for p in chunks:
            self.assertNotIn("WHY LEARN?", p.heading)
            self.assertNotIn("WHY LEARN?", p.body)
            self.assertIsNone(re.search(r"(?:^|\s)[WQS](?:\s|$)", p.body))

    def test_remote_kaggle_gpu_embed_llm_and_prewarm(self):
        vec = [1.0] + [0.0] * 383
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = json.dumps({"embeddings": [vec, vec], "dims": 384}).encode()
        mock_ctx = MagicMock()
        mock_ctx.__enter__.return_value = mock_resp
        mock_ctx.__exit__.return_value = False

        with patch("canon.embeddings.urllib.request.urlopen", return_value=mock_ctx) as urlopen_mock:
            mat = _remote_embed(["First sentence.", "Second sentence."], "https://demo.ngrok-free.dev/embed", "sentence-transformers/all-MiniLM-L6-v2", token="secret-tok")
            self.assertIsNotNone(mat)
            self.assertEqual(mat.shape, (2, 384))
            req_obj = urlopen_mock.call_args[0][0]
            self.assertEqual(req_obj.headers.get("Authorization"), "Bearer secret-tok")
            self.assertEqual(req_obj.headers.get("Ngrok-skip-browser-warning"), "1")

        # Graceful fallback when Kaggle worker is unreachable
        with patch("canon.embeddings.urllib.request.urlopen", side_effect=OSError("offline")):
            self.assertIsNone(_remote_embed(["test"], "https://offline.ngrok-free.dev/embed", "sentence-transformers/all-MiniLM-L6-v2"))

        # Remote GPU LLM integration via CANON_LLM_URL
        llm_resp = MagicMock()
        llm_resp.status = 200
        llm_resp.read.return_value = json.dumps({"choices": [{"message": {"content": "Retrieval builds durable recall [1]."}}]}).encode()
        llm_ctx = MagicMock()
        llm_ctx.__enter__.return_value = llm_resp
        llm_ctx.__exit__.return_value = False
        with patch.dict(os.environ, {"CANON_LLM_URL": "https://demo.ngrok-free.dev/v1/chat/completions", "CANON_LLM_MODEL": "Qwen2.5-3B", "CANON_GPU_TOKEN": "tok"}):
            with patch("canon.generation.urllib.request.urlopen", return_value=llm_ctx):
                ans, provider = generate_with_provider(
                    "What does retrieval do?",
                    [{"title": "Book", "kind": "book", "page_no": 1, "body": "Retrieval builds durable recall."}],
                )
        self.assertEqual(ans, "Retrieval builds durable recall [1].")
        self.assertEqual(provider, "Remote GPU (Qwen2.5-3B)")

        # prewarm_frames & compute_backend API field
        prewarm_frames(["Spaced retrieval strengthens memory.", "The man kicked the ball."])
        self.assertEqual(analyze_frames("The man kicked the ball.")[0]["action"], "kick")
        stats = self.client.get("/api/projects/1/stats").get_json()
        self.assertEqual(stats["compute_backend"], "Local Hash Proxy")
        with patch.dict(os.environ, {"CANON_EMBEDDER": "hash"}):
            self.assertEqual(compute_backend_label(), "Local Hash Proxy")
