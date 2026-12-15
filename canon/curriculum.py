"""Member 3 (scaled): semantic + lexical canonical lessons, concept metadata, and study/Anki exports."""
import csv
import io
import json
import re
from collections import Counter, defaultdict
from unicodedata import normalize
from urllib.parse import quote, urlsplit

import numpy as np
from flask import Blueprint, Response, flash, g, redirect, render_template, request, url_for

from .author import author_chapter
from .db import db
from .discourse import actions_compatible
from .embeddings import active_model_name, ensure_project_vectors, project_passage_vectors
from .summarizer import ensure_project_summaries, is_back_or_front_matter

bp = Blueprint("curriculum", __name__)

CHAPTER_PREFIX = re.compile(
    r"^(?:(?:chapter|unit|section|part|lesson)\s+(?:\d+(?:\.\d+)*|[ivxlcdm]+)\b\s*[.:)·\-–—]?\s*"
    r"|\d+(?:\.\d+)*[.)]\s+|\d+(?:\.\d+)+\s+)", re.I
)
HEADING_WORD = re.compile(r"[^\W_]+(?:\+\+|#)?|[<>≤≥=±%]|[+−-](?=\d)")
BODY_WORD = re.compile(r"[^\W\d_]{3,}")
GENERIC_HEADINGS = {
    "abstract", "acknowledgements", "acknowledgments", "appendix", "bibliography",
    "case study", "conclusion", "contents", "copyright", "discussion", "examples",
    "exercises", "foreword", "glossary", "index", "introduction",
    "learning objectives", "methods", "notes", "overview", "preface",
    "references", "results", "review", "suggested reading", "summary",
    "table of contents", "takeaway", "the takeaway",
}
FRAMING_PREFIXES = (
    ("introduction", "to"), ("overview", "of"), ("guide", "to"), ("basics", "of"),
)
FRAMING_SUFFIXES = {"basics", "methods", "overview", "strategies", "techniques"}
STOP_WORDS = {
    "about", "also", "and", "are", "been", "but", "can", "for", "from", "had",
    "has", "have", "how", "into", "its", "may", "more", "most", "one", "only",
    "other", "our", "out", "should", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "through",
    "too", "use", "used", "using", "very", "was", "were", "what", "when", "where",
    "which", "who", "will", "with", "would", "you", "your",
}
CONFLICT_PAIRS = (
    {"positive", "negative"},
    {"increase", "decrease"},
    {"increases", "decreases"},
    {"internal", "external"},
    {"intrinsic", "extrinsic"},
    {"active", "passive"},
    {"supervised", "unsupervised"},
    {"classical", "operant"},
    {"macro", "micro"},
    {"short", "long"},
    {"input", "output"},
    {"<", ">"},
    {"+", "-"},
)
MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>!&#@|~])")
LEADING_LIST_MARKER = re.compile(r"^([+-]|\d+\.)(?= )")
BARE_WEB_LINK = re.compile(r"\b(?:https?:|www\.)", re.IGNORECASE)
STUDY_POINT_LIMIT = 180


def topic_words(words):
    for prefix in FRAMING_PREFIXES:
        if words[:len(prefix)] == prefix:
            words = words[len(prefix):]
            break
    if words and words[-1] in FRAMING_SUFFIXES:
        words = words[:-1]
    return words


def supporting_words(body, topic):
    words = BODY_WORD.findall(normalize("NFKC", body).casefold())
    return set(words).difference(STOP_WORDS, topic, FRAMING_SUFFIXES)


def supports_match(words, earlier_words):
    shared = len(words & earlier_words)
    return (shared >= 3
            and shared * 3 >= min(len(words), len(earlier_words))
            and shared * 5 >= max(len(words), len(earlier_words)))


def claim_direction(text):
    """Keep obvious opposing statements apart, even with an identical heading."""
    negated = bool(re.search(r"\b(?:no|never|not|cannot|neither)\b|n['’]t\b", text, re.I))
    increases = bool(re.search(r"\b(?:increas|improv|rais|help)\w*", text, re.I))
    decreases = bool(re.search(r"\b(?:decreas|impair|lower|harm)\w*", text, re.I))
    return negated, int(increases) - int(decreases)


def consistent(left, right):
    return left[0] == right[0] and left[1] * right[1] >= 0


def _headings_conflict(words_a, words_b):
    set_a, set_b = set(words_a), set(words_b)
    for pair in CONFLICT_PAIRS:
        if (set_a & pair) and (set_b & pair) and (set_a & pair) != (set_b & pair):
            return True
    # If headings share a core noun (e.g. "reinforcement") with differing qualifiers, keep separate.
    if set_a & set_b:
        diff_a = set_a - set_b - FRAMING_SUFFIXES - {"of", "to", "in", "for", "and"}
        diff_b = set_b - set_a - FRAMING_SUFFIXES - {"of", "to", "in", "for", "and"}
        if diff_a and diff_b and len(words_a) == len(words_b):
            return True
    return False


def _extract_keywords(group, limit=5):
    counts = Counter()
    for row in group:
        for w in HEADING_WORD.findall(CHAPTER_PREFIX.sub("", row["heading"]).casefold()):
            if len(w) >= 3 and w not in STOP_WORDS and w not in FRAMING_SUFFIXES:
                counts[w] += 3
        for w in BODY_WORD.findall(row["body"].casefold()):
            if w not in STOP_WORDS and w not in FRAMING_SUFFIXES:
                counts[w] += 1
    return [word for word, _n in counts.most_common(limit)]


def _build_synthesis(group):
    """Compose a concise multi-source synthesis from up to two distinct sources."""
    points = []
    seen_sources = set()
    for row in group:
        if row["source_id"] in seen_sources:
            continue
        text = row["body"].removeprefix(row["heading"] + " ").strip() or row["body"]
        sent = study_point(text)
        if sent and sent not in points:
            points.append(sent)
            seen_sources.add(row["source_id"])
        if len(points) >= 2:
            break
    return " ".join(points)


def _build_questions(title, group, keywords):
    clean_title = CHAPTER_PREFIX.sub("", title).strip() or title
    src_count = len({r["source_id"] for r in group})
    qs = [f"Explain the core principle of {clean_title} and cite a concrete mechanism or example."]
    if src_count > 1:
        qs.append(f"How do the {src_count} sources complement or qualify each other on {clean_title}?")
    elif keywords:
        qs.append(f"How do {', '.join(keywords[:3])} relate to {clean_title}?")
    return qs


def build(conn, project_id):
    # Take the write lock before reading sources so an upload cannot race a rebuild.
    conn.execute("DELETE FROM lessons WHERE project_id=?", (project_id,))
    all_rows = conn.execute(
        """SELECT p.id,p.source_id,p.position,p.page_no,p.heading,p.body,s.page_count
           FROM passages p
           JOIN sources s ON p.source_id=s.id WHERE s.project_id=?
           ORDER BY s.id,p.position""", (project_id,)
    ).fetchall()
    if not all_rows:
        return 0

    rows = [
        r for r in all_rows
        if not is_back_or_front_matter(r["heading"], r["body"], r["page_no"], r["page_count"])
    ] or all_rows

    ensure_project_vectors(conn, project_id, batch_limit=2000)
    vectors = project_passage_vectors(conn, project_id)
    use_semantic = active_model_name() != "hash-384"
    sem_threshold = 0.58 if use_semantic else 0.85

    src_max_pos = {}
    for r in rows:
        src_max_pos[r["source_id"]] = max(src_max_pos.get(r["source_id"], 0), r["position"])

    groups = []
    exact = defaultdict(list)
    candidates = defaultdict(list)
    # Semantic pool tracks [group_obj, words, union_terms, direction, centroid_vec, vec_count, topic]
    sem_pool = []
    pool_by_group = {}

    def _update_pool(group_obj, row_terms, row_vec):
        entry = pool_by_group.get(id(group_obj))
        if entry is None:
            return
        entry[2].update(row_terms)
        if row_vec is not None:
            if entry[4] is None:
                entry[4] = row_vec.copy()
                entry[5] = 1
            else:
                new_vec = entry[4] * entry[5] + row_vec
                norm = float(np.linalg.norm(new_vec))
                entry[4] = (new_vec / norm) if norm > 0 else entry[4]
                entry[5] += 1

    for row in rows:
        heading = normalize("NFKC", row["heading"]).casefold().strip()
        words = tuple(HEADING_WORD.findall(CHAPTER_PREFIX.sub("", heading)))
        generic = (not words or " ".join(words) in GENERIC_HEADINGS
                   or re.fullmatch(r"page\s+\d+", heading))
        # Headings such as "Introduction" carry meaning only within their own source.
        key = (row["source_id"] if generic else None, words or (heading,))
        direction = claim_direction(row["body"])
        existing = [
            group for group, initial in exact[key]
            if consistent(direction, initial)
            and (
                group[0]["source_id"] == row["source_id"]
                or generic
                or actions_compatible(row["heading"], row["body"], group[0]["heading"], group[0]["body"])
            )
        ]
        topic = topic_words(words)
        eligible = not generic and len(topic) >= 2
        terms = supporting_words(row["body"], topic) if eligible else set()
        row_vec = vectors.get(row["id"])

        if len(existing) == 1:
            existing[0].append(row)
            _update_pool(existing[0], terms, row_vec)
            continue

        group = None
        if eligible and not existing:
            # Check first-seen headings and passages only, to avoid chains of weak matches.
            matches = [
                candidate for candidate, earlier_terms, earlier_direction in candidates[topic]
                if candidate[0]["source_id"] != row["source_id"]
                and consistent(direction, earlier_direction)
                and supports_match(terms, earlier_terms)
                and actions_compatible(row["heading"], row["body"], candidate[0]["heading"], candidate[0]["body"])
            ]
            if len(matches) == 1:
                group = matches[0]

        # Tier 3: Conservative cross-book semantic match against running cluster centroids.
        if group is None and eligible and not existing and row_vec is not None and len(terms) >= 3:
            # Don't merge when another group already shares the same normalized topic words (ambiguous variant).
            same_topic_count = len(candidates.get(topic, []))
            if same_topic_count == 0:
                sem_matches = []
                for g_obj, g_words, g_terms, g_dir, g_vec, _, _ in sem_pool:
                    if g_obj[0]["source_id"] == row["source_id"] or g_vec is None:
                        continue
                    if not consistent(direction, g_dir) or _headings_conflict(words, g_words):
                        continue
                    if len(terms & g_terms) < 2:
                        continue
                    if not actions_compatible(row["heading"], row["body"], g_obj[0]["heading"], g_obj[0]["body"]):
                        continue
                    sim = float(np.dot(row_vec, g_vec))
                    if sim >= sem_threshold:
                        sem_matches.append((sim, g_obj))
                if len(sem_matches) == 1:
                    group = sem_matches[0][1]

        if group is None:
            group = []
            groups.append(group)
            if eligible and not existing:
                candidates[topic].append((group, terms, direction))
                entry = [group, words, set(terms), direction, row_vec.copy() if row_vec is not None else None, 1 if row_vec is not None else 0, topic]
                sem_pool.append(entry)
                pool_by_group[id(group)] = entry
        else:
            _update_pool(group, terms, row_vec)
        group.append(row)
        exact[key].append((group, direction))

    # Order chapters by foundational progression on large multi-book corpora while
    # preserving exact source encounter order on compact fixtures.
    if len(groups) >= 16:
        indexed = []
        for idx, grp in enumerate(groups):
            mean_rel = sum(
                (r["position"] + 1) / max(1, src_max_pos[r["source_id"]] + 1) for r in grp
            ) / len(grp)
            indexed.append((round(mean_rel, 4), idx, grp))
        indexed.sort(key=lambda item: (item[0], item[1]))
        groups = [item[2] for item in indexed]

    for pos, group in enumerate(groups, 1):
        title = CHAPTER_PREFIX.sub("", group[0]["heading"]) or group[0]["heading"]
        lesson = conn.execute(
            "INSERT INTO lessons(project_id,position,title) VALUES(?,?,?)",
            (project_id, pos, title),
        ).lastrowid
        conn.executemany("INSERT INTO evidence(lesson_id,passage_id) VALUES(?,?)",
                         ((lesson, r["id"]) for r in group))
        keywords = _extract_keywords(group)
        summary = _build_synthesis(group)
        questions = _build_questions(title, group, keywords)
        # Compute internal vector cohesion for the group.
        g_vecs = [vectors[r["id"]] for r in group if r["id"] in vectors]
        if len(g_vecs) >= 2:
            mat = np.vstack(g_vecs)
            centroid = mat.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            cohesion = float(np.mean(mat @ (centroid / norm))) if norm > 0 else 1.0
        else:
            cohesion = 1.0
        conn.execute(
            "INSERT OR REPLACE INTO lesson_meta(lesson_id,summary,keywords,questions,cluster_score) VALUES(?,?,?,?,?)",
            (lesson, summary, json.dumps(keywords), json.dumps(questions), round(cohesion, 3)),
        )
    return len(groups)


def study_point(body):
    sentence = re.split(r"(?<=[.!?])\s+", " ".join(body.split()), maxsplit=1)[0]
    if len(sentence) <= STUDY_POINT_LIMIT:
        return sentence
    boundary = sentence.rfind(" ", 0, STUDY_POINT_LIMIT)
    return sentence[:boundary if boundary > 0 else STUDY_POINT_LIMIT - 1] + "…"


def web_url(uri):
    if not uri or "\\" in uri or any(char.isspace() or ord(char) < 32 for char in uri):
        return None
    try:
        address = urlsplit(uri)
        if address.scheme == "https" and address.hostname and address.username is None:
            return quote(uri, safe=":/?#[]@!$&'()*+,;=%")
    except ValueError:
        return None
    return None


def outline(conn, project_id):
    rows = conn.execute(
        """SELECT l.id,l.title AS topic,l.position,
                  lm.summary,lm.keywords,lm.questions,lm.cluster_score,
                  p.id AS passage_id,p.source_id,p.heading,p.body,p.page_no,s.title,s.uri,s.kind
           FROM lessons l
           LEFT JOIN lesson_meta lm ON lm.lesson_id=l.id
           JOIN evidence e ON e.lesson_id=l.id
           JOIN passages p ON p.id=e.passage_id JOIN sources s ON s.id=p.source_id
           WHERE l.project_id=? AND s.project_id=l.project_id ORDER BY l.position,s.id,p.position""",
        (project_id,),
    )
    lessons = {}
    for row in rows:
        if row["id"] not in lessons:
            kw = []
            qs = []
            try:
                kw = json.loads(row["keywords"]) if row["keywords"] else []
            except ValueError:
                kw = []
            try:
                qs = json.loads(row["questions"]) if row["questions"] else []
            except ValueError:
                qs = []
            lessons[row["id"]] = {
                "id": row["id"],
                "title": row["topic"],
                "summary": row["summary"] or "",
                "keywords": kw,
                "questions": qs,
                "cluster_score": row["cluster_score"] if row["cluster_score"] is not None else 1.0,
                "refs": [],
            }
        ref = dict(row)
        ref["web_url"] = web_url(row["uri"]) if row["kind"] == "web" else None
        lessons[row["id"]]["refs"].append(ref)
    for lesson in lessons.values():
        refs = lesson["refs"]
        source = next((r for r in refs if r["kind"] != "web"), refs[0])
        text = source["body"].removeprefix(source["heading"] + " ").strip()
        lesson["source"] = source
        lesson["study_point"] = study_point(text or source["body"])
        if not lesson["summary"]:
            lesson["summary"] = lesson["study_point"]
        lesson["source_count"] = len({r["source_id"] for r in refs})
    return list(lessons.values())


@bp.route("/projects/<int:pid>/curriculum", methods=["GET", "POST"])
def show(pid):
    if request.method == "POST":
        conn = db()
        with conn:
            count = build(conn, pid)
        flash(f"Built {count} canonical lessons." if count else "Add a source first.")
        return redirect(url_for("curriculum.show", pid=pid))
    conn = db()
    sources = conn.execute("SELECT count(*) FROM sources WHERE project_id=?", (pid,)).fetchone()[0]
    lessons = outline(conn, pid)
    cross_source = sum(1 for item in lessons if item["source_count"] > 1)
    return render_template("curriculum.html", lessons=lessons, sources=sources, cross_source=cross_source)


@bp.get("/projects/<int:pid>/book")
def book(pid):
    from .book_compiler import compile_book_plan

    conn = db()
    sources = conn.execute("SELECT count(*) FROM sources WHERE project_id=?", (pid,)).fetchone()[0]
    lessons = outline(conn, pid)
    if not lessons and sources:
        with conn:
            build(conn, pid)
    with conn:
        book_plan = compile_book_plan(conn, pid, g.project["name"])
    return render_template(
        "book.html",
        book_plan=book_plan,
        chapters=book_plan["chapters"],
        book_summaries=book_plan["book_summaries"],
        introduction=book_plan["introduction"],
        conclusion=book_plan["conclusion"],
        glossary=book_plan["glossary"],
        index_terms=book_plan["index_terms"],
        avg_grounding=book_plan["avg_grounding"],
        sources=sources,
        source_rows=book_plan["sources"],
        total_words=book_plan["total_words"],
        read_mins=book_plan["read_mins"],
    )


@bp.get("/projects/<int:pid>/book.pdf")
def export_book_pdf(pid):
    """Render and download the compiled textbook as an A5 typeset PDF with TOC, bookmarks, boxes, and Index."""
    from .book_compiler import compile_book_plan
    from .pdf_export import render_curriculum_pdf

    conn = db()
    sources = conn.execute("SELECT count(*) FROM sources WHERE project_id=?", (pid,)).fetchone()[0]
    lessons = outline(conn, pid)
    if not lessons and sources:
        with conn:
            build(conn, pid)
    with conn:
        book_plan = compile_book_plan(conn, pid, g.project["name"])
    pdf_bytes = render_curriculum_pdf(book_plan)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", g.project["name"]).strip("_") or "curriculum_book"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{slug}.pdf"'},
    )


@bp.get("/projects/<int:pid>/book.md")
def export_book(pid):
    """Export the full compiled textbook (Intro, Part I Digests, Part II Macro-Chapters, Conclusion, Glossary, Index)."""
    from .book_compiler import compile_book_plan

    conn = db()
    sources = conn.execute("SELECT count(*) FROM sources WHERE project_id=?", (pid,)).fetchone()[0]
    lessons = outline(conn, pid)
    if not lessons and sources:
        with conn:
            build(conn, pid)
    with conn:
        book_plan = compile_book_plan(conn, pid, g.project["name"])
    book_summaries = book_plan["book_summaries"]
    chapters = book_plan["chapters"]
    intro = book_plan["introduction"]

    lines = [
        f"# {markdown_text(g.project['name'])}",
        "",
        f"*{markdown_text(book_plan['subtitle'])}*",
        "",
    ]
    if intro["paragraphs"]:
        lines.append("## Introduction\n")
        for para in intro["paragraphs"]:
            lines.append(markdown_text(para) + "\n")
        for arc in intro.get("arcs") or []:
            lines.append(f"- **{markdown_text(arc['name'])}** ({markdown_text(arc['chapter_range'])}): {markdown_text(arc['summary'])}")
        lines.append("")

    lines.extend(["## Part I: Per-Book Executive Digests", ""])
    for idx, bsum in enumerate(book_summaries, 1):
        lines.append(f"### Book {idx}: {markdown_text(bsum['title'])}")
        if bsum["executive_summary"]:
            lines.append(markdown_text(bsum["executive_summary"]) + "\n")
        if bsum["key_concepts"]:
            lines.append("**Key concepts:** " + ", ".join(markdown_text(c) for c in bsum["key_concepts"][:8]) + "\n")
    lines.extend([
        "## Part II: Unified Master Textbook — Table of Contents",
        "",
    ])
    for ch in chapters:
        lines.append(f"{ch['chapter_no']}. {markdown_text(ch['title'])}")
    for ch in chapters:
        kicker_line = f"*{markdown_text(ch['kicker'])}*\n\n" if ch.get("kicker") else ""
        lines.append(f"\n---\n\n{kicker_line}## Chapter {ch['chapter_no']}: {markdown_text(ch['title'])}\n")
        lines.append(f"*{markdown_text(ch['subtitle'])}*\n")
        if ch.get("sections"):
            for sec in ch["sections"]:
                if len(ch["sections"]) > 1 or sec["title"].casefold() != ch["title"].casefold():
                    lines.append(f"### {markdown_text(sec['title'])}\n")
                for para in sec["paragraphs"]:
                    lines.append(markdown_text(para) + "\n")
                if sec["from_other_books"]:
                    lines.append("**FROM THE OTHER BOOKS** *(Converging evidence from companion sources)*\n")
                    for ob in sec["from_other_books"]:
                        lines.append(f"- **{markdown_text(ob['book'])}:** “{markdown_text(ob['quote'])}” ({markdown_text(ob['page'])})")
                    lines.append("")
                if sec["where_books_differ"]:
                    wbd = sec["where_books_differ"]
                    lines.append(f"**WHERE THE BOOKS DIFFER** — *{markdown_text(wbd['axis'])}*\n")
                    for pos in wbd["positions"]:
                        lines.append(f"- **{markdown_text(pos['tag'])}:** {markdown_text(pos['stance'])}")
                    lines.append(f"- **Synthesis:** {markdown_text(wbd['synthesis'])}\n")
                for ex in sec["exercises"]:
                    lines.append(f"> **NOW YOU TRY! — {markdown_text(ex['title'])}:** {markdown_text(ex['body'])}\n")
        else:
            for para in ch["paragraphs"]:
                lines.append(markdown_text(para) + "\n")
        if ch["callout"]:
            lines.append(f"> **Core Scientific Principle:** {markdown_text(ch['callout'])}\n")
        if ch["cross_note"]:
            lines.append(f"*{markdown_text(ch['cross_note'])}*\n")
        if ch.get("summary_points"):
            lines.append("### Summary\n")
            for pt in ch["summary_points"]:
                lines.append(f"- {markdown_text(pt)}")
            lines.append("")
        if ch["questions"]:
            lines.append("### Chapter Review\n")
            for q in ch["questions"]:
                lines.append(f"- {markdown_text(q)}")
            lines.append("")
        lines.append("### References\n")
        for ref in ch["citations"]:
            if ref["kind"] == "web":
                where = f"Web · <{ref['web_url']}>" if ref["web_url"] else "Web source"
            else:
                where = f"p. {ref['page_no']}"
            lines.append(f"- {markdown_text(ref['title'])} · {where}")

    if book_plan["conclusion"]["passages"]:
        lines.append("\n---\n\n## Conclusion\n")
        for p in book_plan["conclusion"]["passages"]:
            lines.append(f"{markdown_text(p['text'])} *({markdown_text(p['source'])}, {markdown_text(p['page'])})*\n")
    if book_plan["glossary"]:
        lines.append("\n## Glossary\n")
        for item in book_plan["glossary"]:
            lines.append(f"- **{markdown_text(item['term'])}** — {markdown_text(item['definition'])} ({markdown_text(item['source'])}, {markdown_text(item['page'])})")
    if book_plan["index_terms"]:
        lines.append("\n## Index\n")
        for item in book_plan["index_terms"]:
            chs = ", ".join(f"Ch. {c}" for c in item["chapters"])
            lines.append(f"- **{markdown_text(item['term'])}** — {chs}")
    return Response(
        "\n".join(lines) + "\n",
        mimetype="text/markdown",
        headers={"Content-Disposition": "attachment; filename=authored-book.md"},
    )


@bp.get("/projects/<int:pid>/curriculum.md")
def export(pid):
    lines = ["# " + markdown_text(g.project["name"])]
    for index, lesson in enumerate(outline(db(), pid), 1):
        lines.append(f"\n## {index}. {markdown_text(lesson['title'])}\n")
        lines.append(f"**Study point** — {markdown_text(lesson['study_point'])}\n")
        if lesson["keywords"]:
            lines.append("**Key concepts** — " + ", ".join(markdown_text(k) for k in lesson["keywords"]) + "\n")
        seen = set()
        # Cite each page once and place the study point's source first.
        for ref in [lesson["source"], *lesson["refs"]]:
            key = ref["source_id"], ref["page_no"]
            if key in seen:
                continue
            seen.add(key)
            if ref["kind"] == "web":
                where = f"Web · <{ref['web_url']}>" if ref["web_url"] else "Web source"
            else:
                where = f"p. {ref['page_no']}"
            lines.append(f"- {markdown_text(ref['title'])} · {where}")
        if lesson["questions"]:
            lines.append(f"\n**Review prompt** — {markdown_text(lesson['questions'][0])}")
    return Response("\n".join(lines) + "\n", mimetype="text/markdown",
                    headers={"Content-Disposition": "attachment; filename=curriculum.md"})


@bp.get("/projects/<int:pid>/flashcards.csv")
def export_flashcards(pid):
    """Export Anki-compatible CSV flashcards from canonical lessons."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Question", "Answer", "Sources", "Tags"])
    for lesson in outline(db(), pid):
        question = lesson["questions"][0] if lesson["questions"] else f"What is {lesson['title']}?"
        answer = lesson["summary"] or lesson["study_point"]
        cites = "; ".join(
            f"{r['title']} ({'Web' if r['kind'] == 'web' else 'p. ' + str(r['page_no'])})"
            for r in lesson["refs"]
        )
        tags = " ".join(k.replace(" ", "_") for k in lesson["keywords"][:4])
        writer.writerow([question, answer, cites, tags])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=flashcards.csv"},
    )


def markdown_text(text):
    text = MARKDOWN_SPECIAL.sub(r"\\\1", " ".join(text.split()))
    text = LEADING_LIST_MARKER.sub(lambda match: match[0][:-1] + "\\" + match[0][-1], text)
    return BARE_WEB_LINK.sub(lambda match: match[0][:-1] + "\\" + match[0][-1], text)
