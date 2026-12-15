"""Member 3: build a source-backed outline, render it and export Markdown."""
import re
from collections import defaultdict
from unicodedata import normalize
from urllib.parse import quote, urlsplit

from flask import Blueprint, Response, flash, g, redirect, render_template, request, url_for

from .db import db

bp = Blueprint("curriculum", __name__)

CHAPTER_PREFIX = re.compile(
    r"^(?:(?:chapter|unit|section|part|lesson)\s+(?:\d+(?:\.\d+)*|[ivxlcdm]+)\b\s*[.:)·\-–—]?\s*"
    r"|\d+(?:\.\d+)*[.)]\s+|\d+(?:\.\d+)+\s+)", re.I
)
HEADING_WORD = re.compile(r"[^\W_]+(?:\+\+|#)?|[<>≤≥=±%]|[+−-](?=\d)")
BODY_WORD = re.compile(r"[^\W\d_]{3,}")
GENERIC_HEADINGS = {
    "abstract", "appendix", "bibliography", "case study", "conclusion", "contents",
    "discussion", "examples", "exercises", "foreword", "glossary", "index",
    "introduction", "learning objectives", "methods", "overview", "preface",
    "references", "results", "review", "summary", "table of contents",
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


def build(conn, project_id):
    # Take the write lock before reading sources so an upload cannot race a rebuild.
    conn.execute("DELETE FROM lessons WHERE project_id=?", (project_id,))
    rows = conn.execute(
        """SELECT p.id,p.source_id,p.heading,p.body FROM passages p
           JOIN sources s ON p.source_id=s.id WHERE s.project_id=?
           ORDER BY s.id,p.position""", (project_id,)
    )
    groups = []
    exact = defaultdict(list)
    candidates = defaultdict(list)
    for row in rows:
        heading = normalize("NFKC", row["heading"]).casefold().strip()
        words = tuple(HEADING_WORD.findall(CHAPTER_PREFIX.sub("", heading)))
        generic = (not words or " ".join(words) in GENERIC_HEADINGS
                   or re.fullmatch(r"page\s+\d+", heading))
        # Headings such as "Introduction" carry meaning only within their own source.
        key = (row["source_id"] if generic else None, words or (heading,))
        direction = claim_direction(row["body"])
        existing = [group for group, initial in exact[key] if consistent(direction, initial)]
        if len(existing) == 1:
            existing[0].append(row)
            continue

        group = None
        topic = topic_words(words)
        eligible = not generic and len(topic) >= 2
        if eligible and not existing:
            terms = supporting_words(row["body"], topic)
            # Check first-seen headings and passages only, to avoid chains of weak matches.
            matches = [
                candidate for candidate, earlier_terms, earlier_direction in candidates[topic]
                if candidate[0]["source_id"] != row["source_id"]
                and consistent(direction, earlier_direction)
                and supports_match(terms, earlier_terms)
            ]
            if len(matches) == 1:
                group = matches[0]

        if group is None:
            group = []
            groups.append(group)
            if eligible and not existing:
                candidates[topic].append((group, terms, direction))
        group.append(row)
        exact[key].append((group, direction))

    for pos, group in enumerate(groups, 1):
        lesson = conn.execute(
            "INSERT INTO lessons(project_id,position,title) VALUES(?,?,?)",
            (project_id, pos, CHAPTER_PREFIX.sub("", group[0]["heading"]) or group[0]["heading"]),
        ).lastrowid
        conn.executemany("INSERT INTO evidence(lesson_id,passage_id) VALUES(?,?)",
                         ((lesson, r["id"]) for r in group))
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
        """SELECT l.id,l.title AS topic,l.position,p.id AS passage_id,p.source_id,p.heading,p.body,p.page_no,s.title,s.uri,s.kind
           FROM lessons l JOIN evidence e ON e.lesson_id=l.id
           JOIN passages p ON p.id=e.passage_id JOIN sources s ON s.id=p.source_id
           WHERE l.project_id=? AND s.project_id=l.project_id ORDER BY l.position,s.id,p.position""", (project_id,)
    )
    lessons = {}
    for row in rows:
        if row["id"] not in lessons:
            lessons[row["id"]] = {
                "id": row["id"], "title": row["topic"], "refs": [],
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
        lesson["source_count"] = len({r["source_id"] for r in refs})
    return list(lessons.values())


@bp.route("/projects/<int:pid>/curriculum", methods=["GET", "POST"])
def show(pid):
    if request.method == "POST":
        conn = db()
        with conn:
            count = build(conn, pid)
        flash(f"Built {count} lessons." if count else "Add a source first.")
        return redirect(url_for("curriculum.show", pid=pid))
    sources = db().execute("SELECT count(*) FROM sources WHERE project_id=?", (pid,)).fetchone()[0]
    return render_template("curriculum.html", lessons=outline(db(), pid), sources=sources)


@bp.get("/projects/<int:pid>/curriculum.md")
def export(pid):
    lines = ["# " + markdown_text(g.project["name"])]
    for index, lesson in enumerate(outline(db(), pid), 1):
        lines.append(f"\n## {index}. {markdown_text(lesson['title'])}\n")
        lines.append(f"**Study point** — {markdown_text(lesson['study_point'])}\n")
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
    return Response("\n".join(lines) + "\n", mimetype="text/markdown",
                    headers={"Content-Disposition": "attachment; filename=curriculum.md"})


def markdown_text(text):
    text = MARKDOWN_SPECIAL.sub(r"\\\1", " ".join(text.split()))
    text = LEADING_LIST_MARKER.sub(lambda match: match[0][:-1] + "\\" + match[0][-1], text)
    return BARE_WEB_LINK.sub(lambda match: match[0][:-1] + "\\" + match[0][-1], text)
