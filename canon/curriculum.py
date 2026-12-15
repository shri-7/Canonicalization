"""Build a conservative, source-backed curriculum and export a cited study outline."""
from collections import defaultdict
import re
from unicodedata import normalize
from urllib.parse import quote

from flask import Blueprint, Response, flash, g, redirect, render_template, request, url_for

from .db import db

bp = Blueprint("curriculum", __name__)

PREFIX = re.compile(
    r"^(?:(?:chapter|part|unit|lesson|section)\s+(?:\d+|[ivxlcdm]+)\b|\d+(?:\.\d+)*[.)]?(?=\s))"
    r"[\s·:–—.-]*", re.I)
STOP = set("a and are as at be by for from in into is it of on or that the this to with".split())
GENERIC = set("introduction chapter summary overview examples review conclusion notes exercise exercises".split())
NEGATION = set("no not never cannot without neither".split())
OPPOSITES = (("increase", "decrease"), ("improve", "impair"), ("help", "harm"),
             ("higher", "lower"), ("benefit", "risk"))


def _words(text):
    result = set()
    for token in re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()):
        if token not in STOP:
            result.add(token.removesuffix("s") if len(token) > 4 else token)
    return result


def _describe(row):
    raw = " ".join(row["heading"].split())
    title = PREFIX.sub("", raw) or raw or "Untitled"
    body = row["body"].strip()
    if body.startswith(raw) and len(body) > len(raw):
        body = body[len(raw):].lstrip(" ·–—:-") or body
    return (title, _words(title), _words(body[:1500]))


def _compatible(original, candidate):
    """Compare to the first topic only. This prevents transitive chains of weak matches."""
    _, a, left = original
    _, b, right = candidate
    shared = a & b
    if not shared:
        return False
    x, y = a | left, b | right
    if bool(x & NEGATION) != bool(y & NEGATION):
        return False
    if any((high in x and low in y) or (low in x and high in y)
           for high, low in OPPOSITES):
        return False
    if a == b and len(a) >= 2 and a - GENERIC:
        return True
    # Ambiguous short titles and near matches need independent textual support.
    common = (left & right) - a - b
    if not common:
        return False
    if a == b:
        return left == right or (len(common) >= 2 and len(common) / min(len(left), len(right)) >= .25)
    return (len(shared) >= 2 and len(shared) / len(a | b) >= .6
            and len(common) >= 2 and len(common) / min(len(left), len(right)) >= .25)


def _groups(rows):
    """Candidate lookup is bounded even when many books repeat generic headings."""
    index = defaultdict(list)
    anchors, groups = [], []
    for row in rows:
        desc = _describe(row)
        keys = desc[1]
        candidates = set()
        for key in keys:
            candidates.update(index[key][-48:])
        match = None
        for i in sorted(candidates):
            first = groups[i][0]
            # Multiple page-bounded chunks from one section are one lesson.
            if first["source_id"] == row["source_id"] and first["heading"] == row["heading"]:
                match = i
                break
            if _compatible(anchors[i], desc):
                match = i
                break
        if match is None:
            match = len(groups)
            groups.append([])
            anchors.append(desc)
            for key in keys:
                index[key].append(match)
        groups[match].append(row)
    return [(anchor[0], group) for anchor, group in zip(anchors, groups)]


def build(conn, project_id):
    # Acquire the write transaction before reading. Failure rolls back the old outline.
    conn.execute("DELETE FROM lessons WHERE project_id=?", (project_id,))
    groups = _groups(conn.execute(
        """SELECT p.* FROM passages p JOIN sources s ON p.source_id=s.id
           WHERE s.project_id=? ORDER BY s.id,p.position""", (project_id,)
    ))
    for pos, (title, group) in enumerate(groups, 1):
        lesson = conn.execute(
            "INSERT INTO lessons(project_id,position,title) VALUES(?,?,?)",
            (project_id, pos, title),
        ).lastrowid
        conn.executemany("INSERT INTO evidence(lesson_id,passage_id) VALUES(?,?)",
                         ((lesson, r["id"]) for r in group))
    return len(groups)


def _study_point(refs):
    """Take a short passage directly from a book, with a traceable fallback."""
    for ref in sorted(refs, key=lambda ref: ref["kind"] == "web"):
        text = " ".join(ref["body"].split())
        heading = ref["heading"]
        if text.startswith(heading + " "):
            text = text[len(heading):].strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if len(sentence.split()) >= 4 and not sentence.startswith(("Figure ", "Table ")):
                return _shorten(sentence), ref
    return _shorten(refs[0]["body"]), refs[0]


def _shorten(text):
    text = " ".join(text.split())
    return text if len(text) <= 185 else text[:184].rsplit(" ", 1)[0] + "…"


def outline(conn, project_id):
    rows = conn.execute(
        """SELECT l.id AS lesson_id,l.title AS topic,l.position,p.id,p.body,p.heading,p.page_no,
                  s.id AS source_id,s.title,s.uri,s.kind
           FROM lessons l JOIN evidence e ON e.lesson_id=l.id
           JOIN passages p ON p.id=e.passage_id JOIN sources s ON s.id=p.source_id
           WHERE l.project_id=? AND s.project_id=l.project_id
           ORDER BY l.position,s.id,p.position""", (project_id,)
    )
    lessons = {}
    for row in rows:
        lesson = lessons.setdefault(row["lesson_id"], {
            "id": row["lesson_id"], "title": row["topic"], "refs": []})
        lesson["refs"].append(row)
    for lesson in lessons.values():
        refs = lesson["refs"]
        lesson["point"], lesson["source"] = _study_point(refs)
        lesson["source_count"] = len({r["source_id"] for r in refs})
    return list(lessons.values())


@bp.route("/projects/<int:pid>/curriculum", methods=["GET", "POST"])
def show(pid):
    if request.method == "POST":
        with db() as conn:
            count = build(conn, pid)
        flash(f"Built {count} lessons." if count else "Add a source first.")
        return redirect(url_for("curriculum.show", pid=pid))
    sources = db().execute("SELECT count(*) FROM sources WHERE project_id=?", (pid,)).fetchone()[0]
    return render_template("curriculum.html", lessons=outline(db(), pid), sources=sources)


def _markdown(text):
    flat = " ".join(text.split()).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"([\\\x60*_{}\[\]()#+!|~])", r"\\\1", flat)


def _citation(ref):
    where = (quote(ref["uri"], safe=":/%._-") if ref["kind"] == "web"
             else f"p. {ref['page_no']}")
    return f"{_markdown(ref['title'])} · {where}"


@bp.get("/projects/<int:pid>/curriculum.md")
def export(pid):
    lines = ["# " + _markdown(g.project["name"])]
    for index, lesson in enumerate(outline(db(), pid), 1):
        lines.append(f"\n## {index}. {_markdown(lesson['title'])}\n")
        lines.append(f"> {_markdown(lesson['point'])}\n")
        lines.append(f"Study point from {_citation(lesson['source'])}\n")
        seen = set()
        for ref in lesson["refs"]:
            key = ref["source_id"], ref["page_no"]
            if key not in seen:
                lines.append("- " + _citation(ref))
                seen.add(key)
    return Response("\n".join(lines) + "\n", mimetype="text/markdown",
                    headers={"Content-Disposition": "attachment; filename=curriculum.md"})
