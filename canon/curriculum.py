"""Member 3: build a source-backed outline, render it and export Markdown."""
from collections import OrderedDict

from flask import Blueprint, Response, flash, g, redirect, render_template, request, url_for

from .db import db

bp = Blueprint("curriculum", __name__)


def build(conn, project_id):
    rows = conn.execute(
        """SELECT p.*,s.title,s.kind,s.uri FROM passages p
           JOIN sources s ON p.source_id=s.id WHERE s.project_id=?
           ORDER BY s.id,p.position""", (project_id,)
    )
    topics = OrderedDict()
    for row in rows:
        key = " ".join(row["heading"].casefold().split())
        topics.setdefault(key, []).append(row)
    conn.execute("DELETE FROM lessons WHERE project_id=?", (project_id,))
    for pos, group in enumerate(topics.values(), 1):
        lesson = conn.execute(
            "INSERT INTO lessons(project_id,position,title) VALUES(?,?,?)",
            (project_id, pos, group[0]["heading"]),
        ).lastrowid
        conn.executemany("INSERT INTO evidence(lesson_id,passage_id) VALUES(?,?)",
                         ((lesson, r["id"]) for r in group))
    return len(topics)


def outline(conn, project_id):
    rows = conn.execute(
        """SELECT l.id,l.title AS topic,l.position,p.body,p.page_no,s.title,s.uri,s.kind
           FROM lessons l JOIN evidence e ON e.lesson_id=l.id
           JOIN passages p ON p.id=e.passage_id JOIN sources s ON s.id=p.source_id
           WHERE l.project_id=? ORDER BY l.position,s.id,p.position""", (project_id,)
    )
    lessons = {}
    for row in rows:
        lessons.setdefault(row["id"], {"title": row["topic"], "refs": []})["refs"].append(row)
    return list(lessons.values())


@bp.route("/projects/<int:pid>/curriculum", methods=["GET", "POST"])
def show(pid):
    if request.method == "POST":
        conn = db()
        with conn:
            count = build(conn, pid)
        flash(f"Built {count} lessons." if count else "Add a source first.")
        return redirect(url_for("curriculum.show", pid=pid))
    return render_template("curriculum.html", lessons=outline(db(), pid))


@bp.get("/projects/<int:pid>/curriculum.md")
def export(pid):
    lines = ["# " + g.project["name"]]
    for index, lesson in enumerate(outline(db(), pid), 1):
        lines.append(f"\n## {index}. {lesson['title']}\n")
        for ref in lesson["refs"]:
            where = ref["uri"] or f"p. {ref['page_no']}"
            lines.append(f"- {ref['title']} · {where}")
    return Response("\n".join(lines) + "\n", mimetype="text/markdown",
                    headers={"Content-Disposition": "attachment; filename=curriculum.md"})
