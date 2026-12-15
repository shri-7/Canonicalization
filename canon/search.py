"""Member 2: local retrieval and optional enrichment."""
import re

from flask import Blueprint, render_template, request

from .db import db
from .generation import generate

bp = Blueprint("search", __name__)
STOP = set("a an the do how can what is are and or i in of to for does why who".split())


def retrieve(conn, project_id, query, limit=6):
    terms = list(dict.fromkeys(
        word for word in re.findall(r"\w+", query.lower()) if word not in STOP
    ))[:16]
    if not terms:
        return []
    match = " OR ".join(f'"{term}"' for term in terms)
    return conn.execute(
        """SELECT p.*,s.title,s.kind,s.uri,bm25(passage_index,3,1) AS score
           FROM passage_index JOIN passages p ON passage_index.rowid=p.id
           JOIN sources s ON p.source_id=s.id
           WHERE passage_index MATCH ? AND s.project_id=?
           ORDER BY score,p.id LIMIT ?""", (match, project_id, limit)
    ).fetchall()


@bp.route("/projects/<int:pid>/search", methods=["GET", "POST"])
def find(pid):
    query = request.values.get("q", "").strip()[:300]
    hits = retrieve(db(), pid, query)
    answer = None
    if hits and request.method == "POST" and request.form.get("generate"):
        answer = generate(query, hits)
    return render_template("search.html", q=query, hits=hits, answer=answer)
