import os
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, url_for

from . import curriculum, editions, intake, search
from .db import Passage, add_source, close, db, initialize, project_stats
from .embeddings import active_model_name, compute_backend_label, ensure_project_vectors
from .summarizer import ensure_project_summaries


def create_app(config=None):
    app = Flask(__name__, instance_relative_config=True)
    trusted = [
        "localhost", "127.0.0.1",
        ".ngrok-free.app", ".ngrok-free.dev", ".ngrok.app", ".ngrok.io",
    ]
    extra_host = os.environ.get("CANON_PUBLIC_HOST", "").strip()
    if extra_host:
        trusted.append(extra_host)
    app.config.update(DATABASE=Path(app.instance_path) / "canon.sqlite3",
                      SECRET_KEY=os.urandom(32), MAX_CONTENT_LENGTH=100 * 1024 * 1024,
                      TRUSTED_HOSTS=trusted)
    if config:
        app.config.update(config)
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    app.teardown_appcontext(close)
    with app.app_context():
        initialize()
    for module in (intake, search, curriculum, editions):
        app.register_blueprint(module.bp)

    @app.before_request
    def load():
        if request.method == "POST" and request.origin and urlparse(request.origin).netloc != request.host:
            abort(403)
        if request.endpoint == "static":
            return
        g.projects = db().execute("SELECT * FROM projects ORDER BY id DESC").fetchall()
        pid = (request.view_args or {}).get("pid")
        g.project = next((p for p in g.projects if p["id"] == pid), None)
        if pid is not None and g.project is None:
            abort(404)

    @app.errorhandler(413)
    def too_large(_error):
        return "Upload exceeded 100 MB. Split the upload into smaller batches.", 413

    @app.get("/")
    def home():
        return redirect(url_for("intake.library", pid=g.projects[0]["id"]))

    @app.post("/projects")
    def new_project():
        name = request.form.get("name", "").strip()
        if not 1 <= len(name) <= 80:
            flash("Use a project name of 1–80 characters.")
            return redirect(url_for("home"))
        with db() as conn:
            pid = conn.execute("INSERT INTO projects(name) VALUES(?)", (name,)).lastrowid
        return redirect(url_for("intake.library", pid=pid))

    @app.post("/sample")
    def sample():
        books = {
            "Study strategies": [
                ("Retrieval practice", "Close the textbook and recall its main argument. Check the answer against the source."),
                ("Spacing", "Spread study sessions across several days. Return to difficult questions more often."),
            ],
            "Memory workshop": [
                ("Retrieval practice", "A short self-test reveals gaps in memory. Use feedback to correct mistakes."),
                ("Interleaving", "Alternate between different kinds of problems to practise choosing a method."),
            ],
        }
        with db() as conn:
            pid = conn.execute("INSERT INTO projects(name) VALUES('Learning & memory')").lastrowid
            for title, items in books.items():
                add_source(conn, pid, kind="sample", title=title, digest=sha256(title.encode()).hexdigest(),
                           page_count=len(items), passages=[Passage(i,h,b) for i,(h,b) in enumerate(items,1)])
            ensure_project_vectors(conn, pid)
            curriculum.build(conn, pid)
        flash("Sample loaded in a separate project. Try searching for retrieval practice.")
        return redirect(url_for("intake.library", pid=pid))

    @app.get("/projects/<int:pid>/team")
    def team(pid):
        return render_template("team.html")

    @app.get("/api/projects/<int:pid>/stats")
    def api_stats(pid):
        stats = project_stats(db(), pid)
        stats["embed_model"] = active_model_name()
        stats["compute_backend"] = compute_backend_label()
        return jsonify(stats)

    @app.get("/api/projects/<int:pid>/search")
    def api_search(pid):
        query = request.args.get("q", "").strip()[:300]
        kind = request.args.get("kind")
        if kind not in {"book", "web"}:
            kind = None
        try:
            limit = max(1, min(25, int(request.args.get("limit", 8))))
        except ValueError:
            limit = 8
        hits = search.retrieve(db(), pid, query, limit=limit, kind=kind)
        evidence, _ = search.prepare_evidence(query, hits)
        brief = search.synthesize_brief(query, hits)
        humanized = search.humanize_search_response(query, hits, brief)
        return jsonify({
            "query": query,
            "embed_model": active_model_name(),
            "count": len(hits),
            "best_excerpt": {"hit_index": evidence[0], "text": evidence[1]} if evidence else None,
            "humanized": humanized,
            "brief": brief,
            "hits": hits,
        })

    @app.get("/api/projects/<int:pid>/curriculum")
    def api_curriculum(pid):
        lessons = curriculum.outline(db(), pid)
        return jsonify({"project_id": pid, "count": len(lessons), "lessons": lessons})

    @app.get("/api/projects/<int:pid>/summaries")
    def api_summaries(pid):
        conn = db()
        with conn:
            summaries = ensure_project_summaries(conn, pid)
        return jsonify({
            "project_id": pid,
            "embed_model": active_model_name(),
            "count": len(summaries),
            "summaries": summaries,
        })

    return app
