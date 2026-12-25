import os
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, abort, g, jsonify, redirect, request, url_for

from . import curriculum, editions, intake, search, textbooks
from .db import close, db, initialize, project_stats
from .embeddings import active_model_name, compute_backend_label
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
    for module in (intake, search, curriculum, editions, textbooks):
        suffix = module.bp.url_prefix or ""
        app.register_blueprint(module.bp, url_prefix="/library/<int:pid>" + suffix)
        # Keep existing bookmarks and pending submissions usable after the UI change.
        app.register_blueprint(module.bp, name_prefix="legacy", url_prefix="/projects/<int:pid>" + suffix)

    @app.before_request
    def load():
        if request.method == "POST" and request.origin and urlparse(request.origin).netloc != request.host:
            abort(403)
        pid = (request.view_args or {}).get("pid")
        if pid is None:
            return
        library = db().execute("SELECT id, name FROM projects WHERE id=?", (pid,)).fetchone()
        if library is None:
            abort(404)
        g.library = dict(library)
        if library["name"] == "My first project":
            g.library["name"] = "My library"

    @app.errorhandler(413)
    def too_large(_error):
        return "Upload exceeded 100 MB. Split the upload into smaller batches.", 413

    @app.get("/")
    def home():
        # Prefer the newest populated library on installations with older collections.
        row = db().execute("""SELECT id FROM projects p
                            ORDER BY EXISTS (SELECT 1 FROM sources s WHERE s.project_id=p.id) DESC,
                            p.id DESC LIMIT 1""").fetchone()
        return redirect(url_for("intake.library", pid=row["id"]))

    @app.get("/projects/<int:pid>/team")
    def team(pid):
        # Older bookmarks should open the project without exposing sprint instructions.
        return intake.library(pid)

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
