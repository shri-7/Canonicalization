import os
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, abort, flash, g, redirect, render_template, request, url_for

from . import curriculum, intake, search
from .db import Passage, add_source, close, db, initialize


def create_app(config=None):
    app = Flask(__name__, instance_relative_config=True)
    app.config.update(DATABASE=Path(app.instance_path) / "canon.sqlite3",
                      SECRET_KEY=os.urandom(32), MAX_CONTENT_LENGTH=100 * 1024 * 1024,
                      TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    if config:
        app.config.update(config)
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    app.teardown_appcontext(close)
    with app.app_context():
        initialize()
    for module in (intake, search, curriculum):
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
            curriculum.build(conn, pid)
        flash("Sample loaded in a separate project. Try searching for retrieval practice.")
        return redirect(url_for("intake.library", pid=pid))

    @app.get("/projects/<int:pid>/team")
    def team(pid):
        return render_template("team.html")

    return app
