"""Local textbook jobs with durable provenance and atomic publication."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import re
from time import perf_counter
from uuid import uuid4

import numpy as np
from flask import Blueprint, abort, current_app, redirect, render_template, request, send_file, url_for

from . import (
    canonical,
    documents,
    embeddings,
    textbook_pdf,
    reading,
    latex_book,
    guide,
    guide_books,
    guide_pdf,
    study_book,
)
from .db import db
from .editions import _sources

bp = Blueprint("textbooks", __name__, url_prefix="/textbooks")
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="textbook")


# Milestones reflect completed work. Layout passes have no known count in advance.
STEPS = {
    "Reading source pages": 0,
    "Checking the local index": 12,
    "Restoring paragraphs and headings": 20,
    "Grouping concepts": 25,
    "Checking duplicates": 37,
    "Ordering chapters": 50,
    "Collecting chapter passages": 55,
    "Checking passages against source pages": 60,
    "Training on the selected chapters": 62,
    "Scoring relevance to each chapter": 65,
    "Linking related chapters and selecting passages": 70,
    "Building the research guide": 62,
    "Selecting passages from your sources": 62,
    "Assembling the textbook": 62,
    "Preparing the PDF": 75,
    "Saving the textbook": 98,
}
TASK = "Task · "


def completion(state, stage):
    if state == "ready":
        return 100
    if stage.startswith("Fitting the book to "):
        return 75
    if stage.startswith("Testing chapter relevance · "):
        return 67
    check = re.fullmatch(r"Checking PDF pages · (\d+) of (\d+)", stage)
    if check:
        done, total = map(int, check.groups())
        return 80 + min(17, 17 * done // max(1, total))
    return STEPS.get(stage, 0)


def task_history(conn, pid, job):
    rows = conn.execute(
        """SELECT stage, milliseconds FROM book_timings
           WHERE book=? AND stage LIKE ? AND EXISTS
             (SELECT 1 FROM textbooks WHERE id=? AND project_id=?) ORDER BY rowid""",
        (job, TASK + "%", job, pid),
    )
    return [
        dict(name=stage.removeprefix(TASK), duration=f"{ms:.0f} ms" if ms >= 1 else "<1 ms")
        for stage, ms in rows
    ]


def _sources_for(conn, pid, job):
    return [
        dict(r)
        for r in conn.execute(
            """
        SELECT s.* FROM textbook_sources t JOIN sources s ON s.id=t.source_id
        WHERE t.book=? AND s.project_id=? ORDER BY s.title COLLATE NOCASE,s.digest""",
            (job, pid),
        )
    ]


def _pages(conn, pid, job):
    return conn.execute(
        """
        SELECT p.*,s.title FROM document_pages p JOIN sources s ON p.source_id=s.id
        JOIN textbook_sources t ON t.source_id=p.source_id
        WHERE s.project_id=? AND t.book=? ORDER BY s.title,p.page_no""",
        (pid, job),
    ).fetchall()


def _compile(pid, job, title, mode):
    conn = db()

    current_task = None
    started = None

    def finish_task():
        if current_task:
            conn.execute("INSERT INTO book_timings VALUES(?,?,?)",
                         (job, TASK + current_task, documents.elapsed(started)))

    def progress(stage):
        nonlocal current_task, started
        name = stage if stage.startswith("Fitting the book to ") else stage.partition(" · ")[0]
        with conn:
            if not conn.execute(
                """UPDATE textbooks SET state='running',stage=?
                                    WHERE id=? AND project_id=?""",
                (stage, job, pid),
            ).rowcount:
                raise ValueError("Selection no longer exists")
            if name != current_task:
                finish_task()
                current_task, started = name, perf_counter()

    progress("Reading source pages")
    sources = _sources_for(conn, pid, job)
    with conn:
        for s in sources:
            if not conn.execute("SELECT 1 FROM document_pages WHERE source_id=?", (s["id"],)).fetchone():
                pages = documents.from_passages(conn, s["id"], s["page_count"], legacy=True)
                documents.store(conn, s["id"], s["title"], pages)
    pages = _pages(conn, pid, job)
    if len(pages) != sum(s["page_count"] for s in sources):
        raise ValueError("Incomplete page inventory")
    progress("Checking the local index")
    start = perf_counter()
    with conn:
        embeddings.ensure_project_vectors(conn, pid)
    index_time = documents.elapsed(start)
    blocks = [
        dict(row)
        for row in conn.execute(
            """
        SELECT b.*,s.title FROM content_blocks b JOIN sources s ON b.source_id=s.id
        JOIN textbook_sources t ON t.source_id=s.id WHERE s.project_id=? AND t.book=?
        ORDER BY s.title COLLATE NOCASE,s.digest,b.page_no,b.ordinal""",
            (pid, job),
        )
    ]
    # Only compatible paragraph vectors can corroborate a heading match.
    # Decisions to remove content use no vector threshold.
    by_id = {b["id"]: b for b in blocks}
    model = embeddings.active_model_name()
    for block, blob in conn.execute(
        """
        SELECT x.block,v.vector FROM block_chunks x JOIN passage_vectors v ON x.passage=v.passage_id
        JOIN content_blocks b ON b.id=x.block JOIN textbook_sources t ON t.source_id=b.source_id
        JOIN sources s ON s.id=b.source_id WHERE t.book=? AND s.project_id=? AND v.model=?
        AND v.revision=? AND v.preprocessing=? AND v.dims=? AND length(v.vector)=?
        AND b.category='paragraph'""",
        (
            job,
            pid,
            model,
            embeddings.model_revision(model),
            embeddings.PREPROCESSING,
            embeddings.DIMS,
            4 * embeddings.DIMS,
        ),
    ):
        v = np.frombuffer(blob, dtype=np.float32)
        if np.isfinite(v).all():
            current = by_id[block]
            current["vector"] = current.get("vector", 0) + v
    progress("Restoring paragraphs and headings")
    reading.reflow(blocks)
    study = mode in study_book.RATIOS and len(pages) >= 12
    if study:
        study_book.prepare(blocks)
    elif mode in (*study_book.RATIOS, "brief"):
        guide_books.prepare(blocks)
    chapters, edges, timings = canonical.assemble(blocks, progress)
    if study:
        title = title or (
            sources[0]["title"].replace("_", " ") if len(sources) == 1 else "Study edition"
        )
        start = perf_counter()
        review = {}
        pdf, latex, output_pages = study_book.publish(
            chapters, title, len(pages), mode, progress, timings, review
        )
        timings["PDF export (LaTeX)" if latex else "PDF export (local layout)"] = (
            documents.elapsed(start) - timings["Passage ranking and training"] - timings["PDF verification"]
        )
    elif mode in ("research", "brief", "third", "half"):
        progress("Building the research guide")
        start = perf_counter()
        title = title or (
            sources[0]["title"].replace("_", " ") if len(sources) == 1 else "Research guide"
        )
        plan = guide.build(chapters, title)
        timings["Research guide"] = documents.elapsed(start)
    elif mode == "concise":
        progress("Selecting passages from your sources")
        reading.condense(chapters)
    timings["Index check and new embeddings"] = index_time
    timings["Import indexing"] = conn.execute(
        """
       SELECT coalesce(sum(i.embedding_ms),0) FROM import_cost i
       JOIN textbook_sources t ON t.source_id=i.source_id WHERE t.book=?""",
        (job,),
    ).fetchone()[0]
    for label, key in (
        ("Text extraction", "extraction_ms"),
        ("Image extraction", "visual_ms"),
        ("OCR", "ocr_ms"),
    ):
        timings[label] = sum(p[key] for p in pages)
    if mode == "full":
        progress("Assembling the textbook")
    start = perf_counter()
    title = title or " & ".join(dict.fromkeys(c["name"] for c in chapters[:2]))
    ledger = [
        (job, b["id"], c["part"], c["chapter"], c["name"], b["disposition"], b["reason"], b["retained"])
        for c in chapters
        for b in c["blocks"]
    ]
    if len(ledger) != len(blocks) or not any(c["items"] for c in chapters):
        raise ValueError("No publishable content")
    timings["Assembly"] = documents.elapsed(start)
    if not study:
        progress("Preparing the PDF")
        start = perf_counter()
        if mode != "concise" and mode != "full":
            pdf = latex_book.compile_layout(lambda path: guide_pdf.tex(plan, path))
        else:
            pdf = latex_book.compile_pdf(title, chapters, sources) if mode == "concise" else None
        latex = pdf is not None
        if pdf is None and mode != "concise" and mode != "full":
            pdf = guide_pdf.local(plan)
        if pdf is None:
            pdf = textbook_pdf.render(title, chapters, sources, any(p["warning"] for p in pages))
        timings["PDF export (LaTeX)" if latex else "PDF export (local layout)"] = documents.elapsed(
            start
        )
    progress("Saving the textbook")
    stage = "Complete"
    if study:
        low, target, high = study_book.bounds(len(pages), mode)
        stage = f"Complete · {output_pages} pages · target {target}"
        if review["checked"]:
            stage += f" · {review['checked']} source excerpts checked"
        if review["rejected"]:
            stage += f" · {review['rejected']} unverified candidates omitted"
        if review["missing"]:
            stage += f" · Review needed for {review['missing']} PDF text or citation mismatches"
        if not low <= output_pages <= high:
            stage += " · Outside the requested range"
    with conn:
        conn.executemany("INSERT INTO book_ledger VALUES(?,?,?,?,?,?,?,?)", ledger)
        conn.executemany("INSERT INTO book_edges VALUES(?,?,?,?,?)", ((job, *edge) for edge in edges))
        conn.executemany(
            "INSERT INTO book_timings VALUES(?,?,?)", ((job, k, v) for k, v in timings.items())
        )
        conn.execute(
            """UPDATE textbooks SET title=?,state='ready',stage=?,backend=?,pdf=?
                        WHERE id=? AND project_id=?""",
            (title, stage, embeddings.active_model_name(), pdf, job, pid),
        )
        finish_task()


def run(app, pid, job, title, mode="full"):
    with app.app_context():
        try:
            _compile(pid, job, title, mode)
        except Exception:
            app.logger.exception("Local compilation failed for %s", job)
            conn = db()
            conn.rollback()
            with conn:
                conn.execute(
                    """UPDATE textbooks SET state='failed' WHERE id=? AND project_id=?""", (job, pid)
                )


@bp.post("/")
def create(pid):
    conn = db()
    sources = _sources(conn, pid, request.form.getlist("source"))
    mode = request.form.get("length", "full")
    if mode not in (*study_book.RATIOS, "brief", "concise", "full"):
        abort(400)
    job = uuid4().hex
    title = " ".join(request.form.get("title", "").split())[:140]
    with conn:
        conn.execute(
            """INSERT INTO textbooks(id,project_id,title,state,stage)
                        VALUES(?,?,?,'queued','Waiting for the local worker')""",
            (job, pid, title or "Unified textbook"),
        )
        conn.executemany("INSERT INTO textbook_sources VALUES (?,?)", ((job, s["id"]) for s in sources))
    app = current_app._get_current_object()
    if app.testing:
        run(app, pid, job, title, mode)
    else:
        worker.submit(run, app, pid, job, title, mode)
    return redirect(url_for("textbooks.report", pid=pid, job=job), 303)


@bp.get("/<job>")
def report(pid, job):
    conn = db()
    book = conn.execute(
        "SELECT id,title,state,stage,backend FROM textbooks WHERE id=? AND project_id=?", (job, pid)
    ).fetchone()
    if not book:
        abort(404)
    percent = completion(book["state"], book["stage"])
    if request.args.get("status"):
        return (
            dict(state=book["state"], stage=book["stage"], percent=percent,
                 tasks=task_history(conn, pid, job)),
            200,
            {"Cache-Control": "no-store"},
        )
    preview = request.args.get("preview")
    if request.args.get("download") or preview:
        if book["state"] != "ready":
            abort(409)
        data = conn.execute(
            "SELECT pdf FROM textbooks WHERE id=? AND project_id=?", (job, pid)
        ).fetchone()
        if not data or not data[0]:
            abort(404)
        if preview == "page":
            number = request.args.get("page", type=int) if "page" in request.args else 1
            if number is None or number < 1:
                abort(404)
            try:
                png, count = documents.preview_page(data[0], number)
            except IndexError:
                abort(404)
            response = send_file(BytesIO(png), mimetype="image/png")
            response.headers["X-Page-Count"] = str(count)
            response.headers["Cache-Control"] = "private, no-store"
            return response
        return send_file(
            BytesIO(data[0]),
            mimetype="application/pdf",
            as_attachment=preview != "pdf",
            download_name="unified-textbook.pdf",
        )
    sources = _sources_for(conn, pid, job)
    pages = _pages(conn, pid, job)
    rows = conn.execute(
        """SELECT l.*,b.category,b.section,b.original,b.page_no,s.title,b.picture IS NOT NULL AS visual
         FROM book_ledger l JOIN content_blocks b ON b.id=l.block JOIN sources s ON s.id=b.source_id
         WHERE l.book=? AND s.project_id=? ORDER BY l.chapter,s.title,b.page_no,b.ordinal""",
        (job, pid),
    ).fetchall()
    total = conn.execute(
        """SELECT count(*) FROM content_blocks b
        JOIN textbook_sources t ON t.source_id=b.source_id JOIN sources s ON s.id=b.source_id
        WHERE t.book=? AND s.project_id=?""",
        (job, pid),
    ).fetchone()[0]
    chapters = {}
    for r in rows:
        chapters.setdefault(r["chapter"], []).append(r)
    edges = conn.execute("SELECT * FROM book_edges WHERE book=?", (job,)).fetchall()
    timings = conn.execute("SELECT * FROM book_timings WHERE book=? ORDER BY rowid", (job,)).fetchall()
    timings = [r for r in timings if not r["stage"].startswith(TASK)]
    figures = [r for r in rows if r["category"] in canonical.VISUAL]
    kept = sum(r["retained"] == r["block"] for r in rows)
    merged = sum(r["disposition"] == "merged" for r in rows)
    excluded = sum(r["disposition"] == "excluded" for r in rows)
    failed = sum(r["disposition"] == "failed" for r in rows)
    abridged = sum(r["disposition"] == "abridged" for r in rows)
    joined = sum(r["disposition"] == "joined" for r in rows)
    research = any(t["stage"] in ("Research guide", "Passage ranking and training") for t in timings)
    compact = research and len(rows) > 2000 and not request.args.get("all")
    if compact:
        chapters = {
            n: [b for b in group if b["retained"] == b["block"]] for n, group in chapters.items()
        }
        chapters = {n: group for n, group in chapters.items() if group}
    return render_template(
        "textbook.html",
        research=research,
        compact=compact,
        book=book,
        percent=percent,
        tasks=task_history(conn, pid, job),
        sources=sources,
        pages=pages,
        rows=rows,
        total=total,
        chapters=chapters,
        edges=edges,
        timings=timings,
        kept=kept,
        merged=merged,
        excluded=excluded,
        failed=failed,
        abridged=abridged,
        joined=joined,
        figures=figures,
        sections=len({(r["chapter"], r["section"]) for r in rows if r["section"]}),
        included=sum(r["retained"] == r["block"] for r in figures),
    )


@bp.get("/<job>/visual/<int:block>")
def visual(pid, job, block):
    row = (
        db()
        .execute(
            """SELECT b.picture FROM content_blocks b
      JOIN book_ledger l ON l.block=b.id JOIN textbooks t ON t.id=l.book
      JOIN sources s ON s.id=b.source_id AND s.project_id=t.project_id
      WHERE t.id=? AND t.project_id=? AND b.id=?""",
            (job, pid, block),
        )
        .fetchone()
    )
    if not row or not row[0]:
        abort(404)
    return send_file(BytesIO(row[0]), mimetype="image/png", max_age=0)
