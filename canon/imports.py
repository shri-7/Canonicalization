"""Transient import status for the single-process local app. Only SQLite stores books."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from flask import abort, current_app
from pypdf import PdfReader

from .db import db

_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="import")
_lock = Lock()


def _recent():
    # Keep only the latest job per library. This includes no PDF or passage data.
    jobs = current_app.extensions.setdefault("book_imports", {})
    for pid, job in list(jobs.items()):
        if job.get("expires", float("inf")) <= monotonic():
            del jobs[pid]
    return jobs


def status(pid, token=None, *, latest=False):
    with _lock:
        job = _recent().get(pid)
        if token is not None:
            if not job or job["id"] != token:
                abort(404)
        elif not job or ("expires" in job and not latest):
            return None
        return {key: value for key, value in job.items() if key != "expires"}


def start(pid, uploads, process):
    if not uploads:
        abort(400)
    app = current_app._get_current_object()
    job = dict(
        id=uuid4().hex,
        state="queued",
        stage="Waiting to process",
        percent=0,
        total=len(uploads),
        added=0,
        detail="",
        messages=[],
    )
    with _lock:
        jobs = _recent()
        if pid in jobs and "expires" not in jobs[pid]:
            abort(409)
        jobs[pid] = job
    try:
        # Request streams close after the response. The request limit bounds this batch.
        files = [(upload.filename or "Untitled", upload.read()) for upload in uploads]
        _worker.submit(_run, app, pid, job, files, process)
    except Exception:
        with _lock:
            jobs.pop(pid, None)
        raise
    return job["id"]


def _units(name, data):
    # A page is one unit. Indexing and committing each file is one more.
    if Path(name).suffix.lower() in {".md", ".txt", ".markdown"}:
        return 2
    if data.startswith(b"%PDF-"):
        try:
            return len(PdfReader(BytesIO(data), strict=False).pages) + 1
        except Exception:
            pass  # The importer reports invalid or encrypted files.
    return 1


def _run(app, pid, job, files, process):
    with app.app_context():
        messages = []
        added = 0

        def update(**values):
            with _lock:
                job.update(values)

        try:
            update(state="running", stage="Checking files")
            weights = [_units(name, data) for name, data in files] if len(files) > 1 else [1]
            batch = sum(weights)
            completed = 0
            for index, (name, data) in enumerate(files):

                def progress(stage, done=0, total=0):
                    share = done / (total + 1)
                    detail = f"File {index + 1} of {len(files)} · {name}"
                    if total:
                        detail += f" · {done} of {total} pages"
                    update(
                        state="running",
                        stage=stage,
                        detail=detail,
                        added=added,
                        percent=min(99, int(100 * (completed + weights[index] * share) / batch)),
                    )

                progress("Reading file")
                try:
                    added += int(process(db(), pid, name, data, messages.append, progress))
                except Exception:
                    db().rollback()
                    app.logger.exception("Import failed for file %d", index + 1)
                    messages.append(f"{name} could not be processed. Check the file and try again.")
                completed += weights[index]
            update(
                state="ready" if added else "failed",
                added=added,
                stage="Processing complete" if added else "No books added",
                detail=f"Added {added} of {len(files)} files",
                messages=messages,
                percent=100 if added else job["percent"],
                expires=monotonic() + 1800,
            )
        except Exception:
            app.logger.exception("Import interrupted")
            update(
                state="failed",
                stage="Processing interrupted",
                added=added,
                messages=["Check the library before trying again."],
                expires=monotonic() + 1800,
            )
