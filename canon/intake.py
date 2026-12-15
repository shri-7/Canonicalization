"""Member 1: text PDFs to page-bounded passages."""
import re
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from flask import Blueprint, flash, g, redirect, render_template, request, url_for
from pypdf import PdfReader

from .db import Passage, add_source, db, list_sources

bp = Blueprint("intake", __name__)


def _edge_key(line):
    if len(line) > 85 or line.endswith((".", "!", "?")):
        return None
    if re.match(r"(chapter|section|part|unit|lesson)\b|\d+[.)]\s", line, re.I):
        return None
    # Match changing page counters without folding numbers in titles.
    return re.sub(r"(?:^|\bpage\s+|[|–—-]\s*)\d+(?:\s*(?:of|/)\s*\d+)?$",
                  " #", line, flags=re.I)


def chunk_pages(pages):
    pages = [[" ".join(line.split()) for line in text.splitlines() if line.strip()]
             for text in pages]
    readable = sum(bool(lines) for lines in pages)
    edges = (0, -1)
    counts = {i: Counter(_edge_key(lines[i]) for lines in pages if len(lines) > 1)
              for i in edges}
    chunks = []
    for page_no, lines in enumerate(pages, start=1):
        if not lines:
            continue
        # Require a majority at the same edge. Keep ambiguous short pages intact.
        trim = []
        for i in edges:
            key = _edge_key(lines[i])
            trim.append(key is not None and counts[i][key] >= max(2, readable // 2 + 1))
        lines = lines[int(trim[0]):len(lines) - int(trim[1])] or lines
        heading = next((line for line in lines[:3]
                        if len(line) <= 85 and any(c.isalpha() for c in line)
                        and not line.endswith((".", "!", "?"))),
                       f"Page {page_no}")
        words = " ".join(lines).split()
        for start in range(0, len(words), 220):
            chunks.append(Passage(page_no, heading, " ".join(words[start:start+220])))
    return chunks


def parse_pdf(data):
    if not data.startswith(b"%PDF-"):
        raise ValueError("Choose a PDF file.")
    try:
        reader = PdfReader(BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise ValueError
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise ValueError("Unable to read this PDF. Check for encryption or damage.") from exc
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError("No selectable text. Run OCR on scanned pages first.")
    return len(pages), chunks


@bp.route("/projects/<int:pid>/", methods=["GET", "POST"])
def library(pid):
    conn = db()
    if request.method == "POST":
        added = 0
        for upload in request.files.getlist("books"):
            title = Path(upload.filename or "Untitled").stem[:160]
            data = upload.read()
            digest = sha256(data).hexdigest()
            if conn.execute("SELECT 1 FROM sources WHERE project_id=? AND digest=?",
                            (pid, digest)).fetchone():
                flash(f"{title} is already indexed.")
                continue
            try:
                count, chunks = parse_pdf(data)
            except ValueError as exc:
                flash(f"{title} — {exc}")
                continue
            with conn:
                added += add_source(conn, pid, kind="book", title=title, digest=digest,
                                    page_count=count, passages=chunks)
        if added:
            flash(f"Indexed {added} PDF(s). Search is ready.")
        return redirect(url_for("intake.library", pid=pid))
    return render_template("library.html", sources=list_sources(conn, g.project["id"]))
