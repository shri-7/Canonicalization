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


SECTION = re.compile(r"^(?:(?:chapter|unit|section|part)\s+(?:\d+|[ivxlcdm]+)\b|\d+(?:\.\d+)+\s+[A-Z])", re.I)
PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d+(?:\s+(?:of|/)\s+\d+)?$", re.I)
EDGE_NUMBER = re.compile(r"\s*(?:[|–—-]\s*)?(?:page\s+)?\b\d+(?:\s+of\s+\d+)?$", re.I)


def _edge_key(line):
    """Only compare short lines at the same physical edge of multiple pages."""
    if len(line) > 100 or SECTION.match(line) or line.endswith((".", "?", "!")):
        return None
    return EDGE_NUMBER.sub("", line.casefold()).strip()


def _clean_pages(pages):
    cleaned = [[" ".join(line.split()) for line in text.splitlines() if line.strip()]
               for text in pages]
    nonempty = sum(bool(lines) for lines in cleaned)
    for edge in (0, -1):
        counts = Counter(_edge_key(lines[edge]) for lines in cleaned if lines)
        for lines in cleaned:
            if len(lines) < 2:
                continue
            line = lines[edge]
            key = _edge_key(line)
            if key is None:
                continue
            numbered = PAGE_NUMBER.fullmatch(line) or EDGE_NUMBER.search(line)
            threshold = 2 if numbered else 3
            if counts[key] >= max(threshold, nonempty * 0.5):
                lines.pop(edge)
    return cleaned


def _title(line):
    return (len(line) <= 90 and len(line.split()) <= 12
            and line[0].isupper() and not line.endswith((".", ",", ";", "-", "?", "!"))
            and not line.lower().startswith(("figure ", "table "))
            and ". ." not in line)


def chunk_pages(pages):
    """Preserve input page positions, including gaps, and carry titles over continuations."""
    chunks = []
    previous = ""
    for page_no, lines in enumerate(_clean_pages(pages), 1):
        if not lines or (len(lines) == 1 and PAGE_NUMBER.fullmatch(lines[0])):
            continue
        starts = [i for i, line in enumerate(lines)
                  if SECTION.match(line) and len(line) <= 100 and ". ." not in line
                  and not line.endswith(".")]
        if not starts or starts[0] > 0:
            starts.insert(0, 0)
        for start, end in zip(starts, starts[1:] + [len(lines)]):
            first = lines[start]
            if SECTION.match(first) or _title(first):
                heading = first[:100]
                if (re.fullmatch(r"(?:chapter|unit|part)\s+\w+", first, re.I)
                        and end > start + 1 and _title(lines[start + 1])):
                    heading += " · " + lines[start + 1]
                previous = heading
            else:
                heading = previous or " ".join(first.split()[:10])[:85]
            words = " ".join(lines[start:end]).split()
            for i in range(0, len(words), 220):
                chunks.append(Passage(page_no, heading, " ".join(words[i:i+220])))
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
            missing = count - len({p.page_no for p in chunks})
            if missing:
                flash(f"{title} — skipped {missing} page(s) with no readable text. Check for scans.")
            with conn:
                added += add_source(conn, pid, kind="book", title=title, digest=digest,
                                    page_count=count, passages=chunks)
        if added:
            flash(f"Indexed {added} PDF(s). Search is ready.")
        return redirect(url_for("intake.library", pid=pid))
    lessons = conn.execute("SELECT count(*) FROM lessons WHERE project_id=?", (pid,)).fetchone()[0]
    return render_template("library.html", sources=list_sources(conn, g.project["id"]), lessons=lessons)
