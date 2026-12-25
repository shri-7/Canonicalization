"""Member 1 (scaled): PDF, Markdown, and plain-text intake with layout recovery & vector indexing."""
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from . import documents, imports

from .db import Passage, add_source, db, delete_source, list_sources
from .embeddings import ensure_project_vectors
from .summarizer import summarize_source

bp = Blueprint("intake", __name__)


SECTION = re.compile(r"^(?:(?:chapter|unit|section|part)\s+(?:\d+|[ivxlcdm]+)\b|\d+(?:\.\d+)+\s+[A-Z])", re.I)
PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d+(?:\s+(?:of|/)\s+\d+)?$", re.I)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
CHAPTER_NUM = re.compile(r"^\d{1,2}$")
BRACE_CHAPTER = re.compile(r"^\{\s*(\d{1,2})\s*\}$")
REPLACEMENT_DASH = re.compile(r"(?<=[A-Za-z])\ufffd(?=[A-Za-z])")
PAGE_EDGE = re.compile(r"(?:^|\bpage\s+|[|–—-]\s*)\d+(?:\s*(?:of|/)\s*\d+)?$", re.I)
EDGE_NUM_LEAD = re.compile(r"^\d{1,4}\s+(?=\S)")
EDGE_NUM_TRAIL = re.compile(r"(?<=\S)\s+\d{1,4}$")
TOC_HEADER = re.compile(r"^(?:[ivxlcdm]+\s+)?(?:table\s+of\s+)?contents$", re.I)
TOC_ENTRY = re.compile(r"(?:\bchapter\b|\s\d{1,4}$|\.\s*\.\s*\.|^\d{1,2}\s+[A-Z])", re.I)
PROSE_END_WORDS = {
    "to", "of", "in", "on", "at", "by", "for", "with", "from", "and", "or", "the", "a", "an",
    "as", "is", "are", "was", "were", "be", "been", "being", "that", "which", "who", "whom",
    "this", "these", "those", "its", "their", "his", "her", "my", "our", "your", "us", "me",
    "it", "not", "but", "if", "when", "where", "while", "into", "onto", "about", "than", "so",
    "very", "just", "also", "only", "more", "most", "some", "any", "such", "can", "will",
    "would", "could", "should", "has", "have", "had", "do", "does", "did",
}
DROP_CAP_SECTIONS = {
    "foreword", "preface", "note to the reader", "afterword", "introduction", "prologue", "epilogue",
}
PRONOUN_I_NEXT = {
    "also", "am", "was", "were", "have", "had", "do", "did", "will", "would", "can", "could",
    "should", "may", "might", "must", "think", "thought", "know", "knew", "see", "saw", "say",
    "said", "want", "wanted", "need", "needed", "like", "liked", "love", "loved", "believe",
    "feel", "felt", "found", "find", "get", "got", "go", "went", "make", "made", "take", "took",
    "use", "used", "mean", "just", "only", "still", "often", "never", "always",
}
PROSE_STARTERS = {
    "there", "it", "this", "that", "these", "those", "we", "you", "they", "he", "she", "one",
    "some", "many", "most", "all", "even", "although", "because", "however", "instead",
    "similarly", "unfortunately", "actually", "finally", "meanwhile", "each", "every",
    "another", "other", "such",
}


def _edge_key(line):
    if len(line) > 85 or line.endswith((".", "!")):
        return None
    has_lead_num = bool(EDGE_NUM_LEAD.match(line))
    if line.endswith("?") and not has_lead_num:
        return None
    if SECTION.match(line) or re.match(r"(chapter|section|part|unit|lesson)\b|\d+[.)]\s", line, re.I):
        return None
    if PAGE_EDGE.search(line):
        # Match changing page counters without folding numbers in titles.
        return PAGE_EDGE.sub(" #", line)
    if len(line) <= 78 and (has_lead_num or EDGE_NUM_TRAIL.search(line)):
        stripped = EDGE_NUM_TRAIL.sub("", EDGE_NUM_LEAD.sub("", line)).strip()
        if stripped:
            return "#num:" + re.sub(r"\s+", "", stripped).casefold()
    if re.search(r"(?:^|\s)[A-Za-z]\s+[A-Za-z](?:\s|$)", line):
        return re.sub(r"\s+", "", line).casefold()
    return line


def _is_section(line):
    if not SECTION.match(line) or len(line) > 100 or ". ." in line:
        return False
    if line.endswith((".", ",", ";", '"', "”")) or re.search(r"[.!?]\)$", line):
        return False
    m = re.match(r"^(?:chapter|unit|section|part)\s+(?:\d+|[ivxlcdm]+)\b(.*)$", line, re.I)
    if m:
        rest = m.group(1)
        if rest:
            if rest.startswith((",", ";", ").")):
                return False
            if rest.startswith(":"):
                after = rest[1:].strip()
                if after.startswith(("“", '"')) and after.count("“") != after.count("”"):
                    return False
                words = after.split()
                if len(words) >= 6:
                    upper_w = sum(1 for w in words if w[0].isupper())
                    if upper_w / len(words) < 0.35:
                        return False
            elif rest[0].isspace():
                after = rest.lstrip()
                if after and after[0].islower() and not re.match(r"^[ivxlcdm]+\b", after):
                    return False
    return True


def _title(line):
    if not line or len(line) < 2 or len(line) > 62:
        return False
    words = line.split()
    if len(words) > 9 or not line[0].isupper():
        return False
    if line.endswith((".", ",", ";", "-", "?", "!", '"', "”", ":")):
        return False
    low = line.lower()
    if low.startswith(("figure ", "table ", "source:", "copyright ", "http", "www.")) or ". ." in line:
        return False
    if re.search(r"[a-z]{2,}[.!?]\s+[A-Z]", line) or re.search(r",\s*(?:[a-z]|\d)", line):
        return False
    last_word = re.sub(r"[^a-z]", "", words[-1].lower())
    if len(words) >= 3 and last_word in PROSE_END_WORDS:
        return False
    upper_words = sum(1 for w in words if w[0].isupper() or (len(w) > 1 and w[0] in "\"“(" and w[1].isupper()))
    if len(words) >= 6 and upper_words / len(words) < 0.35:
        return False
    if len(words) >= 5 and upper_words == 1 and re.sub(r"[^a-z]", "", words[0].lower()) in PROSE_STARTERS:
        return False
    return True


def _stitch_drop_caps(lines):
    """Merge orphaned single-letter drop caps with their lowercase body continuation."""
    if len(lines) >= 3 and re.fullmatch(r"[A-Z]", lines[0]):
        if BRACE_CHAPTER.fullmatch(lines[1]):
            j = 3
            if j < len(lines) and lines[j][0].islower() and (
                lines[2].split()[-1].casefold() in PROSE_END_WORDS
                or (len(lines[j]) <= 25 and (lines[j].endswith(":") or not lines[j].endswith(".")))
            ):
                j += 1
            while j < len(lines) and j <= 6 and lines[j][0].isupper() and not lines[j].endswith("."):
                j += 1
            if j < len(lines) and lines[j][0].islower() and len(lines[j]) >= 35:
                lines = list(lines)
                lines[j] = lines[0] + lines[j]
                lines = lines[1:]
        elif lines[1].casefold() in DROP_CAP_SECTIONS and lines[2][0].islower():
            lines = list(lines)
            lines[2] = lines[0] + lines[2]
            lines = lines[1:]

    out = []
    i = 0
    while i < len(lines):
        cur = lines[i]
        if re.fullmatch(r"[A-Z]", cur) and i + 1 < len(lines) and lines[i + 1][0].islower():
            nxt = lines[i + 1]
            skip = False
            if cur in {"I", "A"}:
                if i > 0 and not lines[i - 1].endswith((".", "!", "?", ":", '"', "”")):
                    skip = True
                elif cur == "I":
                    tok = re.match(r"[a-z]+", nxt)
                    if tok and tok.group(0) in PRONOUN_I_NEXT:
                        skip = True
            elif nxt.startswith(cur.lower()) and re.search(r",\s*\d+", nxt):
                skip = True
            if not skip:
                out.append(cur + nxt)
                i += 2
                continue
        out.append(cur)
        i += 1
    return out


def _split_chunks(text, max_words=220):
    """Split text into chunks of <= max_words, preferring sentence boundaries."""
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else []
    sentences = SENTENCE_END.split(" ".join(words))
    chunks = []
    buf = []
    buf_len = 0
    for sent in sentences:
        sw = sent.split()
        if not sw:
            continue
        if len(sw) > max_words:
            if buf:
                chunks.append(" ".join(buf))
                buf, buf_len = [], 0
            for i in range(0, len(sw), max_words):
                chunks.append(" ".join(sw[i:i + max_words]))
            continue
        if buf_len + len(sw) > max_words and buf:
            chunks.append(" ".join(buf))
            buf, buf_len = sw, len(sw)
        else:
            buf.extend(sw)
            buf_len += len(sw)
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def _extract_bottom_chapter(lines):
    """Detect chapter-opener pages ending with a standalone chapter number (1..18)."""
    if len(lines) <= 3 or not CHAPTER_NUM.fullmatch(lines[-1]):
        return lines
    ch_val = int(lines[-1])
    if 1 <= ch_val <= 18:
        q_idx = next((idx for idx, line in enumerate(lines[:6]) if line.startswith("Question:")), None)
        if q_idx is not None:
            if q_idx > 0 and all(len(line) <= 55 for line in lines[:q_idx]):
                title = " ".join(lines[:q_idx])
                return [f"Chapter {ch_val} · {title}"] + lines[q_idx:-1]
            if q_idx == 0 and len(lines[-2]) <= 45 and not lines[-2].endswith((".", ":", "!", ";")):
                k = len(lines) - 2
                collected = []
                while (k >= 1 and len(lines[k]) <= 45
                       and not lines[k].endswith((".", ":", "!", ";"))
                       and (k == len(lines) - 2 or not lines[k].endswith("?"))):
                    collected.append(lines[k])
                    k -= 1
                collected.reverse()
                title = " ".join(collected)
                if collected and len(title) <= 120 and collected[0][0].isupper():
                    return [f"Chapter {ch_val} · {title}"] + lines[:k + 1]
        elif not lines[-2].endswith((".", ",", ";", "!", "?", '"', "”", ":")) and _title(lines[-2]):
            return [f"Chapter {ch_val} · {lines[-2]}"] + lines[:-2]
    while len(lines) > 3 and CHAPTER_NUM.fullmatch(lines[-1]):
        lines = lines[:-1]
    return lines


def _is_toc_page(lines, previous, page_no):
    toc_hits = sum(1 for line in lines if TOC_ENTRY.search(line))
    if lines and TOC_HEADER.fullmatch(lines[0]) and toc_hits >= 4:
        return True
    return (previous == "Contents" and page_no <= 20 and toc_hits >= 4
            and not any(len(line) > 85 and line.endswith(".") for line in lines))


def chunk_pages(pages):
    pages = [
        [" ".join(REPLACEMENT_DASH.sub("-", line).split()) for line in text.splitlines() if line.strip()]
        for text in pages
    ]
    readable = sum(bool(lines) for lines in pages)
    edges = (0, -1)
    counts = {i: Counter(_edge_key(lines[i]) for lines in pages if len(lines) > 1)
              for i in edges}
    chunks = []
    previous = ""
    for page_no, lines in enumerate(pages, start=1):
        if not lines:
            continue
        # Require a majority at the same edge, or 3+ occurrences for numbered running headers.
        trim = []
        for i in edges:
            key = _edge_key(lines[i])
            req = (2 if readable <= 4 else 3) if (key and key.startswith("#num:")) else max(2, readable // 2 + 1)
            trim.append(key is not None and counts[i][key] >= req)
        lines = lines[int(trim[0]):len(lines) - int(trim[1])] or lines
        lines = _stitch_drop_caps(lines)
        lines = _extract_bottom_chapter(lines)
        while len(lines) > 3 and CHAPTER_NUM.fullmatch(lines[-1]):
            lines = lines[:-1]
        if len(lines) == 1 and PAGE_NUMBER.fullmatch(lines[0]):
            continue
        if lines[0].casefold() in DROP_CAP_SECTIONS:
            lines[0] = lines[0].title()
        if _is_toc_page(lines, previous, page_no):
            heading = "Contents"
            previous = heading
            block = re.sub(r"([A-Za-z]{2,})-\s+([a-z]{2,})", r"\1\2", " ".join(lines))
            for piece in _split_chunks(block, max_words=220):
                chunks.append(Passage(page_no, heading, piece))
            continue
        starts = []
        for i, line in enumerate(lines):
            if _is_section(line):
                starts.append(i)
            elif BRACE_CHAPTER.fullmatch(line) and i + 1 < len(lines):
                starts.append(i)
            elif (CHAPTER_NUM.fullmatch(line) and i + 1 < len(lines)
                  and len(lines) >= 3 and _title(lines[i + 1])):
                starts.append(i)
        if not starts or starts[0] > 0:
            starts.insert(0, 0)
        for start, end in zip(starts, starts[1:] + [len(lines)]):
            first = lines[start]
            m_brace = BRACE_CHAPTER.fullmatch(first)
            if m_brace and start + 1 < end:
                title_parts = [lines[start + 1]]
                consume = 2
                if (start + 2 < end and len(lines[start + 2]) <= 35
                        and not lines[start + 2].endswith((".", ",", ";", "!", "?"))
                        and (lines[start + 1].split()[-1].casefold() in PROSE_END_WORDS
                             or lines[start + 2].endswith(":"))):
                    title_parts.append(lines[start + 2])
                    consume = 3
                title_text = " ".join(title_parts).rstrip(":")
                heading = f"Chapter {m_brace.group(1)} · {title_text}"[:100]
                previous = heading
                body_lines = lines[start + consume:end] or lines[start + 1:end]
            elif CHAPTER_NUM.fullmatch(first) and start + 1 < end and _title(lines[start + 1]):
                heading = f"Chapter {first} · {lines[start + 1]}"[:100]
                previous = heading
                body_lines = lines[start + 2:end] or lines[start + 1:end]
            elif _is_section(first) or _title(first):
                heading = first[:100]
                if (re.fullmatch(r"(?:chapter|unit|part)\s+\w+", first, re.I)
                        and end > start + 2):
                    nxt = lines[start + 1]
                    if re.fullmatch(r"principle\s+\d+", nxt, re.I) and end > start + 3 and _title(lines[start + 2]):
                        heading = f"{first} · {nxt}: {lines[start + 2]}"[:100]
                        body_lines = lines[start + 3:end]
                    elif (end > start + 3 and nxt[0].isupper() and len(nxt) <= 62
                          and len(lines[start + 2]) <= 40 and len(lines[start + 2].split()) <= 5
                          and not lines[start + 2].endswith((".", ",", ";", "!"))
                          and not nxt.endswith((".", ",", ";", "!", "?"))
                          and (nxt.split()[-1].casefold() in PROSE_END_WORDS or lines[start + 2][0].islower())):
                        heading = f"{first} · {nxt} {lines[start + 2]}"[:100]
                        body_lines = lines[start + 3:end]
                    elif _title(nxt):
                        heading = f"{first} · {nxt}"[:100]
                        body_lines = lines[start + 2:end]
                    else:
                        body_lines = lines[start:end]
                else:
                    body_lines = lines[start:end]
                previous = heading
            else:
                heading = previous or next((line for line in lines[start + 1:min(start + 3, end)]
                                            if _title(line)), f"Page {page_no}")
                body_lines = lines[start:end]
            block = " ".join(body_lines)
            for piece in _split_chunks(block, max_words=220):
                chunks.append(Passage(page_no, heading, piece))
    return chunks


def _search_pages(pages):
    return chunk_pages(["\n".join(b.original for b in page.blocks) for page in pages])


def rich_chunks(pages):
    """Keep heading/section ancestry and normalized block offsets for search."""
    if not any(b.bounds[0] is not None for page in pages for b in page.blocks):
        return _search_pages(pages), []
    chunks, links = [], []
    for number,page in enumerate(pages,1):
        for ordinal,b in enumerate(page.blocks):
            if b.category in {"failed","folio"}:
                continue
            context = " · ".join(x for x in (b.heading,b.section) if x) or f"Page {number}"
            text = " ".join(b.original.split())
            offset = 0
            for piece in _split_chunks(text):
                chunks.append(Passage(number,context,piece))
                links.append((number,ordinal,len(chunks)-1,offset,offset+len(piece)))
                offset += len(piece)+1
    return chunks, links


def parse_pdf(data):
    pages = documents.extract(data)
    chunks = _search_pages(pages)
    if not chunks:
        raise ValueError("No selectable text. Run OCR on scanned pages first.")
    return len(pages), chunks


def parse_text(data, *, is_markdown=False):
    """Parse UTF-8 plain text or Markdown into Passage objects with logical page numbers."""
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("The text file is empty.")
    heading_re = re.compile(r"^#{1,4}\s+(.+?)\s*#*$")
    sections = []
    cur_heading = "Overview"
    buf = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if is_markdown:
            m = heading_re.match(line)
            if m:
                if buf:
                    sections.append((cur_heading, " ".join(buf)))
                    buf = []
                cur_heading = m.group(1)[:100]
                continue
        if not line:
            if buf and is_markdown:
                sections.append((cur_heading, " ".join(buf)))
                buf = []
            continue
        buf.append(" ".join(line.split()))
    if buf:
        sections.append((cur_heading, " ".join(buf)))

    passages = []
    word_acc = 0
    for heading, body in sections:
        for piece in _split_chunks(body, max_words=220):
            page_no = max(1, (word_acc // 500) + 1)
            passages.append(Passage(page_no, heading, piece))
            word_acc += len(piece.split())
    if not passages:
        raise ValueError("No readable text found in file.")
    page_count = max(p.page_no for p in passages)
    return page_count, passages


def _import_one(conn, pid, filename, data, notify, progress):
    title = Path(filename).stem[:160] or "Untitled"
    ext = Path(filename).suffix.lower()
    if not data:
        notify(f"{title} — file is empty.")
        return False
    digest = sha256(data).hexdigest()
    if conn.execute("SELECT 1 FROM sources WHERE project_id=? AND digest=?",
                    (pid, digest)).fetchone():
        notify(f"{title} is already in your library.")
        return False
    pages, links = None, []
    try:
        if ext in {".md", ".markdown"}:
            count, chunks = parse_text(data, is_markdown=True)
        elif ext == ".txt":
            count, chunks = parse_text(data, is_markdown=False)
        else:
            pages = documents.extract(data, on_page=lambda n,total: progress("Reading pages",n,total))
            count = len(pages)
            chunks, links = rich_chunks(pages)
            if not chunks and not any(b.picture for page in pages for b in page.blocks):
                raise ValueError(f"No readable text or images on {count} page(s). Check the original PDF.")
    except ValueError as exc:
        notify(f"{title} — {exc}")
        return False
    progress("Preparing the search index",count,count)
    missing = count - len({p.page_no for p in chunks})
    visual = sum(page.status == "visual" for page in pages or [])
    if visual:
        notify(f"{title} — preserved {visual} image-only page(s) for the textbook. Search needs OCR.")
    missing -= visual
    if missing > 0:
        notify(f"{title} — skipped {missing} page(s) with no readable text. Check for scans.")
    with conn:
        inserted = add_source(conn, pid, kind="book", title=title, digest=digest,
                              page_count=count, passages=chunks, visual_only=not chunks)
        if inserted:
            sid = conn.execute("SELECT id FROM sources WHERE project_id=? AND digest=?",
                               (pid, digest)).fetchone()[0]
            documents.store(conn, sid, Path(filename).name, pages or documents.from_passages(conn, sid, count))
            conn.executemany("""INSERT INTO block_chunks
                 SELECT b.id,p.id,?,? FROM content_blocks b JOIN passages p ON p.source_id=b.source_id
                 WHERE b.source_id=? AND b.page_no=? AND b.ordinal=? AND p.position=?""",
                 ((a,z,sid,num,ordinal,pos) for num,ordinal,pos,a,z in links))
            progress("Indexing and saving",count,count)
            start = perf_counter()
            ensure_project_vectors(conn, pid)
            conn.execute("INSERT INTO import_cost VALUES (?,?)", (sid,documents.elapsed(start)))
    return inserted


@bp.route("/", methods=["GET", "POST"])
def library(pid):
    conn = db()
    if request.method == "POST":
        uploads = request.files.getlist("books")
        if request.args.get("monitor") == "1":
            token = imports.start(pid, uploads, _import_one)
            return {"id": token}, 202
        added = sum(_import_one(conn,pid,u.filename or "Untitled",u.read(),flash,lambda *_: None)
                    for u in uploads)
        if added:
            flash(f"Added {added} {'file' if added == 1 else 'files'} to your library.")
        return redirect(url_for("intake.library", pid=pid))
    if "import" in request.args:
        return imports.status(pid, request.args["import"]), 200, {"Cache-Control":"no-store"}
    recent = imports.status(pid, latest=True)
    active = recent if recent and recent["state"] in ("queued","running") else None
    finished = recent if recent and not active and request.args.get("finished") == recent["id"] else None
    # Older installations can have multiple independent sets of books.
    others = conn.execute(
        """SELECT p.id, count(*) AS count, min(s.title) AS example
           FROM projects p JOIN sources s ON p.id=s.project_id
           WHERE p.id<>? GROUP BY p.id ORDER BY p.id DESC""", (pid,)).fetchall()
    return render_template("library.html", sources=list_sources(conn, pid), others=others, active=active, finished=finished)


@bp.post("/sources/<int:sid>/delete")
def remove_source(pid, sid):
    conn = db()
    with conn:
        deleted = delete_source(conn, pid, sid)
    flash("Removed source. Rebuild your lessons to update the outline." if deleted else "Source not found.")
    return redirect(url_for("intake.library", pid=pid))


@bp.get("/sources/<int:sid>/summary")
def source_summary(pid, sid):
    conn = db()
    with conn:
        summary = summarize_source(conn, pid, sid)
    if not summary:
        abort(404)
    return render_template("summary.html", summary=summary)
