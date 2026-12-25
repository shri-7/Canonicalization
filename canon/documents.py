"""Page-level local extraction. Keep the rich record independent of search snippets."""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import re
import shutil
import subprocess
from time import perf_counter
from threading import Lock

import pdfplumber
import pypdfium2 as pdfium
from pypdf import PdfReader
from PIL import ImageOps

# PDFium cannot render concurrently, even on different documents.
_RENDER = Lock()
CHAPTER = re.compile(r"^(?:chapter|unit|part)\s+[\divxlc]+\b[\s.:·–-]*(.*)$", re.I)
SUB = re.compile(r"^(?:section\s+)?\d+\.\d+(?:\.\d+)*\s+\S", re.I)
CAPTION = re.compile(r"^(?:figure|fig\.|table|diagram)\s*[\dA-Z]", re.I)
CODE = re.compile(
    r"^(?:def |class |return |for |while |if |else:|import |#include|function |Algorithm\b|>>> )"
)
MATH = re.compile(r"[=∑∫√∇∞≈±≤≥→∂∏]|[A-Za-z]\^\d")
PAGE = re.compile(r"^(?:Page\s+)?\d+(?:\s+of\s+\d+)?$", re.I)


@dataclass
class Block:
    category: str
    original: str
    bounds: tuple = (None,) * 4
    picture: bytes | None = None
    heading: str = ""
    section: str = ""


@dataclass
class Page:
    blocks: list = field(default_factory=list)
    status: str = "text"
    warnings: list = field(default_factory=list)
    extraction_ms: float = 0
    visual_ms: float = 0
    ocr_ms: float = 0


def elapsed(start):
    return (perf_counter() - start) * 1000


def _ocr(png, record):
    if not shutil.which("tesseract"):
        record.warnings.append("OCR unavailable. Inspect the source image.")
        return ""
    start = perf_counter()
    try:
        out = subprocess.run(
            ["tesseract", "stdin", "stdout"], input=png, capture_output=True, timeout=25, check=True
        )
        return out.stdout.decode("utf8", "replace").strip()
    except (OSError, subprocess.SubprocessError):
        record.warnings.append("OCR failed or timed out. Inspect the source image.")
        return ""
    finally:
        record.ocr_ms += elapsed(start)


def _lines(page):
    """A persistent centre gutter separates columns. Keep spanning headings in place."""
    words = page.extract_words(extra_attrs=["size"], use_text_flow=False)
    rows = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if not rows or abs(rows[-1][0]["top"] - w["top"]) > 3:
            rows.append([])
        rows[-1].append(w)
    mid = page.bbox[0] + page.width / 2

    def column(w):
        return 0 if w["x1"] < mid - 6 else 1 if w["x0"] > mid + 6 else 2

    split = sum({column(w) for w in row} == {0, 1} for row in rows)
    columns = split >= 3 and split >= len(rows) * 0.45

    def line(group):
        group.sort(key=lambda w: w["x0"])
        box = (
            group[0]["x0"],
            min(w["top"] for w in group),
            max(w["x1"] for w in group),
            max(w["bottom"] for w in group),
        )
        return box, " ".join(w["text"] for w in group), max(w["size"] for w in group)

    ordered, right = [], []
    for row in rows:
        if not columns or any(column(w) == 2 for w in row):
            ordered.extend(right)
            right.clear()
            ordered.append(line(row))
        else:
            for index, target in enumerate((ordered, right)):
                cells = [w for w in row if column(w) == index]
                if cells:
                    target.append(line(cells))
    return ordered + right, columns


def _extract(page, record, context):
    started = perf_counter()
    lines, columns = _lines(page)
    if columns:
        record.warnings.append("Column order inferred. Check the reading order.")
    raster = None

    def crop(box):
        nonlocal raster
        start = perf_counter()
        try:
            if raster is None:
                scale = min(2.5, 3200 / max(page.width, page.height))
                with _RENDER:
                    raster = page.to_image(resolution=72 * scale, antialias=True).original
            x, y, _, _ = page.bbox
            coords = [
                round(
                    (v - (x if i % 2 == 0 else y))
                    * (raster.width / page.width if i % 2 == 0 else raster.height / page.height)
                )
                for i, v in enumerate(box)
            ]
            coords = [max(0, min(v, raster.size[i % 2])) for i, v in enumerate(coords)]
            buf = BytesIO()
            fragment = raster.crop(tuple(coords))
            if not lines:
                # Remove only the white exterior of a raster page. Keep faint marks.
                content = ImageOps.invert(fragment.convert("RGB")).getbbox()
                if content:
                    fragment = fragment.crop(content)
            fragment.save(buf, "PNG")
            return buf.getvalue()
        except Exception:
            record.warnings.append("Image rendering failed. Check the original page.")
            return None
        finally:
            record.visual_ms += elapsed(start)

    visuals = []
    if not lines and (page.images or page.curves or page.lines or page.rects or page.chars):
        png = crop(page.bbox)
        text = _ocr(png, record) if png else ""
        record.status = "ocr" if text else "visual" if png else "failed"
        if text:
            record.warnings.append("OCR transcript needs verification against the page.")
        record.blocks.append(Block("scan" if png else "failed", text, page.bbox, png, *context))
        record.extraction_ms = elapsed(started) - record.visual_ms - record.ocr_ms
        return
    if page.lines or page.rects:
        for table in page.find_tables():
            if len(table.rows) >= 2 and len(table.columns) >= 2:
                body = "\n".join(" | ".join(cell or "" for cell in row) for row in table.extract())
                visuals.append(Block("table", body, table.bbox, crop(table.bbox)))
    for img in page.images:
        box = (img["x0"], img["top"], img["x1"], img["bottom"])
        png = crop(box)
        transcript = _ocr(png, record) if png and box[2] - box[0] > 80 else ""
        visuals.append(Block("figure" if png else "failed", transcript, box, png))
    # Keep vector drawing labels in the rendered region, including non-text paths.
    shapes = page.curves + page.lines + page.rects
    if shapes and (page.curves or len(shapes) >= 3) and (not visuals or page.curves):
        box = (
            min(s["x0"] for s in shapes),
            min(s["top"] for s in shapes),
            max(s["x1"] for s in shapes),
            max(s["bottom"] for s in shapes),
        )
        if box[3] - box[1] > 12 and box[2] - box[0] > 12:
            png = crop(box)
            visuals.append(Block("diagram" if png else "failed", "", box, png))
            record.warnings.append("Drawing bounds inferred. Verify labels against the original.")
    if visuals and columns:
        record.warnings.append("Check figure placement on this multi-column page.")
    heading, section = context
    entries = []
    for box, text, size in lines:
        # A table crop carries its text. Other visual regions may contain real prose.
        if any(
            b.category == "table"
            and b.original.strip(" | \n")
            and b.bounds[1] <= box[1]
            and box[3] <= b.bounds[3]
            and b.bounds[0] <= box[0]
            and box[2] <= b.bounds[2]
            for b in visuals
        ):
            continue
        entries.append((box, text, size, None))
    for b in visuals:
        index = next(
            (
                i
                for i, (box, *_) in enumerate(entries)
                if box[1] > b.bounds[1]
                and (not columns or (box[0] < page.width / 2) == (b.bounds[0] < page.width / 2))
            ),
            len(entries),
        )
        entries.insert(index, (b.bounds, "", 0, b))
    prior = None
    for i, (box, text, size, visual) in enumerate(entries):
        if visual:
            b = visual
        else:
            chapter = CHAPTER.match(text)
            title = len(text) < 110 and not text.endswith((".", "?", "!", ","))
            if CAPTION.match(text):
                kind = "caption"
            elif chapter and title:
                heading, section = chapter[1] or text, ""
                kind = "heading"
            elif MATH.search(text):
                kind = "equation"
            elif CODE.match(text):
                kind = "code"
            elif SUB.match(text) or (size >= 13 and title and heading and size < 16):
                section = text
                kind = "heading"
            elif PAGE.fullmatch(text) and (box[1] > page.height * 0.9 or box[1] < page.height * 0.06):
                kind = "folio"
            elif title and (
                size >= 16
                or (i == 0 and len(text.split()) <= 8 and text[0].isupper() and not text.endswith(":"))
            ):
                heading, section, kind = text, "", "heading"
            elif re.match(r"^([•*-]|\d+[.)])\s", text):
                kind = "list"
            else:
                kind = "paragraph"
            if (
                prior
                and kind == prior.category == "paragraph"
                and 0 < box[1] - prior.bounds[1]
                and -2 <= box[1] - prior.bounds[3] < size * 0.65
                and abs(prior.bounds[0] - box[0]) < 12
                and not prior.original.endswith((".", "?", "!", ":"))
            ):
                prior.original += "\n" + text
                prior.bounds = (
                    min(prior.bounds[0], box[0]),
                    prior.bounds[1],
                    max(prior.bounds[2], box[2]),
                    box[3],
                )
                continue
            # Technical source crops preserve glyphs and indentation beyond plain text.
            picture = (
                crop((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2))
                if kind in {"equation", "code"} or any(ord(ch) > 255 for ch in text)
                else None
            )
            if picture and kind not in {"equation", "code"}:
                kind = "facsimile"
            b = Block(kind, text, box, picture)
        b.heading, b.section = heading, section
        record.blocks.append(b)
        prior = b
    context[:] = heading, section
    if not record.blocks:
        record.status = "failed"
        record.warnings.append("Blank page or no recoverable text or visual content.")
    record.extraction_ms = max(0, elapsed(started) - record.visual_ms - record.ocr_ms)


def _plain_fallback(text, rec, context):
    lines = [s for s in text.splitlines() if s.strip()]
    for idx, line in enumerate(lines):
        value = line.strip()
        chapter = CHAPTER.match(value)
        kind = "paragraph"
        if chapter and not value.endswith("."):
            context[:] = chapter[1] or value, ""
            kind = "heading"
        elif SUB.match(value):
            context[1] = value
            kind = "heading"
        elif MATH.search(value):
            kind = "equation"
        elif CODE.match(value):
            kind = "code"
        elif (
            idx == 0
            and len(lines) > 1
            and len(value.split()) <= 8
            and value[0].isupper()
            and not value.endswith((".", ":", "?", "!"))
            and not CAPTION.match(value)
        ):
            context[:] = value, ""
            kind = "heading"
        rec.blocks.append(Block(kind, line, heading=context[0], section=context[1]))


def _rescue_scan(data, index, rec, context):
    """Recover an image even if the layout and text readers both failed."""
    start = perf_counter()
    try:
        with _RENDER, pdfium.PdfDocument(data) as pdf:
            page = pdf[index]
            try:
                width, height = page.get_size()
                image = page.render(scale=min(2.5, 3200 / max(width, height))).to_pil()
                out = BytesIO()
                if not ImageOps.invert(image.convert("RGB")).getbbox():
                    return
                image.save(out, "PNG")
            finally:
                page.close()
    except Exception:
        return
    finally:
        rec.visual_ms += elapsed(start)
    png = out.getvalue()
    text = _ocr(png, rec)
    rec.status = "ocr" if text else "visual"
    rec.blocks.append(Block("scan", text, (0, 0, width, height), png, *context))


NUMBERED_CHAPTER = re.compile(
    r"^(?:chapter\s+[\divxlc]+[ .:–-]+|\{\s*\d+\s*\}\s*|\d+[.)]\s+)(?=\S)", re.I
)


def _bookmarks(reader):
    """Use ordered chapter destinations when typography alone splits long books."""
    try:
        marks = {}
        for entry in reader.outline:
            if isinstance(entry, list):
                continue
            page = reader.get_destination_page_number(entry)
            label = " ".join(entry.title.split())[:180]
            if page is not None and 0 <= page < len(reader.pages) and label:
                marks[page] = label
        numbered = [i for i, t in marks.items() if NUMBERED_CHAPTER.match(t)]
        if len(numbered) >= 3 and numbered == sorted(numbered):
            return marks
    except Exception:
        # Damaged or unsupported bookmarks must never prevent text recovery.
        pass
    return {}


def preview_page(data, number):
    """Render one generated page at a bounded resolution inside the PDFium lock."""
    with _RENDER, pdfium.PdfDocument(data) as pdf:
        count=len(pdf)
        if not 1<=number<=count:
            raise IndexError(number)
        page=pdf[number-1]
        try:
            scale=min(1440/page.get_width(),2000/page.get_height())
            image=page.render(scale=scale).to_pil().copy()
        finally:
            page.close()
    buf=BytesIO()
    image.save(buf,"PNG")
    return buf.getvalue(),count


def extract(data, on_page=None):
    """A bad page cannot make the rest of the document disappear."""
    if not data.startswith(b"%PDF-"):
        raise ValueError("Choose a PDF file.")
    try:
        reader = PdfReader(BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise ValueError
        count = len(reader.pages)
    except Exception as exc:
        raise ValueError("Unable to read this PDF. Check for encryption or damage.") from exc
    try:
        pdf = pdfplumber.open(BytesIO(data))
        if len(pdf.pages) != count:
            pdf.close()
            pdf = None
    except Exception:
        pdf = None
    if on_page:
        on_page(0, count)
    marks = _bookmarks(reader)
    bookmark = ""
    pages, context = [], ["", ""]
    try:
        for idx in range(count):
            rec = Page()
            try:
                if pdf is None:
                    raise ValueError("Layout reader disagrees about physical page numbering")
                page = pdf.pages[idx]
                try:
                    _extract(page, rec, context)
                finally:
                    page.close()
            except Exception:
                rec = Page(warnings=["Layout analysis failed. Images and reading order need review."])
                try:
                    text = reader.pages[idx].extract_text() or ""
                except Exception:
                    text = ""
                if text.strip():
                    _plain_fallback(text, rec, context)
                else:
                    rec.status = "failed"
                    rec.warnings.append("Page extraction failed.")
            if rec.status == "failed" and not rec.blocks:
                _rescue_scan(data, idx, rec, context)
            if rec.status == "failed" and not rec.blocks:
                rec.blocks.append(Block("failed", "", heading=context[0], section=context[1]))
            if marks:
                bookmark = marks.get(idx, bookmark)
                for block in rec.blocks:
                    block.heading = bookmark or "Front matter"
            pages.append(rec)
            if on_page:
                on_page(idx + 1, count)
    finally:
        if pdf:
            pdf.close()
    return pages


def store(conn, sid, filename, pages):
    for number, page in enumerate(pages, 1):
        conn.execute(
            "INSERT INTO document_pages VALUES (?,?,?,?,?,?,?,?)",
            (
                sid,
                number,
                filename,
                page.status,
                " ".join(dict.fromkeys(page.warnings)),
                page.extraction_ms,
                page.visual_ms,
                page.ocr_ms,
            ),
        )
        conn.executemany(
            """INSERT INTO content_blocks
            (source_id,page_no,ordinal,category,heading,section,original,normalized,x0,y0,x1,y1,picture,digest)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                (
                    sid,
                    number,
                    i,
                    b.category,
                    b.heading,
                    b.section,
                    b.original,
                    " ".join(b.original.split()),
                    *b.bounds,
                    b.picture,
                    sha256(b.picture).hexdigest() if b.picture else None,
                )
                for i, b in enumerate(page.blocks)
            ),
        )


def from_passages(conn, sid, count, *, legacy=False):
    pages = [Page(status="failed", warnings=["No stored passage for this page."]) for _ in range(count)]
    for row in conn.execute("SELECT * FROM passages WHERE source_id=? ORDER BY position", (sid,)):
        page = pages[row["page_no"] - 1]
        page.status = "legacy" if legacy else "text"
        page.warnings = ["Earlier import. Only saved passages are available."] if legacy else []
        page.blocks.append(Block("paragraph", row["body"], heading=row["heading"]))
    for p in pages:
        if not p.blocks:
            p.blocks.append(Block("failed", ""))
    return pages
