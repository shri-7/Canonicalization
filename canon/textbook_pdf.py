"""Publication layout for the complete extractive edition."""

from io import BytesIO
from html import escape
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    CondPageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
)
from reportlab.platypus.tableofcontents import TableOfContents

from .canonical import VISUAL

W, H = A4
M = 56
WIDTH = W - 2 * M
INK = "#192F40"
TEAL = "#006D67"
MUTED = "#486271"


def _font():
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "C:/Windows/Fonts/georgia.ttf",
    ):
        if Path(path).is_file():
            if "CanonText" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("CanonText", path))
            return "CanonText"
    return "Times-Roman"


def style(name, size, leading, font="Helvetica", color=INK, **kwargs):
    return ParagraphStyle(
        name,
        fontName=font,
        fontSize=size,
        leading=leading,
        textColor=colors.HexColor(color),
        allowOrphans=0,
        allowWidows=0,
        **kwargs,
    )


def clean(text):
    return escape(re.sub(r"[\x00-\x08\x0b-\x1f]", "", text))


def furniture(canvas, doc):
    canvas.saveState()
    canvas.setTitle(doc.title)
    canvas.setFillColor(colors.HexColor(TEAL))
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(M, H - 44, "KNOWLEDGE CANON")
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.setFont("Helvetica", 9)
    canvas.drawRightString(W - M, H - 44, "UNIFIED TEXTBOOK")
    canvas.setStrokeColor(colors.HexColor("#C2D6D4"))
    canvas.line(M, H - 55, W - M, H - 55)
    canvas.line(M, 51, W - M, 51)
    canvas.drawString(M, 34, "Reading edition")
    canvas.drawRightString(W - M, 34, str(doc.page))
    canvas.restoreState()


class Document(BaseDocTemplate):
    def afterFlowable(self, flowable):
        if hasattr(flowable, "entry"):
            label, anchor = flowable.entry
            self.canv.bookmarkPage(anchor)
            self.canv.addOutlineEntry(label, anchor)
            self.notify("TOCEntry", (0, clean(label), self.page, anchor))


def source_label(block):
    return f"{block['title']}, p. {block['page_no']}"


def render(title, chapters, sources, warnings):
    buf = BytesIO()
    doc = Document(buf, pagesize=A4, title=title, author="Knowledge Canon")
    doc.addPageTemplates(
        [
            PageTemplate(
                id="reading",
                onPage=furniture,
                frames=[
                    Frame(
                        M, 63, WIDTH, H - 136, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0
                    )
                ],
            )
        ]
    )
    heading = style("chapter", 24, 30, "Helvetica-Bold", spaceAfter=15, keepWithNext=True)
    label = style("label", 10, 14, "Helvetica-Bold", TEAL, spaceAfter=7, keepWithNext=True)
    section = style(
        "section", 15, 20, "Helvetica-Bold", TEAL, spaceBefore=11, spaceAfter=7, keepWithNext=True
    )
    body = style("body", 11.5, 16, _font(), spaceAfter=6)
    note = style("note", 9.5, 14, color=MUTED, spaceAfter=6)
    toc = TableOfContents()
    toc.levelStyles = [style("entry", 11.5, 18, spaceBefore=6)]
    toc.dotsMinLevel = 0
    count = f"{len(sources)} SOURCE{'S' if len(sources) != 1 else ''}   /   {len(chapters)} CHAPTER{'S' if len(chapters) != 1 else ''}"
    story = [
        Spacer(1, 26),
        Paragraph(count, label),
        Paragraph(clean(title), style("title", 34, 40, "Helvetica-Bold", spaceAfter=22)),
        Paragraph("Contents", section),
        toc,
    ]
    if warnings:
        story.extend(
            [
                Spacer(1, 15),
                Paragraph("Some pages need review. See the processing report for details.", note),
            ]
        )
    story.extend([Spacer(1, 20), Paragraph("Source documents", section)])
    for src in sources:
        story.append(Paragraph(clean(src["title"]) + f"   /   {src['page_count']} pp.", note))
    for c in chapters:
        n = c["chapter"]
        name = c["name"]
        h = Paragraph(clean(name), heading)
        h.entry = (f"Part {c['part']}   /   {n}.   {name}", f"chapter-{n}")
        if not c["items"]:
            continue
        story.extend(
            [
                CondPageBreak(150) if len(chapters) > 5 else PageBreak(),
                Spacer(1, 12),
                Paragraph(f"PART {c['part']}    /    CHAPTER {n}", label),
                h,
            ]
        )
        refs, number, current = {}, 0, None
        if not c["items"]:
            story.append(
                Paragraph("No readable body content. Check the source in the processing report.", note)
            )
        subsection = 0
        skip = set()
        last_conflict = None
        for idx, b in enumerate(c["items"]):
            if b["id"] in skip:
                continue
            if b["section"] != current:
                current = b["section"]
                if current and current != name:
                    subsection += 1
                    subtitle = re.sub(r"^(?:section\s+)?\d+(?:\.\d+)+\s+", "", current, flags=re.I)
                    story.append(Paragraph(f"{n}.{subsection}   " + clean(subtitle), section))
            provenance = tuple(dict.fromkeys(source_label(s) for s in b["support"]))
            ref = refs.setdefault(provenance, len(refs) + 1)
            mark = f' <font name="Helvetica" size="8" color="{TEAL}">[{ref}]</font>'
            kind = b["category"]
            if b["picture"]:
                img = Image(BytesIO(b["picture"]))
                bw = b["x1"] - b["x0"]
                factor = min(
                    WIDTH / img.drawWidth,
                    (390 if kind == "scan" else 460) / img.drawHeight,
                    (bw * (1.12 if kind in ("equation", "code") else 0.85)) / img.drawWidth,
                )
                img.drawWidth *= factor
                img.drawHeight *= factor
                img.hAlign = "LEFT"
                if kind in VISUAL:
                    number += 1
                    desc = f"Figure {n}.{number}" if kind != "scan" else "Original page"
                else:
                    desc = kind.capitalize()
                if kind in VISUAL and idx + 1 < len(c["items"]):
                    cap = c["items"][idx + 1]
                    if (
                        cap["category"] == "caption"
                        and cap["source_id"] == b["source_id"]
                        and cap["page_no"] == b["page_no"]
                        and {x["source_id"] for x in cap["support"]}
                        == {x["source_id"] for x in b["support"]}
                    ):
                        desc += "   " + clean(
                            re.sub(
                                r"^(?:Figure|Fig\.)\s*\d+(?:\.\d+)*[.:]?\s*",
                                "",
                                cap["normalized"],
                                flags=re.I,
                            )
                        )
                        skip.add(cap["id"])
                items = [Spacer(1, 3), img, Spacer(1, 4), Paragraph(desc + mark, note)]
                story.append(KeepTogether(items))
            elif kind == "caption":
                story.append(Paragraph(clean(b["normalized"]) + mark, note))
            else:
                if b["disposition"] == "conflicting" and last_conflict != b["source_id"]:
                    last_conflict = b["source_id"]
                    story.append(Paragraph(clean(b["title"]) + " · Compare conditions", label))
                story.append(Paragraph(clean(b["normalized"]) + mark, body))
        if refs:
            notes = [Paragraph("Source notes", section)]
            for entries, idx in refs.items():
                notes.append(Paragraph(f"[{idx}]  " + clean("  /  ".join(entries)), note))
            story.append(KeepTogether(notes))
    doc.multiBuild(story)
    return buf.getvalue()
