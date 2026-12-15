"""Publication-grade A5 book PDF renderer for authored canonical curriculums."""

from __future__ import annotations

import io
import os
import re
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A5
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BalancedColumns,
    BaseDocTemplate,
    Frame,
    HRFlowable,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

# Page trim and editorial palette
_PAGE_W, _PAGE_H = A5
_MARGIN_X = 44
_MARGIN_TOP = 46
_MARGIN_BOTTOM = 46
_CONTENT_W = _PAGE_W - 2 * _MARGIN_X
_CONTENT_H = _PAGE_H - _MARGIN_TOP - _MARGIN_BOTTOM

_COL_FOREST = colors.HexColor("#163d33")
_COL_FOREST_MID = colors.HexColor("#2b5c4d")
_COL_SAGE_BG = colors.HexColor("#eef5f1")
_COL_CALLOUT_BG = colors.HexColor("#f6f8f6")
_COL_CALLOUT_BORDER = colors.HexColor("#cfd9d4")
_COL_DIFF_BG = colors.HexColor("#f4f7f6")
_COL_CREAM_BG = colors.HexColor("#faf8f3")
_COL_AMBER_RULE = colors.HexColor("#8c6d3f")
_COL_INK = colors.HexColor("#1f2421")
_COL_HEADING = colors.HexColor("#111827")
_COL_MUTED = colors.HexColor("#55605b")
_COL_RULE = colors.HexColor("#d8e0dc")

_WIN_FONT_DIR = r"C:\Windows\Fonts"
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_UNICODE_FALLBACK_MAP = {
    "\u2014": " -- ",
    "\u2013": "-",
    "\u2012": "-",
    "\u2212": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "\u2022": "*",
    "\u00b7": "-",
    "\u2192": "->",
    "\u2190": "<-",
    "\u21d2": "=>",
    "\u2265": ">=",
    "\u2264": "<=",
    "\u2260": "!=",
    "\u00d7": "x",
    "\u00a0": " ",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
    "\ufe0f": "",
}

_FONT_STATE: dict[str, Any] | None = None


def _try_register_family(
    family_name: str,
    paths: dict[str, str],
) -> tuple[bool, set[int] | None]:
    """Register a 4-face TTF font family if all files exist and return its glyph set."""
    if not all(os.path.isfile(p) for p in paths.values()):
        return False, None
    registered = set(pdfmetrics.getRegisteredFontNames())
    face_names = {
        "normal": family_name,
        "bold": f"{family_name}-Bold",
        "italic": f"{family_name}-Italic",
        "boldItalic": f"{family_name}-BoldItalic",
    }
    cmap: set[int] | None = None
    try:
        for role, font_name in face_names.items():
            if font_name not in registered:
                ttf = TTFont(font_name, paths[role])
                pdfmetrics.registerFont(ttf)
            else:
                ttf = pdfmetrics.getFont(font_name)
            if role == "normal" and hasattr(ttf, "face") and hasattr(ttf.face, "charToGlyph"):
                cmap = set(ttf.face.charToGlyph.keys())
        pdfmetrics.registerFontFamily(
            family_name,
            normal=face_names["normal"],
            bold=face_names["bold"],
            italic=face_names["italic"],
            boldItalic=face_names["boldItalic"],
        )
        return True, cmap
    except Exception:
        return False, None


def _find_dejavu_dir() -> str | None:
    """Locate DejaVu TTF fonts if matplotlib or system font directories provide them."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/dejavu",
    ]
    try:
        import matplotlib  # type: ignore

        candidates.insert(0, os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf"))
    except Exception:
        pass
    for directory in candidates:
        if os.path.isfile(os.path.join(directory, "DejaVuSerif.ttf")):
            return directory
    return None


def _get_fonts() -> dict[str, Any]:
    """Register serif/sans publication fonts once and fall back cleanly if TTF is unavailable."""
    global _FONT_STATE
    if _FONT_STATE is not None:
        return _FONT_STATE

    serif_ok, serif_cmap = _try_register_family(
        "CanonSerif",
        {
            "normal": os.path.join(_WIN_FONT_DIR, "georgia.ttf"),
            "bold": os.path.join(_WIN_FONT_DIR, "georgiab.ttf"),
            "italic": os.path.join(_WIN_FONT_DIR, "georgiai.ttf"),
            "boldItalic": os.path.join(_WIN_FONT_DIR, "georgiaz.ttf"),
        },
    )
    sans_ok, sans_cmap = _try_register_family(
        "CanonSans",
        {
            "normal": os.path.join(_WIN_FONT_DIR, "arial.ttf"),
            "bold": os.path.join(_WIN_FONT_DIR, "arialbd.ttf"),
            "italic": os.path.join(_WIN_FONT_DIR, "ariali.ttf"),
            "boldItalic": os.path.join(_WIN_FONT_DIR, "arialbi.ttf"),
        },
    )

    if not (serif_ok and sans_ok):
        dejavu_dir = _find_dejavu_dir()
        if dejavu_dir:
            if not serif_ok:
                serif_ok, serif_cmap = _try_register_family(
                    "CanonSerif",
                    {
                        "normal": os.path.join(dejavu_dir, "DejaVuSerif.ttf"),
                        "bold": os.path.join(dejavu_dir, "DejaVuSerif-Bold.ttf"),
                        "italic": os.path.join(dejavu_dir, "DejaVuSerif-Italic.ttf"),
                        "boldItalic": os.path.join(dejavu_dir, "DejaVuSerif-BoldItalic.ttf"),
                    },
                )
            if not sans_ok:
                sans_ok, sans_cmap = _try_register_family(
                    "CanonSans",
                    {
                        "normal": os.path.join(dejavu_dir, "DejaVuSans.ttf"),
                        "bold": os.path.join(dejavu_dir, "DejaVuSans-Bold.ttf"),
                        "italic": os.path.join(dejavu_dir, "DejaVuSans-Oblique.ttf"),
                        "boldItalic": os.path.join(dejavu_dir, "DejaVuSans-BoldOblique.ttf"),
                    },
                )

    _FONT_STATE = {
        "serif": "CanonSerif" if serif_ok else "Times-Roman",
        "serif_bold": "CanonSerif-Bold" if serif_ok else "Times-Bold",
        "serif_italic": "CanonSerif-Italic" if serif_ok else "Times-Italic",
        "serif_bold_italic": "CanonSerif-BoldItalic" if serif_ok else "Times-BoldItalic",
        "serif_cmap": serif_cmap if serif_ok else None,
        "sans": "CanonSans" if sans_ok else "Helvetica",
        "sans_bold": "CanonSans-Bold" if sans_ok else "Helvetica-Bold",
        "sans_italic": "CanonSans-Italic" if sans_ok else "Helvetica-Oblique",
        "sans_bold_italic": "CanonSans-BoldItalic" if sans_ok else "Helvetica-BoldOblique",
        "sans_cmap": sans_cmap if sans_ok else None,
    }
    return _FONT_STATE


def _sanitize_plain(value: Any, role: str = "serif") -> str:
    """Clean untrusted text so every character renders cleanly without missing-glyph boxes."""
    if value is None:
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    fonts = _get_fonts()
    cmap = fonts["sans_cmap"] if role == "sans" else fonts["serif_cmap"]

    if cmap is None:
        out: list[str] = []
        for ch in text:
            if ch in _UNICODE_FALLBACK_MAP:
                out.append(_UNICODE_FALLBACK_MAP[ch])
            elif ord(ch) < 256:
                out.append(ch)
            else:
                out.append(" ")
        return "".join(out)

    out = []
    for ch in text:
        code = ord(ch)
        if ch in ("\n", "\t") or code in cmap:
            out.append(ch)
        elif ch in _UNICODE_FALLBACK_MAP:
            out.append(_UNICODE_FALLBACK_MAP[ch])
        elif 0x20 <= code <= 0x7E:
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def _esc(value: Any, role: str = "serif") -> str:
    """Sanitize and XML-escape untrusted text for safe ReportLab Paragraph markup."""
    return escape(_sanitize_plain(value, role=role))


def _esc_single_line(value: Any, role: str = "sans") -> str:
    """Collapse whitespace and XML-escape single-line headings or TOC titles."""
    collapsed = " ".join(_sanitize_plain(value, role=role).split())
    return escape(collapsed)


def _plain_outline(value: Any) -> str:
    """Sanitize a bookmark title without XML escaping (PDF outline strings are plain text)."""
    return " ".join(_sanitize_plain(value, role="sans").split())


def _split_paragraphs(value: Any) -> list[str]:
    """Split text or a list of paragraphs into non-empty stripped strings."""
    if not value:
        return []
    if isinstance(value, str):
        parts = [p.strip() for p in re.split(r"\n\s*\n", value) if p.strip()]
        return parts or ([value.strip()] if value.strip() else [])
    result: list[str] = []
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            result.append(text)
    return result


def _format_grounding(score: Any) -> str | None:
    """Format a 0..1 or 0..100 grounding score as a percentage string."""
    if score is None or score == "":
        return None
    try:
        num = float(score)
    except (TypeError, ValueError):
        return None
    pct = round(num * 100) if 0.0 <= num <= 1.0 else round(num)
    return f"{pct}%"


def _format_source_meta(src: dict[str, Any]) -> str:
    """Build compact metadata text for a source dictionary."""
    parts: list[str] = []
    kind = src.get("kind")
    if kind:
        parts.append(str(kind).upper())
    pages = src.get("page_count")
    if pages:
        parts.append(f"{pages} pp.")
    words = src.get("word_count")
    if words:
        try:
            parts.append(f"{int(words):,} words")
        except (TypeError, ValueError):
            parts.append(f"{words} words")
    return " · ".join(parts)


def _make_styles() -> dict[str, ParagraphStyle]:
    """Build the typographic stylesheet for the A5 curriculum book."""
    fonts = _get_fonts()
    sf = fonts["serif"]
    sf_b = fonts["serif_bold"]
    sf_i = fonts["serif_italic"]
    sn = fonts["sans"]
    sn_b = fonts["sans_bold"]
    sn_i = fonts["sans_italic"]

    return {
        "cover_kicker": ParagraphStyle(
            "CoverKicker",
            fontName=sn_b,
            fontSize=8.0,
            leading=11,
            textColor=_COL_FOREST,
            alignment=TA_LEFT,
            spaceAfter=12,
        ),
        "cover_title": ParagraphStyle(
            "CoverTitle",
            fontName=sf_b,
            fontSize=23.5,
            leading=28.5,
            textColor=_COL_HEADING,
            alignment=TA_LEFT,
            spaceAfter=10,
        ),
        "cover_subtitle": ParagraphStyle(
            "CoverSubtitle",
            fontName=sf_i,
            fontSize=11.0,
            leading=15.5,
            textColor=_COL_MUTED,
            alignment=TA_LEFT,
            spaceAfter=16,
        ),
        "cover_source_hdr": ParagraphStyle(
            "CoverSourceHdr",
            fontName=sn_b,
            fontSize=7.5,
            leading=10,
            textColor=_COL_FOREST,
            spaceBefore=8,
            spaceAfter=5,
        ),
        "cover_source_item": ParagraphStyle(
            "CoverSourceItem",
            fontName=sn,
            fontSize=8.5,
            leading=12.5,
            textColor=_COL_INK,
            spaceAfter=3,
        ),
        "front_heading": ParagraphStyle(
            "FrontHeading",
            fontName=sf_b,
            fontSize=17.0,
            leading=22,
            textColor=_COL_FOREST,
            spaceBefore=2,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "kicker": ParagraphStyle(
            "Kicker",
            fontName=sn_b,
            fontSize=7.5,
            leading=10,
            textColor=_COL_FOREST,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "chapter_num": ParagraphStyle(
            "ChapterNum",
            fontName=sf_b,
            fontSize=24.0,
            leading=26,
            textColor=_COL_FOREST,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "chapter_title": ParagraphStyle(
            "ChapterTitle",
            fontName=sf_b,
            fontSize=17.5,
            leading=22,
            textColor=_COL_HEADING,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "chapter_subtitle": ParagraphStyle(
            "ChapterSubtitle",
            fontName=sf_i,
            fontSize=10.5,
            leading=14.5,
            textColor=_COL_MUTED,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "chapter_meta": ParagraphStyle(
            "ChapterMeta",
            fontName=sn,
            fontSize=8.0,
            leading=11.5,
            textColor=_COL_MUTED,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "section_heading": ParagraphStyle(
            "SectionHeading",
            fontName=sf_b,
            fontSize=14.0,
            leading=18.0,
            textColor=_COL_FOREST,
            spaceBefore=12,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "section_source": ParagraphStyle(
            "SectionSource",
            fontName=sn_i,
            fontSize=8.0,
            leading=11,
            textColor=_COL_MUTED,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "sub_heading": ParagraphStyle(
            "SubHeading",
            fontName=sn_b,
            fontSize=10.0,
            leading=13.5,
            textColor=_COL_FOREST,
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "BodyProse",
            fontName=sf,
            fontSize=10.0,
            leading=14.5,
            textColor=_COL_INK,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "body_left": ParagraphStyle(
            "BodyLeft",
            fontName=sf,
            fontSize=9.5,
            leading=13.5,
            textColor=_COL_INK,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "callout_hdr": ParagraphStyle(
            "CalloutHdr",
            fontName=sn_b,
            fontSize=7.5,
            leading=10,
            textColor=_COL_FOREST,
            spaceAfter=3,
        ),
        "callout_quote": ParagraphStyle(
            "CalloutQuote",
            fontName=sn,
            fontSize=8.5,
            leading=12.0,
            textColor=_COL_INK,
            alignment=TA_LEFT,
            spaceAfter=2,
        ),
        "callout_cite": ParagraphStyle(
            "CalloutCite",
            fontName=sn_b,
            fontSize=8.0,
            leading=11.0,
            textColor=_COL_MUTED,
            alignment=TA_LEFT,
            spaceAfter=2,
        ),
        "diff_axis": ParagraphStyle(
            "DiffAxis",
            fontName=sn_b,
            fontSize=9.0,
            leading=12.5,
            textColor=_COL_HEADING,
            spaceAfter=3,
        ),
        "diff_item": ParagraphStyle(
            "DiffItem",
            fontName=sn,
            fontSize=8.5,
            leading=12.0,
            textColor=_COL_INK,
            leftIndent=8,
            firstLineIndent=-8,
            spaceAfter=2,
        ),
        "diff_synth": ParagraphStyle(
            "DiffSynth",
            fontName=sn,
            fontSize=8.5,
            leading=12.0,
            textColor=_COL_FOREST,
            spaceBefore=2,
        ),
        "exercise_hdr": ParagraphStyle(
            "ExerciseHdr",
            fontName=sn_b,
            fontSize=8.5,
            leading=11.5,
            textColor=colors.white,
        ),
        "exercise_body": ParagraphStyle(
            "ExerciseBody",
            fontName=sf,
            fontSize=9.2,
            leading=13.2,
            textColor=_COL_INK,
            alignment=TA_LEFT,
            spaceAfter=3,
        ),
        "principle": ParagraphStyle(
            "PrincipleBody",
            fontName=sf_i,
            fontSize=9.5,
            leading=13.5,
            textColor=_COL_INK,
            alignment=TA_LEFT,
        ),
        "list_item": ParagraphStyle(
            "ListItem",
            fontName=sf,
            fontSize=9.5,
            leading=13.5,
            textColor=_COL_INK,
            leftIndent=12,
            firstLineIndent=-12,
            spaceAfter=3.5,
        ),
        "ref_item": ParagraphStyle(
            "RefItem",
            fontName=sn,
            fontSize=8.0,
            leading=11.2,
            textColor=_COL_MUTED,
            leftIndent=10,
            firstLineIndent=-10,
            spaceAfter=2,
        ),
        "digest_title": ParagraphStyle(
            "DigestTitle",
            fontName=sf_b,
            fontSize=11.5,
            leading=15.0,
            textColor=_COL_FOREST,
            spaceBefore=8,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "digest_meta": ParagraphStyle(
            "DigestMeta",
            fontName=sn,
            fontSize=8.0,
            leading=11.0,
            textColor=_COL_MUTED,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "digest_tags": ParagraphStyle(
            "DigestTags",
            fontName=sn,
            fontSize=8.5,
            leading=12.0,
            textColor=_COL_MUTED,
            spaceAfter=6,
        ),
        "sep_dots": ParagraphStyle(
            "SepDots",
            fontName=sf,
            fontSize=10.0,
            leading=14.0,
            textColor=_COL_MUTED,
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=7,
        ),
        "passage_cite": ParagraphStyle(
            "PassageCite",
            fontName=sn_i,
            fontSize=8.5,
            leading=11.5,
            textColor=_COL_MUTED,
            alignment=TA_LEFT,
            spaceAfter=3,
        ),
        "glossary_entry": ParagraphStyle(
            "GlossaryEntry",
            fontName=sf,
            fontSize=9.2,
            leading=13.0,
            textColor=_COL_INK,
            spaceAfter=5,
        ),
        "index_entry": ParagraphStyle(
            "IndexEntry",
            fontName=sn,
            fontSize=8.3,
            leading=11.5,
            textColor=_COL_INK,
            leftIndent=8,
            firstLineIndent=-8,
            spaceAfter=3,
        ),
        "toc_0": ParagraphStyle(
            "TOC0",
            fontName=sn_b,
            fontSize=9.5,
            leading=13.0,
            textColor=_COL_HEADING,
            leftIndent=0,
            rightIndent=28,
            spaceBefore=4,
            spaceAfter=1,
        ),
        "toc_1": ParagraphStyle(
            "TOC1",
            fontName=sn,
            fontSize=8.5,
            leading=11.5,
            textColor=_COL_MUTED,
            leftIndent=14,
            rightIndent=28,
            spaceBefore=0.5,
            spaceAfter=1,
        ),
    }


def _toc_heading(
    text: str,
    style: ParagraphStyle,
    level: int,
    key: str,
    outline_title: str | None = None,
    toc_title: str | None = None,
) -> Paragraph:
    """Create a heading Paragraph tagged for TOC and PDF bookmark outline registration."""
    para = Paragraph(text, style)
    para._toc_meta = (
        level,
        _esc_single_line(toc_title if toc_title is not None else outline_title or text),
        key,
        _plain_outline(outline_title if outline_title is not None else text),
    )
    return para


class _CurriculumDocTemplate(BaseDocTemplate):
    """A5 book document template with cover/body page chrome, TOC hooks, and PDF bookmarks."""

    def __init__(self, filename: io.BytesIO, book_title: str, **kwargs: Any) -> None:
        super().__init__(filename, pagesize=A5, **kwargs)
        self.book_title = book_title
        fonts = _get_fonts()
        self._footer_font = fonts["sans"]

        cover_frame = Frame(
            _MARGIN_X,
            _MARGIN_BOTTOM,
            _CONTENT_W,
            _CONTENT_H,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="cover_frame",
        )
        body_frame = Frame(
            _MARGIN_X,
            _MARGIN_BOTTOM,
            _CONTENT_W,
            _CONTENT_H,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="body_frame",
        )
        self.addPageTemplates(
            [
                PageTemplate(id="Cover", frames=[cover_frame], onPage=self._draw_cover_chrome),
                PageTemplate(id="Body", frames=[body_frame], onPage=self._draw_body_chrome),
            ]
        )

    def _draw_cover_chrome(self, canvas: Any, _doc: Any) -> None:
        """Draw crisp editorial accent geometry on the cover page without a page number."""
        canvas.saveState()
        canvas.setFillColor(_COL_FOREST)
        canvas.rect(0, 0, 10, _PAGE_H, stroke=0, fill=1)
        canvas.setStrokeColor(_COL_RULE)
        canvas.setLineWidth(0.75)
        canvas.line(_MARGIN_X, _PAGE_H - 36, _PAGE_W - _MARGIN_X, _PAGE_H - 36)
        canvas.line(_MARGIN_X, 36, _PAGE_W - _MARGIN_X, 36)
        canvas.restoreState()

    def _draw_body_chrome(self, canvas: Any, _doc: Any) -> None:
        """Draw subtle centered page numbers at the bottom of non-cover pages."""
        canvas.saveState()
        canvas.setFont(self._footer_font, 8.5)
        canvas.setFillColor(_COL_MUTED)
        canvas.drawCentredString(_PAGE_W / 2.0, 26, str(self.page))
        canvas.restoreState()

    def afterFlowable(self, flowable: Any) -> None:
        """Emit TOC entries and PDF outline bookmarks for tagged headings."""
        meta = getattr(flowable, "_toc_meta", None)
        if not meta:
            return
        level, toc_label, key, outline_label = meta
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(outline_label, key, level=level, closed=False)
        self.notify("TOCEntry", (level, toc_label, self.page, key))


def _build_cover(book_plan: dict[str, Any], styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Build Page 1 typographic cover flowables."""
    story: list[Any] = [Spacer(1, 26)]
    sources = book_plan.get("sources") or []
    chapters = book_plan.get("chapters") or []
    kicker_parts = ["CANONICAL CURRICULUM"]
    if sources:
        kicker_parts.append(f"{len(sources)} SOURCE{'S' if len(sources) != 1 else ''}")
    if chapters:
        kicker_parts.append(f"{len(chapters)} CHAPTER{'S' if len(chapters) != 1 else ''}")
    story.append(Paragraph(_esc(" · ".join(kicker_parts), "sans"), styles["cover_kicker"]))

    title = book_plan.get("title") or "Canonical Curriculum"
    subtitle = book_plan.get("subtitle") or ""
    story.append(Paragraph(_esc(title, "serif"), styles["cover_title"]))
    if subtitle:
        story.append(Paragraph(_esc(subtitle, "serif"), styles["cover_subtitle"]))

    story.append(
        HRFlowable(
            width="30%",
            thickness=1.75,
            color=_COL_FOREST,
            hAlign="LEFT",
            spaceBefore=4,
            spaceAfter=18,
        )
    )

    if sources:
        story.append(Paragraph("SOURCE CANON", styles["cover_source_hdr"]))
        for src in sources:
            if not isinstance(src, dict):
                story.append(Paragraph(f"• {_esc(src, 'sans')}", styles["cover_source_item"]))
                continue
            src_title = _esc(src.get("title") or "Untitled Source", "sans")
            meta = _format_source_meta(src)
            line = f"<b>{src_title}</b>"
            if meta:
                line += f" <font color='#55605b'>— {_esc(meta, 'sans')}</font>"
            story.append(Paragraph(line, styles["cover_source_item"]))

    story.append(NextPageTemplate("Body"))
    story.append(PageBreak())
    return story


def _build_toc(styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Build the auto-calculated Table of Contents section."""
    toc = TableOfContents()
    toc.dotsMinLevel = 0
    toc.levelStyles = [styles["toc_0"], styles["toc_1"]]
    toc.tableStyle = TableStyle(
        [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 1),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ]
    )
    return [
        Paragraph("Contents", styles["front_heading"]),
        HRFlowable(width="100%", thickness=0.75, color=_COL_RULE, spaceBefore=0, spaceAfter=8),
        toc,
        PageBreak(),
    ]


def _build_introduction(book_plan: dict[str, Any], styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Build the Book Introduction and Thematic Arcs."""
    intro = book_plan.get("introduction")
    if not isinstance(intro, dict):
        return []
    hook_title = (intro.get("hook_title") or "").strip()
    paragraphs = _split_paragraphs(intro.get("paragraphs"))
    arcs = intro.get("arcs") or []
    if not (hook_title or paragraphs or arcs):
        return []

    story: list[Any] = []
    if hook_title and hook_title.lower() != "introduction":
        story.append(Paragraph("INTRODUCTION", styles["kicker"]))
        story.append(
            _toc_heading(
                _esc(hook_title, "serif"),
                styles["front_heading"],
                level=0,
                key="front_intro",
                outline_title=f"Introduction: {hook_title}",
            )
        )
    else:
        story.append(
            _toc_heading(
                "Introduction",
                styles["front_heading"],
                level=0,
                key="front_intro",
                outline_title="Introduction",
            )
        )
    story.append(HRFlowable(width="100%", thickness=0.6, color=_COL_RULE, spaceBefore=0, spaceAfter=8))

    for para in paragraphs:
        story.append(Paragraph(_esc(para, "serif"), styles["body"]))

    if arcs:
        story.append(Paragraph("Thematic Arcs", styles["sub_heading"]))
        for idx, arc in enumerate(arcs, 1):
            if isinstance(arc, dict):
                arc_title = arc.get("title") or arc.get("name") or f"Arc {idx}"
                arc_desc = arc.get("description") or arc.get("summary") or arc.get("body") or ""
                text = f"<b>{idx}. {_esc(arc_title, 'serif')}</b>"
                if arc_desc:
                    text += f" — {_esc(arc_desc, 'serif')}"
            else:
                text = f"<b>{idx}.</b> {_esc(arc, 'serif')}"
            story.append(Paragraph(text, styles["list_item"]))

    story.append(PageBreak())
    return story


def _build_book_digests(book_plan: dict[str, Any], styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Build the Per-Book Executive Digests section."""
    summaries = book_plan.get("book_summaries") or []
    if not summaries:
        return []

    story: list[Any] = [
        Paragraph("OVERVIEW", styles["kicker"]),
        _toc_heading(
            "Source Book Digests",
            styles["front_heading"],
            level=0,
            key="front_digests",
            outline_title="Source Book Digests",
        ),
        HRFlowable(width="100%", thickness=0.6, color=_COL_RULE, spaceBefore=0, spaceAfter=6),
    ]

    for idx, bsum in enumerate(summaries, 1):
        if not isinstance(bsum, dict):
            continue
        title = bsum.get("title") or f"Source {idx}"
        story.append(
            _toc_heading(
                _esc(f"{idx}. {title}", "serif"),
                styles["digest_title"],
                level=1,
                key=f"digest_{idx}",
                outline_title=title,
            )
        )
        meta_parts: list[str] = []
        if bsum.get("page_count"):
            meta_parts.append(f"{bsum['page_count']} pp.")
        if bsum.get("word_count"):
            try:
                meta_parts.append(f"{int(bsum['word_count']):,} words")
            except (TypeError, ValueError):
                meta_parts.append(f"{bsum['word_count']} words")
        g_str = _format_grounding(bsum.get("grounding_score"))
        if g_str:
            meta_parts.append(f"Exact wording {g_str}")
        if meta_parts:
            story.append(Paragraph(_esc(" · ".join(meta_parts), "sans"), styles["digest_meta"]))

        for para in _split_paragraphs(bsum.get("executive_summary")):
            story.append(Paragraph(_esc(para, "serif"), styles["body"]))

        concepts = [str(c).strip() for c in (bsum.get("key_concepts") or []) if str(c).strip()]
        if concepts:
            tags_str = ", ".join(_esc(c, "sans") for c in concepts)
            story.append(Paragraph(f"<b>Key concepts:</b> {tags_str}", styles["digest_tags"]))

    return story


def _fmt_page_label(page: Any) -> str:
    s = str(page).strip()
    if s.casefold().startswith(("p.", "pp.", "web")):
        return _esc(s, "sans")
    return f"p. {_esc(s, 'sans')}"


def _build_other_books_box(items: list[Any], styles: dict[str, ParagraphStyle]) -> Table | None:
    """Build the stroked FROM THE OTHER BOOKS comparative quote callout table."""
    valid_items = [it for it in (items or []) if isinstance(it, dict) and (it.get("quote") or it.get("book"))]
    if not valid_items:
        return None

    rows: list[list[Any]] = [[Paragraph("FROM THE OTHER BOOKS", styles["callout_hdr"])]]
    for it in valid_items:
        book = _esc(it.get("book") or "Source", "sans")
        quote = _esc(it.get("quote") or "", "sans")
        page = it.get("page")
        cite = f"{book}, {_fmt_page_label(page)}" if page not in (None, "", 0) else book
        cell_items: list[Any] = []
        if quote:
            cell_items.append(Paragraph(f"\u201c{quote}\u201d", styles["callout_quote"]))
        cell_items.append(Paragraph(f"— {cite}", styles["callout_cite"]))
        rows.append([cell_items])

    tbl = Table(rows, colWidths=[_CONTENT_W], repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _COL_CALLOUT_BG),
                ("BOX", (0, 0), (-1, -1), 0.9, _COL_CALLOUT_BORDER),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, _COL_CALLOUT_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                ("TOPPADDING", (0, 1), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return tbl


def _build_where_books_differ_box(diff: Any, styles: dict[str, ParagraphStyle]) -> Table | None:
    """Build the left-accented WHERE THE BOOKS DIFFER synthesis block."""
    if not isinstance(diff, dict):
        return None
    axis = (diff.get("axis") or "").strip()
    positions = [p for p in (diff.get("positions") or []) if isinstance(p, dict)]
    synthesis = (diff.get("synthesis") or "").strip()
    if not (axis or positions or synthesis):
        return None

    rows: list[list[Any]] = []
    hdr_items: list[Any] = [Paragraph("WHERE THE BOOKS DIFFER", styles["callout_hdr"])]
    if axis:
        hdr_items.append(Paragraph(_esc(axis, "sans"), styles["diff_axis"]))
    rows.append([hdr_items])

    for pos in positions:
        tag = _esc(pos.get("tag") or "", "sans")
        book = _esc(pos.get("book") or "", "sans")
        stance = _esc(pos.get("stance") or "", "sans")
        if tag and book:
            lead = f"<b>{tag}</b> ({book})"
        elif tag:
            lead = f"<b>{tag}</b>"
        else:
            lead = f"<b>{book}</b>" if book else ""
        text = f"• {lead} — {stance}" if lead and stance else f"• {lead or stance}"
        rows.append([Paragraph(text, styles["diff_item"])])

    if synthesis:
        rows.append([Paragraph(f"<b>Synthesis:</b> {_esc(synthesis, 'sans')}", styles["diff_synth"])])

    tbl = Table(rows, colWidths=[_CONTENT_W], repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _COL_DIFF_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, _COL_FOREST_MID),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 1), (-1, -1), 2),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return tbl


def _build_exercise_box(ex: Any, styles: dict[str, ParagraphStyle]) -> Table | None:
    """Build the dark-header NOW YOU TRY! exercise callout box."""
    if not isinstance(ex, dict):
        return None
    ex_title = (ex.get("title") or "").strip()
    body_paras = _split_paragraphs(ex.get("body"))
    if not (ex_title or body_paras):
        return None

    hdr_label = f"NOW YOU TRY! · {_esc(ex_title, 'sans')}" if ex_title else "NOW YOU TRY!"
    rows: list[list[Any]] = [[Paragraph(hdr_label, styles["exercise_hdr"])]]
    for para in body_paras or [""]:
        rows.append([Paragraph(_esc(para, "serif"), styles["exercise_body"])])

    tbl = Table(rows, colWidths=[_CONTENT_W], repeatRows=1)
    style_cmds: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), _COL_FOREST),
        ("BACKGROUND", (0, 1), (-1, -1), _COL_SAGE_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, _COL_FOREST),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("TOPPADDING", (0, 1), (-1, 1), 7),
        ("TOPPADDING", (0, 2), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 1), (-1, -2), 2),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
    if len(rows) >= 2:
        style_cmds.append(("NOSPLIT", (0, 0), (0, 1)))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _build_principle_box(callout: str, styles: dict[str, ParagraphStyle]) -> Table:
    """Build the warm left-accented Core Principle box."""
    rows = [
        [Paragraph("CORE PRINCIPLE", styles["callout_hdr"])],
        [Paragraph(_esc(callout, "serif"), styles["principle"])],
    ]
    tbl = Table(rows, colWidths=[_CONTENT_W])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _COL_CREAM_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, _COL_AMBER_RULE),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
                ("NOSPLIT", (0, 0), (-1, -1)),
            ]
        )
    )
    return tbl


def _format_citation(ref: Any) -> str:
    """Format a chapter citation item consistently."""
    if not isinstance(ref, dict):
        return _esc(ref, "sans")
    title = _esc(ref.get("title") or ref.get("book") or "Source", "sans")
    kind = ref.get("kind")
    web_url = ref.get("web_url")
    page = ref.get("page_no") if ref.get("page_no") is not None else ref.get("page")
    if kind == "web":
        where = f"Web · {_esc(web_url, 'sans')}" if web_url else "Web source"
    elif page not in (None, "", 0):
        where = f"p. {_esc(page, 'sans')}"
    else:
        where = ""
    return f"{title} · {where}" if where else title


def _build_chapters(book_plan: dict[str, Any], styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Build all curriculum chapters and their sections, callouts, exercises, and chapter-end blocks."""
    chapters = book_plan.get("chapters") or []
    story: list[Any] = []

    for idx, ch in enumerate(chapters, 1):
        if not isinstance(ch, dict):
            continue
        if book_plan.get("compact"):
            from reportlab.platypus import CondPageBreak
            story.append(CondPageBreak(175))
        else:
            story.append(PageBreak())

        ch_no = ch.get("chapter_no", idx)
        kicker = (ch.get("kicker") or "").strip()
        title = (ch.get("title") or f"Chapter {ch_no}").strip()
        subtitle = (ch.get("subtitle") or "").strip()

        if kicker:
            story.append(Paragraph(_esc(kicker.upper(), "sans"), styles["kicker"]))
        else:
            story.append(Paragraph(f"CHAPTER {_esc(ch_no, 'sans')}", styles["kicker"]))

        story.append(Paragraph(_esc(str(ch_no).zfill(2) if str(ch_no).isdigit() and int(ch_no) < 10 else ch_no, "serif"), styles["chapter_num"]))
        story.append(
            _toc_heading(
                _esc(title, "serif"),
                styles["chapter_title"],
                level=0,
                key=f"ch_{idx}",
                outline_title=f"{ch_no}. {title}",
                toc_title=f"{ch_no}. {title}",
            )
        )
        if subtitle:
            story.append(Paragraph(_esc(subtitle, "serif"), styles["chapter_subtitle"]))

        meta_bits: list[str] = []
        g_str = _format_grounding(ch.get("grounding_score"))
        if g_str:
            meta_bits.append(f"Word overlap {g_str}")
        if ch.get("source_count"):
            sc = ch["source_count"]
            meta_bits.append(f"{sc} source{'s' if sc != 1 else ''}")
        keywords = [str(k).strip() for k in (ch.get("keywords") or []) if str(k).strip()]
        if keywords:
            meta_bits.append("Keywords: " + ", ".join(keywords[:6]))
        if meta_bits:
            story.append(Paragraph(_esc(" · ".join(meta_bits), "sans"), styles["chapter_meta"]))

        contexts = [str(c).strip() for c in (ch.get("action_contexts") or []) if str(c).strip()]
        if contexts:
            story.append(Paragraph(_esc("Contexts: " + "  |  ".join(contexts[:3]), "sans"), styles["chapter_meta"]))

        story.append(HRFlowable(width="100%", thickness=0.75, color=_COL_RULE, spaceBefore=4, spaceAfter=10))

        sections = [s for s in (ch.get("sections") or []) if isinstance(s, dict)]
        if sections:
            for s_idx, sec in enumerate(sections, 1):
                sec_title = (sec.get("title") or f"Section {ch_no}.{s_idx}").strip()
                story.append(
                    _toc_heading(
                        _esc(sec_title, "serif"),
                        styles["section_heading"],
                        level=1,
                        key=f"ch_{idx}_sec_{s_idx}",
                        outline_title=sec_title,
                    )
                )
                primary_src = sec.get("primary_source")
                if isinstance(primary_src, dict):
                    p_title = primary_src.get("title") or primary_src.get("book") or ""
                    p_page = primary_src.get("page") or primary_src.get("page_no")
                    src_label = f"{p_title}, {_fmt_page_label(p_page)}" if p_title and p_page else p_title
                else:
                    src_label = str(primary_src).strip() if primary_src else ""
                if src_label:
                    story.append(Paragraph(f"Primary lens: {_esc(src_label, 'sans')}", styles["section_source"]))

                for para in _split_paragraphs(sec.get("paragraphs")):
                    story.append(Paragraph(_esc(para, "serif"), styles["body"]))

                other_box = _build_other_books_box(sec.get("from_other_books") or [], styles)
                if other_box is not None:
                    story.append(Spacer(1, 4))
                    story.append(other_box)
                    story.append(Spacer(1, 7))

                diff_box = _build_where_books_differ_box(sec.get("where_books_differ"), styles)
                if diff_box is not None:
                    story.append(Spacer(1, 3))
                    story.append(diff_box)
                    story.append(Spacer(1, 7))

                for ex in sec.get("exercises") or []:
                    ex_box = _build_exercise_box(ex, styles)
                    if ex_box is not None:
                        story.append(Spacer(1, 3))
                        story.append(ex_box)
                        story.append(Spacer(1, 7))
        else:
            for para in _split_paragraphs(ch.get("paragraphs")):
                story.append(Paragraph(_esc(para, "serif"), styles["body"]))

        callout = (ch.get("callout") or "").strip()
        if callout:
            story.append(Spacer(1, 5))
            story.append(_build_principle_box(callout, styles))
            story.append(Spacer(1, 6))

        summary_pts = [str(p).strip() for p in (ch.get("summary_points") or []) if str(p).strip()]
        if summary_pts:
            story.append(Paragraph("Summary", styles["sub_heading"]))
            for pt in summary_pts:
                story.append(Paragraph(f"• {_esc(pt, 'serif')}", styles["list_item"]))

        questions = [str(q).strip() for q in (ch.get("questions") or []) if str(q).strip()]
        if questions:
            story.append(Paragraph("Questions", styles["sub_heading"]))
            for q_idx, q in enumerate(questions, 1):
                story.append(Paragraph(f"<b>{q_idx}.</b> {_esc(q, 'serif')}", styles["list_item"]))

        citations = ch.get("citations") or []
        if citations:
            story.append(Paragraph("References", styles["sub_heading"]))
            for ref in citations:
                story.append(Paragraph(f"• {_format_citation(ref)}", styles["ref_item"]))

    return story


def _build_back_matter(book_plan: dict[str, Any], styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Build Conclusion, Source Books & References, Glossary, and 2-column Index."""
    story: list[Any] = []

    conclusion = book_plan.get("conclusion")
    if isinstance(conclusion, dict):
        passages = [p for p in (conclusion.get("passages") or []) if isinstance(p, dict) and p.get("text")]
        extra_paras = _split_paragraphs(conclusion.get("paragraphs"))
        if passages or extra_paras:
            story.append(PageBreak())
            story.append(
                _toc_heading(
                    "Conclusion",
                    styles["front_heading"],
                    level=0,
                    key="back_conclusion",
                    outline_title="Conclusion",
                )
            )
            story.append(HRFlowable(width="100%", thickness=0.6, color=_COL_RULE, spaceBefore=0, spaceAfter=8))
            for para in extra_paras:
                story.append(Paragraph(_esc(para, "serif"), styles["body"]))
            for idx, psg in enumerate(passages):
                for para in _split_paragraphs(psg.get("text")):
                    story.append(Paragraph(_esc(para, "serif"), styles["body"]))
                src = _esc(psg.get("source") or "", "sans")
                page = psg.get("page")
                if src and page not in (None, "", 0):
                    story.append(Paragraph(f"— {src}, {_fmt_page_label(page)}", styles["passage_cite"]))
                elif src:
                    story.append(Paragraph(f"— {src}", styles["passage_cite"]))
                if idx < len(passages) - 1:
                    story.append(Paragraph("·  ·  ·", styles["sep_dots"]))

    sources = book_plan.get("sources") or []
    if sources:
        story.append(PageBreak())
        story.append(
            _toc_heading(
                "Source Books & References",
                styles["front_heading"],
                level=0,
                key="back_sources",
                outline_title="Source Books & References",
            )
        )
        story.append(HRFlowable(width="100%", thickness=0.6, color=_COL_RULE, spaceBefore=0, spaceAfter=8))
        for idx, src in enumerate(sources, 1):
            if not isinstance(src, dict):
                story.append(Paragraph(f"<b>{idx}.</b> {_esc(src, 'serif')}", styles["list_item"]))
                continue
            src_title = _esc(src.get("title") or f"Source {idx}", "serif")
            meta = _format_source_meta(src)
            line = f"<b>{idx}. {src_title}</b>"
            if meta:
                line += f" <font color='#55605b'>— {_esc(meta, 'sans')}</font>"
            story.append(Paragraph(line, styles["list_item"]))

    glossary = [g for g in (book_plan.get("glossary") or []) if isinstance(g, dict) and g.get("term")]
    if glossary:
        story.append(PageBreak())
        story.append(
            _toc_heading(
                "Glossary",
                styles["front_heading"],
                level=0,
                key="back_glossary",
                outline_title="Glossary",
            )
        )
        story.append(HRFlowable(width="100%", thickness=0.6, color=_COL_RULE, spaceBefore=0, spaceAfter=8))
        for entry in glossary:
            term = _esc(entry.get("term"), "sans")
            defn = _esc(entry.get("definition") or "", "serif")
            src = entry.get("source")
            page = entry.get("page")
            cite = ""
            if src and page not in (None, "", 0):
                cite = f" <font color='#55605b'>({_esc(src, 'sans')}, {_fmt_page_label(page)})</font>"
            elif src:
                cite = f" <font color='#55605b'>({_esc(src, 'sans')})</font>"
            text = f"<b>{term}</b> — {defn}{cite}" if defn else f"<b>{term}</b>{cite}"
            story.append(Paragraph(text, styles["glossary_entry"]))

    index_terms = [t for t in (book_plan.get("index_terms") or []) if isinstance(t, dict) and t.get("term")]
    if index_terms:
        story.append(PageBreak())
        story.append(
            _toc_heading(
                "Index",
                styles["front_heading"],
                level=0,
                key="back_index",
                outline_title="Index",
            )
        )
        story.append(HRFlowable(width="100%", thickness=0.6, color=_COL_RULE, spaceBefore=0, spaceAfter=8))
        sorted_terms = sorted(index_terms, key=lambda item: str(item.get("term", "")).casefold())
        index_flowables: list[Any] = []
        for item in sorted_terms:
            term = _esc(item.get("term"), "sans")
            chapters = item.get("chapters") or []
            if isinstance(chapters, (list, tuple, set)):
                ch_str = ", ".join(_esc(c, "sans") for c in chapters if c not in (None, ""))
            else:
                ch_str = _esc(chapters, "sans")
            line = f"<b>{term}</b> — Ch. {ch_str}" if ch_str else f"<b>{term}</b>"
            index_flowables.append(Paragraph(line, styles["index_entry"]))
        story.append(BalancedColumns(index_flowables, nCols=2, innerPadding=12))

    return story


def render_curriculum_pdf(book_plan: dict[str, Any]) -> bytes:
    """Render an authored curriculum book_plan dictionary into a typeset A5 PDF byte string."""
    plan = book_plan if isinstance(book_plan, dict) else {}
    styles = _make_styles()
    book_title = _plain_outline(plan.get("title") or "Canonical Curriculum")

    buf = io.BytesIO()
    doc = _CurriculumDocTemplate(
        buf,
        book_title=book_title,
        title=book_title,
        author="Canonicalization",
        leftMargin=_MARGIN_X,
        rightMargin=_MARGIN_X,
        topMargin=_MARGIN_TOP,
        bottomMargin=_MARGIN_BOTTOM,
    )

    story: list[Any] = []
    if plan.get("digest"):
        from reportlab.platypus import KeepTogether
        story.extend([NextPageTemplate("Body"), Paragraph("BOOK SUMMARY", styles["kicker"]),
                      Paragraph(_esc(book_title, "serif"), styles["front_heading"])])
        for ch in plan["chapters"]:
            label = f"{ch['chapter_no']}. {ch['title']}"
            block = [_toc_heading(_esc(label, "serif"), styles["section_heading"],
                                  level=0, key=f"summary_{ch['chapter_no']}", outline_title=label)]
            if len(plan["sources"]) > 1:
                block.append(Paragraph(_esc(ch["subtitle"], "sans"), styles["section_source"]))
            block.extend(Paragraph(_esc(p, "serif"), styles["body"]) for p in ch["paragraphs"])
            story.append(KeepTogether(block))
        doc.build(story)
        return buf.getvalue()
    story.extend(_build_cover(plan, styles))
    story.extend(_build_toc(styles))
    story.extend(_build_introduction(plan, styles))
    story.extend(_build_book_digests(plan, styles))
    story.extend(_build_chapters(plan, styles))
    if not plan.get("compact"):
        story.extend(_build_back_matter(plan, styles))

    doc.multiBuild(story)
    return buf.getvalue()


class _StudyDocument(_CurriculumDocTemplate):
    """Unnumbered reading copy with topic links instead of page references."""

    def _draw_cover_chrome(self, canvas, _doc):
        canvas.setFillColor(_COL_FOREST)
        canvas.rect(0, 0, _PAGE_W, _PAGE_H, fill=1, stroke=0)
        canvas.setStrokeColor(colors.HexColor("#527d71"))
        canvas.line(_MARGIN_X, _PAGE_H - 40, _PAGE_W - _MARGIN_X, _PAGE_H - 40)
        for r in (28, 55, 82, 109):
            canvas.circle(_PAGE_W / 2, 164, r, fill=0, stroke=1)
        canvas.setFillColor(colors.HexColor("#edbd80"))
        for x, y in ((0, 0), (28, 0), (33, 44), (0, 82), (-109, 0)):
            canvas.circle(_PAGE_W / 2 + x, 164 + y, 4, fill=1, stroke=0)

    def _draw_body_chrome(self, canvas, _doc):
        canvas.setStrokeColor(_COL_RULE)
        canvas.line(_MARGIN_X, _PAGE_H - 34, _PAGE_W - _MARGIN_X, _PAGE_H - 34)


def render_study_pdf(title, chapters, *, summary=False):
    """Render the same clean headings and paragraphs used by the Markdown download."""
    buf = io.BytesIO()
    fonts = _get_fonts()
    doc = _StudyDocument(buf, book_title=title, title=title, author="",
                         leftMargin=_MARGIN_X, rightMargin=_MARGIN_X,
                         topMargin=_MARGIN_TOP, bottomMargin=_MARGIN_BOTTOM)
    body = ParagraphStyle("reading", fontName=fonts["serif"], fontSize=12, leading=17.5,
                          spaceAfter=9, textColor=_COL_INK, allowWidows=0, allowOrphans=0)
    heading = ParagraphStyle("topic", fontName=fonts["serif"], fontSize=19, leading=23,
                             spaceBefore=12, spaceAfter=7, textColor=_COL_FOREST, keepWithNext=True)
    front = ParagraphStyle("title", parent=heading, fontSize=26, leading=32, spaceAfter=19)
    entry = ParagraphStyle("link", parent=body, textColor=_COL_FOREST_MID, spaceAfter=5)
    story = []
    if summary or len(chapters) < 3:
        doc.pageTemplates = doc.pageTemplates[1:]
        story.append(Paragraph(_esc(title), front))
    else:
        cover = ParagraphStyle("cover", parent=front, fontSize=31, leading=37,
                               textColor=_COL_CREAM_BG, keepWithNext=False)
        story.extend([NextPageTemplate("Body"), Spacer(1, 32),
                      Paragraph(_esc(title), cover), PageBreak(), Paragraph("Contents", front)])
        for i, chapter in enumerate(chapters):
            text = _esc(chapter["title"])
            story.append(Paragraph(f'<link href="#topic{i}">{text}</link>', entry))
        story.append(PageBreak())
    for i, chapter in enumerate(chapters):
        name = chapter["title"]
        story.append(_toc_heading(_esc(name), heading, 0, f"topic{i}", outline_title=name))
        story.extend(Paragraph(_esc(p), body) for p in chapter["paragraphs"])
    doc.build(story)
    return buf.getvalue()
