"""Two offline renderers for the same evidence-backed reading plan."""

from io import BytesIO
import re
import sys
from reportlab.lib import colors
from reportlab.platypus import (
    Frame,
    PageTemplate,
    PageBreak,
    Paragraph,
    Image,
    Table,
    TableStyle,
    CondPageBreak,
)
from reportlab.platypus.tableofcontents import TableOfContents
from . import textbook_pdf as book
from .latex_book import escape

HEADER = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=21mm,top=23mm,bottom=22mm,headheight=15pt]{geometry}
\usepackage{graphicx,xcolor,amsmath,fancyhdr,hyperref}
\definecolor{ink}{HTML}{162D43}
\definecolor{pine}{HTML}{006D69}
\definecolor{mist}{HTML}{E9F4F1}
\definecolor{slate}{HTML}{465B71}
\hypersetup{colorlinks=true,linkcolor=pine}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily\bfseries\color{pine}KNOWLEDGE CANON}
\fancyhead[R]{\small\sffamily\color{slate}RESEARCH GUIDE}
\fancyfoot[R]{\sffamily\bfseries\color{pine}\thepage}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.32}
\renewcommand{\headrulewidth}{0.3pt}
\newcommand{\sub}[1]{\par\vspace{4pt}{\large\sffamily\bfseries\color{pine}#1\par}\nopagebreak}
\newcommand{\focus}[1]{\par\medskip\begingroup\setlength{\fboxsep}{9pt}\colorbox{mist}{\parbox{\dimexpr\linewidth-18pt}{\color{ink}#1}}\endgroup\par\smallskip}
\newcommand{\note}[1]{\par\smallskip{\footnotesize\color{slate}\sffamily #1\par}}
\newcommand{\entry}[2]{\hyperref[#1]{#2}\dotfill\ \pageref{#1}\par}
\begin{document}
\color{ink}\raggedbottom\sloppy
"""


def compact(page):
    return len(page.elements) <= 3 and all(k in ("sub", "body", "focus") for k, v in page.elements)


def study_text(value):
    literal = escape(value)
    if sys.platform == "darwin":
        # Latin Modern lacks these scripts. Use only fixed, installed font names.
        for script, font in ((r"[\u0370-\u03ff]+", "Helvetica"), (r"[\u3400-\u9fff]+", "Heiti TC")):
            literal = re.sub(
                script,
                lambda m: r'{\font\studyfont="' + font + r'" at 11pt\studyfont ' + m[0] + "}",
                literal,
            )
    return literal


def tex(plan, path, study=False):
    header = HEADER
    if study:
        header = (
            header.replace("a4paper", "a5paper")
            .replace("margin=21mm,top=23mm,bottom=22mm", "margin=17mm,top=19mm,bottom=19mm")
            .replace("RESEARCH GUIDE", "STUDY EDITION")
        )
        header += r"\clubpenalty=10000\widowpenalty=10000\setlength{\emergencystretch}{2em}"
    out = [header]
    for n, pg in enumerate(plan):
        if study and n > 1:
            out.append(
                r"\par\penalty0\vskip0pt\ifdim\pagetotal>.58\textheight\newpage\else\bigskip\hrule\nobreak\bigskip\fi"
            )
        elif n and (study or (not compact(pg) and len(plan) > 2)):
            out.append(r"\clearpage")
        elif n:
            out.append(r"\bigskip")
        anchor = "g" + str(n)
        out.append(
            r"\phantomsection\label{"
            + anchor
            + r"}\pdfbookmark[1]{"
            + escape(pg.title)
            + "}{bm"
            + anchor
            + "}"
        )
        out.append(r"{\sffamily\bfseries\LARGE " + escape(pg.title) + r"\par}\nopagebreak")
        for kind, value in pg.elements:
            if kind == "entry":
                i, name = value
                out.append(r"\entry{g" + str(i) + "}{" + escape(name) + "}")
            elif kind == "related":
                i, name = value
                out.append(
                    r"\par\smallskip\entry{g" + str(i) + r"}{Compare with\quad " + escape(name) + "}"
                )
            elif kind == "source":
                out.append(r"\sub{" + escape(value) + "}")
            elif kind == "excerpt":
                passage, no = value
                out.append(
                    study_text(passage)
                    + r"~{\footnotesize\color{pine}\sffamily p.\,"
                    + str(no)
                    + r"}\par"
                )
            elif kind == "contents":
                out.append(r"\begingroup\setlength{\parskip}{3pt}")
                if len(value) > 16:
                    out.append(r"\small")
                for i, name in enumerate(value, 1):
                    out.append(r"\entry{g" + str(i) + "}{" + escape(name) + "}")
                out.append(r"\endgroup")
            elif kind == "table":
                a, b, rows = value
                out.append(
                    r"\par\begingroup\small\begin{tabular}{@{}p{.265\linewidth}p{.705\linewidth}@{}}"
                    + r"\sffamily\bfseries "
                    + escape(a)
                    + r" & \sffamily\bfseries "
                    + escape(b)
                    + r"\\\hline"
                )
                for x, y in rows:
                    out.append(r"\sffamily " + escape(x) + " & " + escape(y) + r"\\")
                out.append(r"\end{tabular}\endgroup\par")
            elif kind == "figure":
                panel, label = value
                height = sum(max(1, b["y1"] - b["y0"]) for b in panel)
                out.append(r"\par\begin{minipage}{\linewidth}\centering\setlength{\parskip}{0pt}")
                for b in panel:
                    file = f"fig-{int(b['id'])}.png"
                    (path / file).write_bytes(b["picture"])
                    fraction = 0.28 * max(1, b["y1"] - b["y0"]) / height
                    out.append(
                        r"\nointerlineskip\includegraphics[width=.87\linewidth,height="
                        + f"{fraction:.5f}"
                        + r"\textheight,keepaspectratio]{"
                        + file
                        + r"}\par"
                    )
                out.append(r"\note{" + escape(label) + r"}\end{minipage}\par")
            elif kind == "qa":
                out.append(r"\sub{" + escape(value[0]) + "}" + escape(value[1]) + r"\par")
            elif kind == "formula":
                out.append(r"\begin{center}$" + escape(value) + r"$\end{center}")
            elif kind in ("sub", "focus", "note"):
                out.append("\\" + kind + "{" + escape(value) + "}")
            else:
                out.append(escape(value) + r"\par")
        if pg.evidence and not any(k == "note" for k, v in pg.elements):
            out.append(r"\note{Source\quad " + escape(pg.refs()) + "}")
    out.append(r"\end{document}")
    return "\n".join(out)


def local(plan, study=False):
    buf = BytesIO()
    paper = (420, 595) if study else book.A4
    doc = book.Document(buf, pagesize=paper, title=plan[0].title)

    def furniture(canvas, doc):
        if not study:
            return book.furniture(canvas, doc)
        canvas.setTitle(doc.title)
        canvas.setFillColor(colors.HexColor(book.TEAL))
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(43, 563, "KNOWLEDGE CANON")
        canvas.drawRightString(377, 563, "STUDY EDITION")
        canvas.drawRightString(377, 28, str(doc.page))

    doc.addPageTemplates(
        [
            PageTemplate(
                id="guide",
                onPage=furniture,
                frames=[
                    Frame(38, 40, 344, 512) if study else Frame(book.M, 63, book.WIDTH, book.H - 136)
                ],
            )
        ]
    )
    heading = book.style("h", 22, 26, "Helvetica-Bold", spaceAfter=10, keepWithNext=True)
    sub = book.style(
        "s", 14, 17, "Helvetica-Bold", book.TEAL, spaceBefore=9, spaceAfter=6, keepWithNext=True
    )
    body = book.style("p", 11, 15, book._font(), spaceAfter=8)
    callout = book.style(
        "key",
        11,
        15,
        book._font(),
        backColor=colors.HexColor("#E9F4F1"),
        borderPadding=7,
        leftIndent=8,
        rightIndent=8,
        spaceBefore=8,
        spaceAfter=15,
    )
    cell = book.style("cell", 10, 12, book._font())
    note = book.style("note", 9, 12, color=book.MUTED, spaceAfter=9)
    story = []

    def para(s, style=body):
        return Paragraph(book.clean(s), style)

    for n, pg in enumerate(plan):
        h = para(pg.title, heading)
        if n:
            story.append(
                CondPageBreak(205)
                if study and n > 1
                else CondPageBreak(140)
                if not study and (compact(pg) or len(plan) == 2)
                else PageBreak()
            )
            h.entry = (pg.title, f"g{n}")
        story.append(h)
        for kind, value in pg.elements:
            if kind == "source":
                if not any(isinstance(x, TableOfContents) for x in story):
                    toc = TableOfContents()
                    toc.levelStyles = [book.style("toc", 10, 14, spaceBefore=5)]
                    story.append(toc)
            elif kind == "entry":
                continue
            elif kind == "related":
                story.append(para("Compare with   " + value[1], note))
            elif kind == "excerpt":
                story.append(
                    Paragraph(
                        book.clean(value[0])
                        + f' <font size="8" color="{book.TEAL}">p. {value[1]}</font>',
                        body,
                    )
                )
            elif kind == "contents":
                toc = TableOfContents()
                toc.levelStyles = [book.style("toc", 10.5, 14, spaceBefore=4)]
                toc.dotsMinLevel = 0
                story.append(toc)
            elif kind == "table":
                a, b, rows = value
                data = [[para(x, cell), para(y, cell)] for x, y in [(a, b), *rows]]
                story.append(
                    Table(
                        data,
                        [130, 330],
                        repeatRows=1,
                        spaceAfter=10,
                        style=TableStyle(
                            [
                                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9F4F1")),
                            ]
                        ),
                    )
                )
            elif kind == "figure":
                panel, label = value
                images = [Image(BytesIO(b["picture"])) for b in panel]
                scale = min(
                    (320 if study else 425) / max(i.imageWidth for i in images),
                    190 / sum(i.imageHeight for i in images),
                )
                for im in images:
                    im.drawWidth, im.drawHeight = im.imageWidth * scale, im.imageHeight * scale
                    story.append(im)
                story.append(para(label, note))
            elif kind == "qa":
                story.extend([para(value[0], sub), para(value[1])])
            else:
                story.append(
                    para(
                        value,
                        {"sub": sub, "note": note, "focus": callout, "formula": sub}.get(kind, body),
                    )
                )
        if pg.evidence and not any(k == "note" for k, v in pg.elements):
            story.append(para("Source   " + pg.refs(), note))
    doc.multiBuild(story)
    return buf.getvalue()
