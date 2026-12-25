"""Compact offline typesetting. Never evaluate document text as TeX."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

SPECIAL = {
    "\\": r"\textbackslash{}",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
    **{ch: "\\" + ch for ch in "#$%&_{}"},
}
HEADER = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=20mm,headheight=15pt]{geometry}
\usepackage{graphicx,xcolor,fancyhdr,hyperref}
\definecolor{pine}{HTML}{006D69}
\definecolor{ink}{HTML}{172F44}
\hypersetup{colorlinks=true,linkcolor=pine}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily\bfseries\color{pine}KNOWLEDGE CANON}
\fancyhead[R]{\small\sffamily READING GUIDE}
\fancyfoot[R]{\sffamily\thepage}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}
\setcounter{tocdepth}{1}
\sloppy\raggedbottom
\begin{document}\color{ink}
"""


def escape(text):
    return "".join(SPECIAL.get(ch, ch) for ch in " ".join(text.split()) if ch.isprintable())


def render(title, chapters, sources, path):
    lines = [
        HEADER,
        r"{\sffamily\bfseries\LARGE " + escape(title) + r"\par}",
        r"\tableofcontents",
        r"\smallskip\textbf{Sources}\par",
    ]
    labels = {}
    for i, s in enumerate(sources, 1):
        labels[s["id"]] = str(i)
        lines.append(f"[{i}] " + escape(s["title"]) + r"\par")
    for c in chapters:
        if not c["items"]:
            continue
        lines.append(r"\section{" + escape(c["name"]) + "}")
        section = ""
        for b in c["items"]:
            if b["section"] and b["section"] != section:
                section = b["section"]
                lines.append(r"\subsection*{\color{pine}" + escape(section) + "}")
            refs = ", ".join(
                dict.fromkeys(labels[x["source_id"]] + " p. " + str(x["page_no"]) for x in b["support"])
            )
            mark = r" {\footnotesize\color{pine}[" + refs + r"]}\par"
            if b.get("picture"):
                name = "image-" + str(int(b["id"])) + ".png"
                (path / name).write_bytes(b["picture"])
                height = {"scan": ".62", "equation": ".032", "facsimile": ".035", "code": ".04"}.get(
                    b["category"], ".21"
                )
                lines.append(
                    r"\par\noindent\begin{minipage}{\linewidth}\centering"
                    + r"\includegraphics[width=.82\linewidth,height="
                    + height
                    + r"\textheight,keepaspectratio]{"
                    + name
                    + r"}\par"
                    + mark
                    + r"\end{minipage}\par"
                )
            elif b["normalized"]:
                lines.append(escape(b["normalized"]) + mark)
    lines.append(r"\end{document}")
    return "\n".join(lines)


def compile_pdf(title, chapters, sources):
    return compile_layout(lambda path: render(title, chapters, sources, path))


def compile_layout(layout):
    exe = shutil.which("tectonic")
    if not exe:
        return None
    with TemporaryDirectory() as folder:
        path = Path(folder)
        (path / "book.tex").write_text(layout(path), encoding="utf8")
        try:
            result = subprocess.run(
                [exe, "--only-cached", "--untrusted", "book.tex"], cwd=path, capture_output=True, timeout=90
            )
            if result.returncode or b"Missing character" in result.stderr:
                return None
            return (path / "book.pdf").read_bytes()
        except (OSError, subprocess.TimeoutExpired):
            return None
