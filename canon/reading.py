"""Reflow lecture slides and retrieve concise, attributable reading units locally."""

from collections import Counter, defaultdict
from itertools import groupby
from math import ceil
import re

from sklearn.feature_extraction.text import TfidfVectorizer

from .canonical import VISUAL

BULLET = re.compile(r"^[•●▪◦\uf0b7\uf095–]|^\d+[.)]\s")
IMPORTANT = re.compile(
    r"\b(?:defined|means|requires?|must|unless|however|except|limitation|optimal|guarantee|example|algorithm|cost|complexity)\b|[=≤≥]",
    re.I,
)


def _name(text):
    name = text.strip(" :").replace("∗", "*")
    if name.isupper():
        name = name.capitalize()
    return name


def _key(name):
    return re.sub(r"[^\w*]+", " ", name.casefold()).strip()


def reflow(blocks):
    """Reconstruct each page before grouping. Never mutate stored originals."""
    for _, document in groupby(blocks, key=lambda b: b["source_id"]):
        pages = [list(p) for _, p in groupby(document, key=lambda b: b["page_no"])]
        if len(pages) < 3:
            continue
        tops = []
        for page in pages:
            top = next((b for b in page if b["category"] not in VISUAL and b["normalized"]), None)
            tops.append(
                top
                if top
                and top["y0"] is not None
                and top["y0"] < 65
                and 0 < len(top["normalized"]) <= 96
                and top["y1"] - top["y0"] >= 15
                else None
            )
        # Large type across the entire page is common in a deck. A large font
        # on an ordinary book page is insufficient evidence for changing layout.
        sizes = [
            b["y1"] - b["y0"]
            for p in pages
            for b in p
            if b["y0"] is not None and b["category"] not in VISUAL and b["normalized"]
        ]
        if (
            not sizes
            or sum(s > 15 for s in sizes) < len(sizes) * 0.55
            or sum(bool(t) for t in tops) < len(pages) * 0.6
        ):
            continue
        variants = {}
        template = Counter()
        for page in pages:
            for b in page:
                if (
                    b["category"] == "figure"
                    and b["x0"] <= 20
                    and b["y0"] <= 10
                    and b["x1"] > 440
                    and b["y1"] > 350
                ):
                    template[tuple(round(b[k]) for k in ("x0", "y0", "x1", "y1"))] += 1
        for page_index, (page, top) in enumerate(zip(pages, tops)):
            fallback = next((b for b in page if b["category"] not in VISUAL and b["normalized"]), None)
            if fallback and _name(fallback["normalized"]).casefold() in {
                "agenda",
                "objectives",
                "contents",
                "outline",
            }:
                nearby = next((t for t in tops[page_index + 1 :] if t), None) or next(
                    (t for t in reversed(tops[:page_index]) if t), None
                )
                if nearby:
                    for b in page:
                        b.update(
                            heading=_name(nearby["normalized"]),
                            section="",
                            omit="Slide agenda. See the generated contents.",
                        )
                    continue
            if not top:
                continue
            title = _name(top["normalized"])
            title = variants.setdefault(_key(title), title)
            section = ""
            previous = None
            for b in page:
                b["heading"], b["section"] = title, section
                b["slide"] = True
                kind, text = b["category"], b["normalized"]
                if b is top:
                    b["category"] = "heading"
                    continue
                if kind in VISUAL or kind in {"table", "failed"}:
                    if (
                        kind == "figure"
                        and template[tuple(round(b[k]) for k in ("x0", "y0", "x1", "y1"))] >= 3
                        and len(page) > 2
                    ):
                        b["omit"] = "Repeated full-slide background. Original retained for review."
                    previous = None
                    continue
                if (
                    text.endswith(":")
                    and len(text) < 85
                    and not BULLET.match(text)
                    and b["y0"] < 105
                    and not section
                ):
                    section = _name(text)
                    b.update(section=section, category="heading")
                    continue
                # Bullets and typographic dashes do not warrant a bitmap for every line.
                text = re.sub(r"^[•●▪◦\uf0b7\uf095–]\s*", "", text).replace("∗", "*")
                if kind in ("equation", "code") and b["picture"] and len(text.split()) < 9:
                    previous = None
                    continue
                if kind == "facsimile" and re.search(r"[∑∫√∇∞≈±≤≥→∂∏ϵ]", text):
                    previous = None
                    continue
                b.update(category="paragraph", normalized=text, picture=None)
                if (
                    previous
                    and not BULLET.match(b["original"])
                    and not previous["normalized"].endswith((".", "?", "!", ":"))
                    and b["y0"] >= previous["y0"]
                    and b["y0"] - previous["y1"] < max(14, .88 * (b["y1"] - b["y0"]))
                ):
                    previous["normalized"] += " " + text
                    previous["y1"] = b["y1"]
                    b["join_to"] = previous["id"]
                else:
                    previous = b


def _rank(items, query):
    """Section-conditioned sparse retrieval. Keep whole passages in source order."""
    if len(items) < 2:
        return items
    texts = [b["normalized"] for b in items]
    if not any(re.search(r"\w\w", t) for t in texts):
        return items
    matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([query, *texts])
    relevance = (matrix[1:] @ matrix[0].T).toarray().ravel()

    def score(i):
        return (
            float(relevance[i])
            + 0.22 * bool(IMPORTANT.search(texts[i]))
            + 0.12 / (1 + i)
            + 0.12 * min(1, len(texts[i].split()) / 12)
        )

    return [items[i] for i in sorted(range(len(items)), key=score, reverse=True)]


def condense(chapters):
    """Use a soft word budget. Preserve qualifications, source diversity and key visuals."""
    for c in chapters:
        pools = defaultdict(list)
        for b in c["items"]:
            pools[b["source_id"], b["section"]].append(b)
        for (_, section), items in pools.items():
            prose = [b for b in items if b["category"] == "paragraph"]
            figures = [b for b in items if b["category"] in ("figure", "diagram")]
            budget = ceil(sum(len(b["normalized"].split()) for b in prose) / 3)
            ranked = _rank(prose, c["name"] + " " + section)
            keep = set()
            for b in ranked:
                if b["disposition"] == "conflicting" or re.match(
                    r"^(?:prerequisites?:|\d+[.)]\s*)", b["normalized"], re.I
                ):
                    keep.add(b["id"])
            spent = sum(len(b["normalized"].split()) for b in ranked if b["id"] in keep)
            for b in ranked:
                if b["id"] in keep:
                    continue
                if spent < budget or not keep or len(prose) <= 3:
                    keep.add(b["id"])
                    spent += len(b["normalized"].split())
                else:
                    b.update(
                        disposition="abridged",
                        retained=None,
                        reason="Lower-ranked passage in the concise edition",
                    )
            # Sequential animation frames are common on lecture slides.
            # Keep the last frame of each run unless an image has a caption.
            if not any(b["category"] == "caption" for b in items):
                for a, b in zip(figures, figures[1:]):
                    if (
                        a.get("slide")
                        and b["page_no"] == a["page_no"] + 1
                        and len(items) > 2
                        and not any(x["page_no"] == a["page_no"] for x in prose)
                    ):
                        a.update(
                            disposition="abridged",
                            retained=None,
                            reason="Earlier illustration in this slide sequence",
                        )
        c["items"] = [b for b in c["items"] if b["retained"]]
        missing = {b["id"] for b in c["blocks"] if b["disposition"] == "abridged"}
        for b in c["blocks"]:
            if b["retained"] in missing:
                b.update(
                    disposition="abridged",
                    retained=None,
                    reason="Linked passage omitted in the concise edition",
                )
