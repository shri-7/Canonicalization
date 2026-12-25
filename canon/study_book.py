"""Length-controlled reading editions. Fit only on the selected source passages."""

from collections import defaultdict
from itertools import groupby
from dataclasses import dataclass
from io import BytesIO
from math import ceil
import re
import unicodedata
from time import perf_counter

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from . import documents, guide, guide_books, guide_pdf, latex_book

RATIOS = {"third": 1 / 3, "research": 0.40, "half": 0.50}
SIGNAL = re.compile(
    r"\b(?:example|because|means|unless|evidence|practice|experiment|research|requires?|however|instead|although|defined|therefore|if|when|result|demonstrates?)\b",
    re.I,
)
DEPENDENT = re.compile(
    r"^(?:It|This|That|He|She|They|These|Those|Such|However|Instead|But|Yet|Therefore|For example)\b"
)


def source_text(value):
    """Only undo typographic substitutions and line wrapping from PDF extraction."""
    value = unicodedata.normalize("NFKC", value).replace("\u00ad", "").replace("∗", "*")
    value = re.sub(r"(?<=[a-z])-\s+(?=\w)", "-", value)
    return re.sub(r"\s+([.,)])", r"\1", " ".join(value.split()))


def source_index(chapters):
    """Rebuild each joined block from its raw lines, scoped to one book and page."""
    lines = defaultdict(list)
    for c in chapters:
        for b in c["blocks"]:
            key = b["source_id"], b["page_no"], b.get("join_to", b["id"])
            lines[key].append((b["ordinal"], b["original"]))
    return {key: source_text(" ".join(t for _, t in sorted(parts))) for key, parts in lines.items()}


def supported(p, index):
    b = p.block
    raw = index.get((b["source_id"], b["page_no"], b["id"]), "")
    body = source_text(p.body)
    # Require a complete sentence boundary, so a truncated number or a dropped
    # qualifier in the middle of a sentence cannot pass as a shorter quotation.
    start = raw.find(body)
    if not body or start < 0:
        return False
    end = start + len(body)
    if end < len(raw) and (
        not raw[end].isspace() or not body.rstrip("”’)").endswith((".", "!", "?"))
    ):
        return False
    prefix = raw[:start].rstrip()
    return not prefix.strip("•●▪◦\uf0b7\uf095– ") or prefix.endswith((".", "!", "?"))


@dataclass
class Passage:
    body: str
    block: dict
    score: float = 0

    @property
    def words(self):
        return len(self.body.split())


def bounds(count, mode):
    low = max(1, ceil(count / 3))
    high = max(low, count // 2)
    return low, max(low, min(high, round(count * RATIOS[mode]))), high


def prepare(blocks):
    guide_books.prepare(blocks)
    for _, chapter in groupby(blocks, key=lambda b: (b["source_id"], b["heading"])):
        section = ""
        for b in chapter:
            if not b.get("article") or b.get("join_to"):
                continue
            title = b["normalized"].strip()
            words = title.split()
            if (
                2 <= len(words) <= 10
                and title[0].isupper()
                and not title.isupper()
                and not re.search(r"\d|^Chapter\b|[.,!?:]$", title)
                and words[-1][0].isupper()
                and not title.endswith((" I", " II", " III"))
                and sum(w[0].isupper() for w in words) >= len(words) * 0.5
                and b["category"] in ("paragraph", "heading", "facsimile")
            ):
                if title.casefold() not in b["heading"].casefold():
                    section = title
                b["category"] = "heading"
            b["section"] = section
            if section.casefold() in {
                "further reading",
                "suggested reading",
                "references",
                "bibliography",
            }:
                b["omit"] = "Bibliography outside the study text"


def passages(items):
    """Keep consecutive sentences together, trim broken page edges and running titles."""
    for b in items:
        if b["category"] not in ("paragraph", "list", "code", "equation", "facsimile"):
            continue
        t = guide.text(b)
        if not t or t.isupper() and len(t) > 25:
            continue
        if b.get("article"):
            if re.search(r"^(?:Source:|References|FIGURE |TABLE )|https?://|\bdoi\b", t, re.I):
                continue
            if re.match(r"^[a-z]", t):
                t = re.sub(r"^.*?[.!?]\s+(?=[A-Z])", "", t, count=1)
            ends = list(re.finditer(r"[.!?][”’)]?(?=\s|$)", t))
            if not ends or t[0].islower():
                continue
            t = t[: ends[-1].end()]
            if len(t.split()) < 9 or re.search(r"\b(?:Figure|Table|FIGURE|TABLE)\s*\d", t):
                continue
        elif len(t.split()) < 3 and not b.get("slide"):
            continue
        chunk = []
        size = 0
        for phrase in re.split(r"(?<=[.?!])\s+(?=[A-Z])", t):
            words = len(phrase.split())
            if chunk and size + words > 120:
                yield Passage(" ".join(chunk), b)
                chunk = []
                size = 0
            chunk.append(phrase)
            size += words
        if chunk:
            yield Passage(" ".join(chunk), b)


def fit(groups, holdout=False, progress=None):
    """Predict each page from the other folds. Keep the fifth-page benchmark separate."""
    examples = [(i, p) for i, (_, _, pool, _) in enumerate(groups) for p in pool]
    if len(examples) < 2:
        return None
    labels = np.array([i for i, p in examples])
    if len(set(labels)) > 512:
        return None
    folds = np.array([p.block["page_no"] % 5 for _, p in examples])
    if not holdout:
        for _, p in examples:
            p.score = 0.24 * bool(SIGNAL.search(p.body)) + 0.15 * min(1, p.words / 40)
            p.score -= 0.2 * bool(DEPENDENT.match(p.body))
    for fold in range(1 if holdout else 5):
        test = folds == fold
        if not test.any() or test.all():
            continue
        if progress:
            progress(f"Testing chapter relevance · group {fold + 1} of 5")
        tf = TfidfVectorizer(sublinear_tf=True, stop_words="english", max_features=30000)
        try:
            matrix = tf.fit_transform(examples[i][1].body for i in np.flatnonzero(~test))
        except ValueError:
            continue
        clf = MultinomialNB(alpha=0.08, fit_prior=False).fit(matrix, labels[~test])
        rows = np.flatnonzero(test)
        features = tf.transform(examples[i][1].body for i in rows)
        scores = clf.predict_log_proba(features)
        # Short passages are ambiguous. Pool evidence from their own page only.
        context = defaultdict(list)
        for row, i in enumerate(rows):
            b = examples[i][1].block
            context[b["source_id"], b["page_no"]].append(row)
        for indices in context.values():
            scores[indices] = 0.2 * scores[indices] + 0.8 * scores[indices].mean(axis=0)
        if holdout:
            return labels[test], clf.classes_[scores.argmax(axis=1)]
        probability = np.exp(scores - scores.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        classes = {v: k for k, v in enumerate(clf.classes_)}
        for row, i in enumerate(rows):
            label, p = examples[i]
            if label in classes:
                p.score += float(probability[row, classes[label]])
    return None


def relevance(groups):
    """Favor terms shared with the chapter heading and *other* passages."""
    texts = [p.body for _, _, pool, _ in groups for p in pool]
    tf = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2),
                         max_features=40000)
    try:
        matrix = tf.fit_transform(texts)
    except ValueError:
        return
    offset = 0
    for heading, _, pool, _ in groups:
        if not pool:
            continue
        rows = matrix[offset:offset + len(pool)]
        offset += len(pool)
        total = np.asarray(rows.sum(axis=0)).ravel()
        # Cosine against the sum of the other unit vectors. Avoid an N x N matrix.
        dot = rows @ total
        squared = np.asarray(rows.multiply(rows).sum(axis=1)).ravel()
        norm = np.sqrt(np.maximum(total @ total - 2 * dot + squared, 1e-10))
        peers = np.maximum(0, (dot - squared) / norm)
        topic = (rows @ tf.transform([heading]).T).toarray().ravel()
        for i, p in enumerate(pool):
            p.score += float(1.6 * peers[i] + topic[i])


def collect(chapters):
    groups = defaultdict(list)
    for c in chapters:
        for b in c["items"]:
            groups[b["source_id"], c["chapter"]].append(b)
    result = []
    for items in groups.values():
        items.sort(key=lambda b: (b["page_no"], b["ordinal"]))
        first = items[0]
        title = (
            guide_books.label({"name": first["heading"]}) if first.get("article") else first["heading"]
        )
        title = title or first["title"]
        pool = list(passages(items))
        panels = list(guide.visuals(items)) if first.get("slide") or not pool else []
        panels = [panel for panel in panels if all(b.get("picture") for b in panel)]
        if not pool and not panels:
            pool = [Passage(guide.text(b), b) for b in items if guide.text(b)][:1]
        if pool or panels:
            result.append((title, first, pool, panels))
    result.sort(key=lambda row: (row[1]["title"].casefold(), row[1]["source_id"], row[1]["page_no"]))
    return result


def ranked(pool):
    """Spread the first selections across pages and keep conflicting statements together."""
    seen = set()
    for p in sorted(pool, key=lambda p: -p.score):
        if p.block["page_no"] not in seen:
            p.score += 0.45
            seen.add(p.block["page_no"])
        if p.block["disposition"] == "conflicting":
            p.score += 10
    return sorted(range(len(pool)), key=lambda i: -pool[i].score)


def related_topics(groups):
    if len({first["source_id"] for _, first, _, _ in groups}) < 2 or len(groups) > 512:
        return {}
    try:
        tf = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.65, ngram_range=(1, 2))
        x = tf.fit_transform(" ".join(p.body for p in pool) for _, _, pool, _ in groups)
    except ValueError:
        return {}
    sims = (x @ x.T).toarray()
    links = {}
    for i, (_, first, _, _) in enumerate(groups):
        for j in np.argsort(-sims[i]):
            if sims[i, j] < 0.08:
                break
            if groups[j][1]["source_id"] != first["source_id"]:
                links[i] = (int(j) + 1, groups[j][0])
                break
    return links


def arrange(title, groups, orders, links, fraction):
    plan = [guide.Page(title)]
    plan[0].add("note", "Selected passages in chapter order. Page markers refer to the original PDFs.")
    plan[0].add("sub", "Contents")
    last_source = None
    for index, ((heading, first, pool, panels), order) in enumerate(zip(groups, orders)):
        name = re.sub(r" \(\d+\)$", "", first["title"].replace("_", " ")).title()
        pg = guide.Page(heading)
        pg.add("note", name)
        quota = sum(p.words for p in pool) * fraction
        chosen = set()
        for j in order:
            p = pool[j]
            if quota <= 0 and chosen and p.score < 10:
                break
            if j in chosen:
                continue
            chosen.add(j)
            quota -= p.words
            # Keep an example or qualification beside the passage it depends on.
            if j and j - 1 not in chosen and DEPENDENT.match(p.body):
                prev = pool[j - 1]
                if (prev.block["section"] == p.block["section"]
                        and p.block["page_no"] - prev.block["page_no"] <= 1
                        and prev.words <= quota):
                    chosen.add(j - 1)
                    quota -= prev.words
        cap = max(1, round(len(panels) * fraction)) if panels else 0
        picked = [panels[j] for j in np.linspace(0, len(panels) - 1, cap, dtype=int)] if cap else []
        content = [(pool[j].block["page_no"], pool[j].block["ordinal"], pool[j]) for j in sorted(chosen)]
        content.extend((panel[0]["page_no"], panel[0]["ordinal"], panel) for panel in picked)
        section = ""
        for no, _, unit in sorted(content, key=lambda row: row[:2]):
            b = unit.block if isinstance(unit, Passage) else unit[0]
            if (
                b["section"]
                and b["section"] != section
                and b["section"].casefold() != heading.casefold()
            ):
                section = b["section"]
                pg.add("sub", section)
            if isinstance(unit, Passage):
                pg.add("excerpt", (unit.body, no), b)
            else:
                pg.add("figure", (unit, f"{section or heading}   /   p. {no}"), *unit)
        if pg.evidence:
            if first["source_id"] != last_source:
                plan[0].add("source", name)
                last_source = first["source_id"]
            plan[0].add("entry", (len(plan), heading))
            if index in links:
                pg.add("related", links[index])
            plan.append(pg)
    return plan


def _printed(value):
    # PDFium emits discretionary hyphens as control characters. Preserve digits,
    # signs, punctuation and case while tolerating font ligatures and wrapping.
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"p\.\s*(\d+)(?=\s|$)", r"p.\1|", value)
    value = re.sub(r"[\s\x02\u00ad]+", "", value).translate(str.maketrans("’‘“”", "''\"\""))
    return re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", "", value)


def check_pdf(data, plan, progress):
    """Inspect visible ink and compare ordered excerpts including their page markers."""
    pages = []
    with documents._RENDER:
        pdf = documents.pdfium.PdfDocument(data)
        count = len(pdf)
    try:
        for i in range(count):
            if i % 15 == 0:
                progress(f"Checking PDF pages · {i} of {count}")
            with documents._RENDER:
                page = pdf[i]
                try:
                    text = page.get_textpage()
                    try:
                        body = text.get_text_bounded()
                        branded = body.startswith("KNOWLEDGE CANON")
                        margin = page.get_height() * .072 if branded else 0
                        if branded:
                            body = text.get_text_bounded(bottom=margin, top=page.get_height()-margin)
                    finally:
                        text.close()
                    bitmap = page.render(scale=1.5, grayscale=True, crop=(0, margin, 0, margin))
                    try:
                        if bitmap.to_pil().getextrema()[0] >= 245:
                            raise ValueError(f"Empty PDF page {i + 1}")
                    finally:
                        bitmap.close()
                finally:
                    page.close()
            pages.append(_printed(body))
    finally:
        with documents._RENDER:
            pdf.close()
    progress(f"Checking PDF pages · {count} of {count}")
    printed = "".join(pages)
    cursor = checked = missing = 0
    for pg in plan:
        for kind, value in pg.elements:
            if kind != "excerpt":
                continue
            body, no = value
            expected = _printed(f"{body} p. {no}")
            pos = printed.find(expected, cursor)
            checked += 1
            if pos < 0:
                missing += 1
            else:
                cursor = pos + len(expected)
    return checked, missing


def publish(chapters, title, count, mode, progress, timings, review=None):
    low, target, high = bounds(count, mode)
    progress("Collecting chapter passages")
    start = perf_counter()
    groups = collect(chapters)
    if not groups:
        raise ValueError("No readable chapters")
    progress("Checking passages against source pages")
    index = source_index(chapters)
    rejected = 0
    for _, _, pool, panels in groups:
        before = len(pool)
        pool[:] = [p for p in pool if supported(p, index)]
        rejected += before - len(pool)
        if not pool and not panels:
            raise ValueError("No verified content for a chapter")
    progress("Scoring relevance to each chapter")
    relevance(groups)
    fit(groups, progress=progress)
    progress("Linking related chapters and selecting passages")
    links = related_topics(groups)
    orders = [ranked(pool) for _, _, pool, _ in groups]
    timings["Passage ranking and training"] = documents.elapsed(start)
    # Calibrate against the actual rendered pages. Never repeat passages to fill a quota.
    total = sum(p.words for _, _, pool, _ in groups for p in pool) + sum(len(g[3]) * 92 for g in groups)
    fraction = min(1, target * 325 / max(total, 1))
    left, right = 0.0, 1.0
    best = None
    use_tex = True
    for turn in range(7):
        progress(f"Fitting the book to {target} pages · pass {turn + 1}")
        plan = arrange(title, groups, orders, links, fraction)
        data = (
            latex_book.compile_layout(lambda path: guide_pdf.tex(plan, path, study=True))
            if use_tex
            else None
        )
        use_tex = data is not None
        if not use_tex:
            data = guide_pdf.local(plan, study=True)
        actual = len(PdfReader(BytesIO(data)).pages)
        distance = (not low <= actual <= high, abs(actual - target))
        if best is None or distance < best[0]:
            best = (distance, plan, data, use_tex, actual)
        if (not distance[0] and distance[1] <= target * 0.005) or (actual < target and fraction >= 1):
            break
        if actual < target:
            left = fraction
        else:
            right = fraction
        proposed = fraction * target / max(actual, 1)
        if proposed >= 1 and right == 1 and actual < target:
            fraction = 1.0
        elif left < proposed < right:
            fraction = proposed
        else:
            fraction = (left + right) / 2
        if right - left < 0.001:
            break
    _, plan, data, use_tex, actual = best
    start = perf_counter()
    checked, missing = check_pdf(data, plan, progress)
    timings["PDF verification"] = documents.elapsed(start)
    if review is not None:
        review.update(checked=checked, missing=missing, rejected=rejected)
    used = {key for pg in plan for key in pg.evidence}
    for c in chapters:
        for b in c["blocks"]:
            if b["retained"] is not None and b["retained"] not in used:
                b.update(disposition="abridged", retained=None, reason="Outside this reading length")
            elif b["id"] in used:
                b["reason"] += ". Selected for study, possibly excerpted."
    return data, use_tex, actual
