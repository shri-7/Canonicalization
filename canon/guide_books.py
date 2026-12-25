"""Reconstruct bookmarked prose and retrieve chapter evidence across selected books."""

from collections import defaultdict
from itertools import groupby
from math import ceil
import networkx as nx
import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer

from .guide import Page
from .documents import NUMBERED_CHAPTER


def prepare(blocks):
    """Restore lines of body type accidentally classified as headings. Keep ledger links."""
    for _, book in groupby(blocks, key=lambda b: b["source_id"]):
        book = list(book)
        titles = {b["heading"] for b in book if NUMBERED_CHAPTER.match(b["heading"])}
        if len(titles) < 3 or any(b.get("slide") for b in book):
            continue
        for _, rows in groupby(book, key=lambda b: b["page_no"]):
            previous = None
            for b in rows:
                if b["heading"] not in titles:
                    if b["category"] != "failed":
                        b["omit"] = "Outside numbered chapters of the book"
                    continue
                b.update(article=True, section="")
                if b["category"] not in {"paragraph", "facsimile", "heading", "list"}:
                    continue
                t = unicodedata.normalize("NFKC", b["normalized"]).replace("\u00ad", "")
                t = re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "-", t)
                if (
                    not t
                    or t.isupper()
                    or (b["category"] == "heading" and len(t.split()) < 5 and not t.endswith("."))
                ):
                    previous = None
                    continue
                b.update(category="paragraph", normalized=t, picture=None)
                if (
                    previous
                    and not re.search(r"[.!?:][”’]?(?:\s*\d+)?$", previous["normalized"])
                    and b["y0"] is not None
                    and previous["y1"] is not None
                    and -3 <= b["y0"] - previous["y1"] < 12
                ):
                    sep = "" if previous["normalized"].endswith("-") else " "
                    previous["normalized"] = previous["normalized"] + sep + t
                    previous["y1"] = b["y1"]
                    b["join_to"] = previous["id"]
                else:
                    previous = b


def candidates(c):
    for b in c["items"]:
        if b["category"] != "paragraph" or b["disposition"] == "conflicting":
            continue
        for t in re.split(r"(?<=[.!?])\s*(?:\d{1,2}\s+|\s+)(?=[A-Z])", b["normalized"]):
            t = re.sub(r"(?<=\.)\s*\d{1,2}$", "", t.strip())
            if (
                12 <= len(t.split()) <= 44
                and re.match(r"^[A-Z]", t)
                and t.endswith(".")
                and not re.search(
                    r"\b(?:I|me|my|he|she|his|her|we|our|figure|chapter|page|table|fig\s*ure|step\s+\d)\b|"
                    r"^[A-Z]{3,} |^(?:It|This|That|These|Those|They|But|So|Then|Such|Here|However|There|And|Instead,|In fact,|For instance|A review of|For example|Incidentally|The girls|The boys)\b|"
                    r'[†‡“”"\[\]{}]|\.{2}|http|(?<!\w)\d{1,2} [A-Z]',
                    t,
                )
                and t.count("(") == t.count(")")
            ):
                yield t, b


def label(c):
    name = NUMBERED_CHAPTER.sub("", c["name"])
    return name[:1].upper() + name[1:]


def plan(chapters):
    """Prefer shared concepts, keep numbered series intact, and allocate space per source."""
    pools = [list(candidates(c)) for c in chapters]
    titles = [label(c) for c in chapters]
    texts = [" ".join(t for t, b in pool) for pool in pools]
    tf = TfidfVectorizer(
        stop_words="english", strip_accents="unicode", token_pattern=r"\b[a-zA-Z]{3,}\b"
    )
    try:
        matrix = tf.fit_transform(texts)
    except ValueError:
        from .guide import topic

        return [topic(c) for c in chapters]
    related = (matrix @ matrix.T).toarray()
    by_book = defaultdict(list)
    for i, c in enumerate(chapters):
        if pools[i]:
            by_book[c["items"][0]["source_id"]].append(i)
    selected = []
    for book, indices in by_book.items():
        others = [i for k, v in by_book.items() if k != book for i in v]

        def priority(i):
            cross = sorted((related[i, j] for j in others), reverse=True)
            return sum(cross[:4]) + 0.15 * min(len(pools[i]), 60) / 60

        keep = (
            set(sorted(indices, key=priority, reverse=True)[: ceil(0.8 * len(indices))])
            if len(by_book) > 1
            else set(indices)
        )
        # Keep introductions to named series. Short books fit in the topic budget intact.
        if len(indices) <= 8:
            keep.update(indices)
        sequence = sorted(indices, key=lambda i: pools[i][0][1]["page_no"])
        numbered = [k for k, i in enumerate(sequence) if re.match(r"^\w+\s+\d+\s*[:.—-]", titles[i])]
        if len(numbered) >= 3:
            keep.update(sequence[: numbered[-1] + 1])

        selected.extend(sorted(keep, key=lambda i: pools[i][0][1]["page_no"]))
    # Pair chapters globally rather than reusing a single passage as support everywhere.
    links = nx.Graph()
    for k, i in enumerate(selected):
        for j in selected[k + 1 :]:
            if pools[i][0][1]["source_id"] != pools[j][0][1]["source_id"] and related[i, j] > 0.08:
                links.add_edge(i, j, weight=round(related[i, j] * 10000))
    pairs = {}
    for i, j in nx.max_weight_matching(links):
        pairs[i] = j
        pairs[j] = i
    pages = []
    done = set()
    for i in selected:
        if i in done:
            continue
        pair = [i]
        if i in pairs:
            pair.append(pairs[i])
        done.update(pair)
        pg = Page(titles[i])
        prompts = []
        for position, j in enumerate(pair):
            pool = pools[j]
            sentences = tf.transform([t for t, b in pool])
            query = matrix[j] + 0.12 * tf.transform([titles[j]])
            if len(pair) > 1:
                query = query + 0.25 * matrix[pair[1 - position]]
            scores = (sentences @ query.T).toarray().ravel()

            def quality(k):
                t = pool[k][0]
                return (
                    scores[k]
                    + 0.08
                    * bool(
                        re.search(
                            r"\b(?:helps?|because|means|important|instead|better|more likely|improve|leads? to|practice|effective|can|should|requires?|when|depends?)\b",
                            t,
                            re.I,
                        )
                    )
                    - 0.12
                    * bool(
                        re.search(
                            r"\b(?:for example|incidentally|for instance|they|these|those|this|that’s|they’re)\b",
                            t,
                            re.I,
                        )
                    )
                    - 0.15 * bool(re.search(r"\b[A-Z][a-z]{3,}\b", t[1:]))
                    - 0.2
                    * bool(
                        re.search(
                            r"\b(?:study of|Fig|Figure|mentioned|earlier|above|below|review of|shown in)\b",
                            t,
                        )
                    )
                )

            ranked = sorted(range(len(pool)), key=quality, reverse=True)
            first = pool[0][1]
            if position:
                pg.add("sub", titles[j])
            title = re.sub(r" \(\d+\)$", "", first["title"].replace("_", " ")).title()
            pg.add(
                "note",
                title
                + "   /   pp. "
                + str(min(b["page_no"] for b in chapters[j]["items"]))
                + "–"
                + str(max(b["page_no"] for b in chapters[j]["items"])),
            )
            chosen = []
            for k in ranked:
                t, b = pool[k]
                if any(pool[m][1]["page_no"] == b["page_no"] for m in chosen):
                    continue
                if chosen and (sentences[chosen] @ sentences[k].T).max() > 0.58:
                    continue
                chosen.append(k)
                if len(chosen) == (4 if len(pair) == 2 else 6):
                    break
            for k in chosen[1:] + chosen[:1]:
                t, b = pool[k]
                if len(t.split()) > 30:
                    continue
                terms = [
                    term
                    for term in tf.inverse_transform(sentences[k])[0]
                    if len(term) > 4
                    and t.lower().count(term) == 1
                    and term
                    not in (
                        "their",
                        "these",
                        "those",
                        "about",
                        "there",
                        "might",
                        "because",
                        "should",
                        "would",
                    )
                ]
                if terms:
                    key = max(terms, key=lambda term: query[0, tf.vocabulary_[term]])
                    prompt = re.sub(r"\b" + re.escape(key) + r"\b", "________", t, flags=re.I)
                    if prompt != t:
                        prompts.append((prompt, b))
                        break
            for n, k in enumerate(chosen):
                t, b = pool[k]
                if n == 1 and len(pair) == 1:
                    pg.add("sub", "Supporting passages")
                pg.add("focus" if not n else "body", t + f"  (p. {b['page_no']})", b)
        if prompts:
            pg.add("sub", "Recall the missing term")
            for prompt, b in prompts:
                pg.add("body", prompt + f"  (p. {b['page_no']})", b)
        pages.append(pg)
    # A source with short or non-English passages may have no ranked sentences.
    represented = {b["source_id"] for pg in pages for b in pg.evidence.values()}
    for chapter in chapters:
        first = chapter["items"][0]
        if first["source_id"] not in represented:
            from .guide import topic

            pg = topic(chapter)
            if pg.evidence:
                pages.append(pg)
                represented.add(first["source_id"])
    return pages
