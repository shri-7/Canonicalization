"""Extractive per-book summarizer using embedding LexRank + MMR + empirical cue scoring."""
import json
import re
from collections import Counter

import numpy as np

from .author import clean_book_prose
from .db import get_book_summary, save_book_summary
from .embeddings import active_model_name, embed_texts

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(\d])")
BACK_MATTER_HEADINGS = {
    "notes", "suggested reading", "acknowledgments", "acknowledgements", "index",
    "bibliography", "references", "contents", "table of contents", "copyright",
    "dedication", "about the author", "about the publisher", "glossary", "endnotes",
    "afterword", "praise", "epigraph", "credits", "wiley end user license",
    "note to the reader",
}
BACK_MATTER_PREFIXES = (
    "praise for ", "acknowledgments to ", "acknowledgements to ",
    "wiley end user license", "about the author", "about the publisher",
    "table of contents", "jeremy p. tarcher", "for trisha", "c. peanuts",
)
FRONT_BACK_CUES = re.compile(
    r"(?:Library of Congress|ALL RIGHTS RESERVED|ISBN\s+\d|Jacket design:|"
    r"Penguin Group|^\d+\.\s+[A-Z].*\(\d{4}\)|^Notes\b.*\bLearning Is Misunderstood\b)",
    re.I,
)
MECHANISM_CUES = re.compile(
    r"\b(?:because|therefore|consequently|causes?|leads?\s+to|results?\s+in|"
    r"strengthen\w*|consolidat\w*|reconsolidat\w*|retriev\w*|encod\w*|improv\w*|"
    r"impair\w*|interrupt\w*|inhibit\w*|enhanc\w*|mechanism|process|defined\s+as|"
    r"refers?\s+to|is\s+known\s+as|empirical|experiment\w*|research\w*|stud(?:y|ies)|"
    r"evidence|demonstrat\w*|found\s+that|show(?:s|ed|n)?\s+that)\b",
    re.I,
)
QUANT_CUE = re.compile(
    r"\b(?:\d+(?:\.\d+)?\s*(?:percent|%)|[12]\d{3}\b|\d+\s+(?:students|participants|subjects|"
    r"children|graders|residents|trials|sessions|days|weeks|months|years))\b",
    re.I,
)
STOP = set(
    "the a an and or but if of in on at to for with by from as is are was were be been "
    "being have has had do does did will would could should may might can this that these "
    "those it its they them their we our you your he she his her who which what when where "
    "why how not no nor so than too very also just more most much many some any such into "
    "over after before between through about against during without within".split()
)


def is_back_or_front_matter(heading, body, page_no, page_count):
    """Filter bibliographic notes, TOC, copyright, and back-of-book indexes on real books."""
    if page_count < 10:
        return False
    low_head = re.sub(r"^(?:chapter|section|part)\s+\d+\s*[·:\-]?\s*", "", heading.strip(), flags=re.I).casefold()
    low_head = re.sub(r"\s+\d{1,4}$", "", low_head).strip()
    if low_head in BACK_MATTER_HEADINGS or any(low_head.startswith(p) for p in BACK_MATTER_PREFIXES):
        return True
    if page_no <= 12 and (FRONT_BACK_CUES.search(body) or re.fullmatch(r"for\s+[A-Z][a-z]+", low_head, re.I)):
        return True
    if page_no <= 16 and len(body.split()) <= 35 and (low_head.startswith("c.") or re.search(r"peanuts|cartoon|illustration", low_head, re.I)):
        return True
    if page_no >= int(page_count * 0.84):
        years = re.findall(r"\b(?:19|20)\d\d\b", body)
        paren_years = re.findall(r"\(\s*(?:19|20)\d\d[a-z]?\s*\)", body)
        has_citation_years = len(years) >= 2 and (
            len(paren_years) >= 2
            or len(years) >= 3
            or bool(re.search(r"\b(?:pp?\.|vol\.|et al\.|doi:|https?://)", body, re.I))
        )
        has_numbered_notes = bool(re.search(r"^\d+\.\s+[A-Z]", body))
        has_dense_index = (
            bool(re.search(r"[A-Za-z][A-Za-z’'-]*,\s*\d{1,3}[–-]\d{1,3}\b", body))
            or len(re.findall(r",\s*\d{1,3}(?:[–-]\d{1,3})?[ft]?\b", body)) >= 5
        )
        if has_citation_years or has_numbered_notes or has_dense_index:
            return True
    return False


def _split_substantive_sentences(text, heading=""):
    cleaned = clean_book_prose(text, heading)
    if not cleaned:
        return []
    raw_sents = SENTENCE_SPLIT.split(cleaned)
    out = []
    for sent in raw_sents:
        s = sent.strip()
        words = s.split()
        if len(words) < 7 or len(words) > 75:
            continue
        # Skip pure dialogue fragments or rhetorical one-liners unless factual.
        if s.endswith("?") and len(words) < 14:
            continue
        if s.count('"') == 1 or s.count("“") != s.count("”"):
            # Unbalanced quote fragment from chunk split; normalize cleanly.
            s = s.replace('"', "").replace("“", "").replace("”", "")
        out.append(s)
    return out


def _lexrank_scores(vecs, damping=0.85, iters=25):
    """Compute LexRank centrality via power iteration on thresholded cosine graph."""
    n = len(vecs)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    if n == 1:
        return np.ones((1,), dtype=np.float32)
    sim = np.clip(vecs @ vecs.T, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    sim[sim < 0.12] = 0.0
    row_sums = sim.sum(axis=1, keepdims=True)
    # Handle isolated nodes with uniform transitions.
    zero_mask = (row_sums[:, 0] == 0)
    trans = np.divide(sim, np.where(row_sums > 0, row_sums, 1.0))
    if np.any(zero_mask):
        trans[zero_mask] = 1.0 / n
    scores = np.full(n, 1.0 / n, dtype=np.float32)
    for _ in range(iters):
        scores = (1.0 - damping) / n + damping * (trans.T @ scores)
    mx = float(scores.max()) if n else 1.0
    return scores / (mx or 1.0)


def _salience_boost(sentence):
    mech_hits = len(MECHANISM_CUES.findall(sentence))
    quant_hits = len(QUANT_CUE.findall(sentence))
    words = len(sentence.split())
    length_bonus = 0.15 if 12 <= words <= 38 else 0.0
    return min(0.85, 0.22 * mech_hits + 0.28 * quant_hits + length_bonus)


def _classify_role(sentence):
    if QUANT_CUE.search(sentence) or re.search(r"\b(?:experiment|study|studies|researchers|survey|students|trial)\b", sentence, re.I):
        return "evidence"
    if re.search(r"\b(?:defined\s+as|refers?\s+to|is\s+known\s+as|means|is\s+the\s+(?:act|process|ability))\b", sentence, re.I):
        return "definition"
    if MECHANISM_CUES.search(sentence):
        return "mechanism"
    return "insight"


def _mmr_select(items, vecs, scores, k, lam=0.68, dup_thresh=0.80):
    """Select top-k diverse, high-salience sentences using Maximal Marginal Relevance."""
    if not items or k <= 0:
        return []
    selected_idx = []
    candidate_idx = list(range(len(items)))
    while candidate_idx and len(selected_idx) < k:
        best_i = None
        best_val = -1e9
        for idx in candidate_idx:
            rel = float(scores[idx])
            if not selected_idx:
                mmr = rel
            else:
                max_sim = float(np.max(vecs[selected_idx] @ vecs[idx]))
                if max_sim >= dup_thresh:
                    continue
                mmr = lam * rel - (1.0 - lam) * max_sim
            if mmr > best_val:
                best_val = mmr
                best_i = idx
        if best_i is None:
            break
        selected_idx.append(best_i)
        candidate_idx.remove(best_i)
    # Preserve reading flow within section by sorting selected indices by original order.
    selected_idx.sort()
    return [items[i] for i in selected_idx]


def _extract_key_concepts(texts, limit=10):
    unigrams = Counter()
    bigrams = Counter()
    for text in texts:
        toks = [w for w in re.findall(r"[A-Za-z][a-z]{2,}", text.casefold()) if w not in STOP]
        for i, w in enumerate(toks):
            unigrams[w] += 1
            if i + 1 < len(toks):
                bigrams[f"{w} {toks[i + 1]}"] += 1
    concepts = []
    for phrase, cnt in bigrams.most_common(limit * 2):
        if cnt >= 2:
            concepts.append(phrase)
        if len(concepts) >= limit // 2:
            break
    for word, _cnt in unigrams.most_common(limit * 2):
        if not any(word in c.split() for c in concepts):
            concepts.append(word)
        if len(concepts) >= limit:
            break
    return concepts[:limit]


def summarize_source(conn, project_id, source_id, *, force=False):
    """Build and persist a faithful, citation-grounded LexRank + MMR summary for one source."""
    if not force:
        cached = get_book_summary(conn, project_id, source_id)
        if cached and cached["sections_text"].startswith("v2:"):
            return {
                "source_id": cached["source_id"],
                "title": cached["title"],
                "kind": cached["kind"],
                "uri": cached["uri"],
                "page_count": cached["page_count"],
                "executive_summary": cached["executive_summary"],
                "sections": json.loads(cached["sections_text"][3:]),
                "key_concepts": json.loads(cached["key_concepts"] or "[]"),
                "grounding_score": cached["grounding_score"],
                "word_count": cached["word_count"],
            }

    src = conn.execute(
        "SELECT * FROM sources WHERE id=? AND project_id=?", (source_id, project_id)
    ).fetchone()
    if src is None:
        return None

    rows = conn.execute(
        "SELECT id, position, page_no, heading, body FROM passages WHERE source_id=? ORDER BY position",
        (source_id,),
    ).fetchall()
    if not rows:
        return None

    substantive = [
        r for r in rows
        if not is_back_or_front_matter(r["heading"], r["body"], r["page_no"], src["page_count"])
    ]
    if not substantive:
        substantive = rows

    # Group passages into ordered sections by normalized heading.
    sections_raw = []
    for r in substantive:
        head = r["heading"].strip() or f"Page {r['page_no']}"
        if sections_raw and sections_raw[-1]["heading"].casefold() == head.casefold():
            sections_raw[-1]["rows"].append(r)
        else:
            sections_raw.append({"heading": head, "rows": [r]})

    model = active_model_name()
    all_section_items = []
    sections_out = []

    for sec in sections_raw:
        sec_sents = []
        for r in sec["rows"]:
            for sent in _split_substantive_sentences(r["body"], sec["heading"]):
                sec_sents.append({
                    "text": sent,
                    "page_no": r["page_no"],
                    "passage_id": r["id"],
                    "role": _classify_role(sent),
                })
        if not sec_sents:
            # Fallback for very short synthetic passages.
            r0 = sec["rows"][0]
            fallback = clean_book_prose(r0["body"], sec["heading"])
            if fallback:
                sec_sents.append({
                    "text": fallback,
                    "page_no": r0["page_no"],
                    "passage_id": r0["id"],
                    "role": "insight",
                })
        if not sec_sents:
            continue

        vecs = embed_texts([item["text"] for item in sec_sents], model_name=model)
        lex = _lexrank_scores(vecs)
        boosts = np.array([_salience_boost(item["text"]) for item in sec_sents], dtype=np.float32)
        total_scores = lex + boosts
        keep_k = min(len(sec_sents), 4 if len(sec_sents) >= 6 else 2)
        picked = _mmr_select(sec_sents, vecs, total_scores, k=keep_k)

        pages = [r["page_no"] for r in sec["rows"]]
        p_min, p_max = min(pages), max(pages)
        page_label = f"p. {p_min}" if p_min == p_max else f"pp. {p_min}–{p_max}"
        sections_out.append({
            "heading": sec["heading"],
            "page_label": page_label,
            "points": picked,
        })
        for idx, item in enumerate(sec_sents):
            all_section_items.append((float(total_scores[idx]), item, vecs[idx]))

    # Build Executive Summary across the whole book using top global MMR sentences.
    if all_section_items:
        g_items = [x[1] for x in all_section_items]
        g_scores = np.array([x[0] for x in all_section_items], dtype=np.float32)
        g_vecs = np.vstack([x[2] for x in all_section_items])
        exec_k = min(len(g_items), max(3, min(8, len(sections_out) + 2)))
        exec_picked = _mmr_select(g_items, g_vecs, g_scores, k=exec_k, lam=0.65, dup_thresh=0.76)
        exec_text = " ".join(
            f"{p['text'].rstrip('.')} (p. {p['page_no']})." if src["kind"] != "web"
            else f"{p['text'].rstrip('.')} (Web)."
            for p in exec_picked
        )
    else:
        exec_text = ""

    word_count = sum(len(r["body"].split()) for r in substantive)
    concepts = _extract_key_concepts([r["heading"] + " " + r["body"] for r in substantive], limit=10)

    # Wording overlap is not a factuality estimate. Include both displayed lists.
    shown = [p for section in sections_out for p in section["points"]]
    if all_section_items:
        shown.extend(exec_picked)
    bodies = {r["id"]: " ".join(r["body"].split()) for r in rows}
    exact = sum(" ".join(p["text"].split()) in bodies[p["passage_id"]] for p in shown)
    score = exact / len(shown) if shown else 0.0
    save_book_summary(
        conn,
        source_id,
        executive_summary=exec_text,
        sections_text="v2:" + json.dumps(sections_out),
        key_concepts=json.dumps(concepts),
        grounding_score=score,
        word_count=word_count,
    )
    return {
        "source_id": source_id,
        "title": src["title"],
        "kind": src["kind"],
        "uri": src["uri"],
        "page_count": src["page_count"],
        "executive_summary": exec_text,
        "sections": sections_out,
        "key_concepts": concepts,
        "grounding_score": score,
        "word_count": word_count,
    }


def ensure_project_summaries(conn, project_id, *, force=False):
    """Ensure every source in the project has a persisted summary."""
    rows = conn.execute("SELECT id FROM sources WHERE project_id=? ORDER BY id", (project_id,)).fetchall()
    return [summarize_source(conn, project_id, r["id"], force=force) for r in rows]
