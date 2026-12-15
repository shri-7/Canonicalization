"""Scientific & authorial prose generator: transforms fragmented passages into cohesive book chapters and humanized answers."""
import re
from collections import Counter

from .discourse import analyze_frames, frame_alignment, polish_grammar, weave_human_paragraph

HYPHEN_BREAK = re.compile(r"([A-Za-z]{2,})[-\ufffd]\s+([a-z]{2,})")
INLINE_REPLACEMENT_DASH = re.compile(r"(?<=[A-Za-z])\ufffd(?=[A-Za-z])")
INLINE_REF = re.compile(r"\s*\[\d+(?:,\s*\d+)*\]")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

SCIENCE_CUES = {
    "memory", "recall", "retrieval", "learning", "cognitive", "brain", "neuron", "experiment",
    "study", "studies", "evidence", "hypothesis", "theory", "mechanism", "process", "system",
    "data", "analysis", "model", "effect", "factor", "energy", "force", "cell", "gene",
    "behavior", "behaviour", "attention", "practice", "retention", "spacing", "feedback",
    "sleep", "consolidation", "reinforcement", "function", "variable", "measure", "rate",
}
TECH_CUES = {
    "algorithm", "network", "architecture", "server", "database", "query", "vector", "index",
    "protocol", "latency", "compute", "interface", "pipeline", "module", "code", "software",
    "training", "gradient", "matrix", "parameter", "token", "embedding",
}


def clean_book_prose(text, heading=""):
    """Normalize PDF artifacts into clean, readable prose without altering factual content."""
    if not text:
        return ""
    cleaned = " ".join(text.split())
    cleaned = INLINE_REPLACEMENT_DASH.sub("-", cleaned)
    cleaned = HYPHEN_BREAK.sub(r"\1\2", cleaned)
    if heading:
        # Remove repeated heading prefix only when separated by punctuation (e.g. "Heading: body").
        esc = re.escape(heading.strip())
        cleaned = re.sub(rf"^{esc}\s*(?:[:.\-–—·]+\s+|\n+)", "", cleaned, flags=re.I)
    # Strip raw textbook superscript citation brackets like [12] that break reading flow.
    cleaned = INLINE_REF.sub("", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = cleaned.strip()
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    if cleaned and cleaned[-1] not in ".!?…":
        cleaned += "."
    return cleaned


def _sentences(text):
    return [s.strip() for s in SENTENCE_SPLIT.split(text.strip()) if len(s.strip()) > 12]


def detect_domain(texts):
    """Detect conceptual register to match scientific, technical, or general academic tone."""
    words = Counter(re.findall(r"[a-z]{3,}", " ".join(texts).casefold()))
    sci_score = sum(words[w] for w in SCIENCE_CUES)
    tech_score = sum(words[w] for w in TECH_CUES)
    if tech_score > sci_score and tech_score >= 3:
        return "technical"
    if sci_score >= 2:
        return "scientific"
    return "academic"


def _cite_label(ref):
    if ref.get("kind") == "web":
        return f"{ref['title']}, Web"
    return f"{ref['title']}, p. {ref['page_no']}"


def _dedupe_sentences(items):
    seen = set()
    out = []
    for text, ref in items:
        norm = re.sub(r"\W+", " ", text.casefold()).strip()
        if norm and norm not in seen:
            seen.add(norm)
            out.append((text, ref))
    return out


def _join_natural(sentences):
    if not sentences:
        return ""
    return " ".join(sentences)


def _grounding_overlap(authored_paragraphs, raw_texts, source_titles=()):
    """Verify every authored claim sentence against source prose via content-token containment."""
    norm_raw = [HYPHEN_BREAK.sub(r"\1\2", INLINE_REPLACEMENT_DASH.sub("-", t)) for t in raw_texts]
    source_tokens = set(re.findall(r"[a-z]{3,}|\d+(?:\.\d+)?", " ".join(norm_raw).casefold()))
    if not source_tokens:
        return 1.0
    title_tokens = set(re.findall(r"[a-z]{3,}|\d+(?:\.\d+)?", " ".join(source_titles).casefold()))
    sents = []
    for p in authored_paragraphs:
        sents.extend(_sentences(p))
    if not sents:
        return 1.0
    scores = []
    connectors = {
        "converging", "evidence", "from", "complementary", "perspective",
        "demonstrates", "reinforces", "account", "expanding", "mechanism",
        "literature", "across", "broader", "notes", "adds", "that", "web", "this",
        "it", "they", "is", "are", "contrast", "practice", "empirically",
        "distinct", "operational", "context", "reports", "corroborating",
    } | title_tokens
    for s in sents:
        claim_text = re.sub(r"\([^)]*?(?:p\.\s*\d+|Web)\)", "", s).strip()
        toks = [t for t in re.findall(r"[a-z]{3,}|\d+(?:\.\d+)?", claim_text.casefold()) if t not in connectors]
        if not toks:
            continue
        matched = sum(1 for t in toks if t in source_tokens)
        scores.append(matched / len(toks))
    return round(sum(scores) / len(scores), 3) if scores else 1.0


def author_chapter(lesson, chapter_no):
    """Compose a publication-grade textbook chapter via LexRank + MMR without fabricated filler."""
    from .embeddings import active_model_name, embed_texts
    from .summarizer import _classify_role, _lexrank_scores, _mmr_select, _salience_boost

    title = lesson["title"].strip()
    refs = lesson["refs"]
    keywords = lesson.get("keywords") or []
    domain = detect_domain([title] + [r["body"] for r in refs])
    model = active_model_name()

    # Group cleaned sentences per source while preserving source order.
    by_source = []
    seen_src = {}
    for ref in refs:
        prose = clean_book_prose(ref["body"], ref.get("heading", ""))
        sents = _sentences(prose)
        if not sents and prose:
            sents = [prose]
        sid = ref["source_id"]
        if sid not in seen_src:
            entry = {"ref": ref, "cite": _cite_label(ref), "sentences": []}
            seen_src[sid] = entry
            by_source.append(entry)
        for s in sents:
            if not re.search(r"(?:ALL RIGHTS RESERVED|Library of Congress|ISBN\s+\d)", s, re.I):
                seen_src[sid]["sentences"].append((s, ref))

    # Select high-salience, non-redundant sentences per source via LexRank + MMR.
    for entry in by_source:
        deduped = _dedupe_sentences(entry["sentences"])
        if len(deduped) > 4:
            texts = [s for s, _ in deduped]
            vecs = embed_texts(texts, model_name=model)
            scores = _lexrank_scores(vecs) + [
                _salience_boost(t) for t in texts
            ]
            items = [{"text": s, "ref": r, "role": _classify_role(s)} for s, r in deduped]
            picked = _mmr_select(items, vecs, scores, k=min(len(items), 6), lam=0.68, dup_thresh=0.80)
            # Organize definition/mechanism before evidence/insight for textbook flow.
            role_order = {"definition": 0, "mechanism": 1, "evidence": 2, "insight": 3}
            picked.sort(key=lambda it: role_order.get(it["role"], 3))
            entry["picked"] = [(it["text"], it["ref"], it["role"]) for it in picked]
        else:
            role_order = {"definition": 0, "mechanism": 1, "evidence": 2, "insight": 3}
            ranked = [(s, r, _classify_role(s)) for s, r in deduped]
            ranked.sort(key=lambda it: role_order.get(it[2], 3))
            entry["picked"] = ranked

    paragraphs = []
    primary = by_source[0]
    p1_items = primary["picked"][:3]
    p1_raw = ""
    if p1_items:
        p1_raw = weave_human_paragraph([s for s, _, _ in p1_items])
        paragraphs.append(f"{p1_raw.rstrip('.')} ({_cite_label(p1_items[-1][1])}).")

    # Cross-source synthesis across up to 8 converging books (each explicitly grounded).
    if len(by_source) > 1:
        lead_bridges = [
            "Converging evidence from",
            "From a complementary perspective,",
            "Expanding on this mechanism,",
            "Across broader literature,",
        ]
        synth_group = []
        for idx, entry in enumerate(by_source[1:8]):
            items = entry["picked"][:3]
            if not items:
                continue
            body = weave_human_paragraph([s for s, _, _ in items]).rstrip(".")
            cite = _cite_label(items[-1][1])
            align = frame_alignment(p1_raw or title, body) if p1_raw else 0.5
            lowered = body[0].lower() + body[1:] if len(body) > 1 and not body[:2].isupper() else body
            if idx == 0 and align >= 0.0:
                synth_group.append(
                    f"{lead_bridges[0]} {entry['ref']['title']} reinforces this account: {body} ({cite})."
                )
            elif align < 0.0:
                synth_group.append(
                    f"In a distinct operational context, {entry['ref']['title']} reports that {lowered} ({cite})."
                )
            elif idx <= 2:
                synth_group.append(
                    f"{lead_bridges[idx]} {entry['ref']['title']} adds that {lowered} ({cite})."
                )
            else:
                synth_group.append(
                    f"{lead_bridges[3]} {entry['ref']['title']} notes that {lowered} ({cite})."
                )
        # Split into 2–3-source paragraphs so 10-book chapters read cleanly without walls of text.
        for chunk_start in range(0, len(synth_group), 2):
            paragraphs.append(" ".join(synth_group[chunk_start:chunk_start + 2]))
    elif len(primary["picked"]) > 3:
        rest = primary["picked"][3:7]
        if rest:
            rest_body = weave_human_paragraph([s for s, _, _ in rest]).rstrip(".")
            paragraphs.append(f"{rest_body} ({_cite_label(rest[-1][1])}).")

    if not paragraphs:
        fallback = polish_grammar(clean_book_prose(refs[0]["body"], refs[0].get("heading", "")))
        if fallback:
            paragraphs.append(f"{fallback.rstrip('.')} ({_cite_label(refs[0])}).")

    # Core scientific takeaway callout: prefer highest-salience definition or mechanism sentence.
    all_picked = [it for e in by_source for it in e["picked"]]
    callout_pick = next((s for s, _, role in all_picked if role in {"definition", "mechanism"}), None)
    best_sentence = callout_pick or lesson.get("study_point") or (all_picked[0][0] if all_picked else "")
    best_sentence = clean_book_prose(best_sentence, title)

    # Deduplicated citations
    cites = []
    seen_cite = set()
    for ref in refs:
        key = (ref["source_id"], ref["page_no"])
        if key in seen_cite:
            continue
        seen_cite.add(key)
        cites.append({
            "title": ref["title"],
            "kind": ref["kind"],
            "page_no": ref["page_no"],
            "web_url": ref.get("web_url"),
        })

    src_count = len(by_source)
    cross_note = ""
    if src_count > 1:
        names = ", ".join(entry["ref"]["title"] for entry in by_source)
        cross_note = (
            f"Synthesized across {src_count} independent sources ({names}), "
            f"preserving converging mechanisms and distinct perspectives."
        )

    # Extract primary grammatical Agent -> Action -> Patient context frames for the chapter header.
    action_contexts = []
    seen_ctx = set()
    for sent, _, _ in all_picked[:8]:
        for fr in analyze_frames(sent):
            if fr["action"] and (fr["agent"] or fr["patient"]):
                label = " → ".join(x for x in (fr["agent_phrase"] or fr["agent"], fr["action"], fr["patient_phrase"] or fr["patient"]) if x)
                low = label.casefold()
                if label and low not in seen_ctx and len(action_contexts) < 3:
                    seen_ctx.add(low)
                    action_contexts.append(label)

    grounding_score = _grounding_overlap(
        paragraphs, [r["body"] for r in refs], [r["title"] for r in refs]
    )
    questions = lesson.get("questions") or [
        f"In your own words, explain the mechanism behind {title} and the empirical evidence supporting it."
    ]

    return {
        "chapter_no": chapter_no,
        "id": lesson["id"],
        "title": title,
        "domain": domain,
        "subtitle": f"Core concepts: {', '.join(keywords[:5])}" if keywords else "Conceptual synthesis",
        "action_contexts": action_contexts,
        "paragraphs": paragraphs,
        "callout": best_sentence,
        "cross_note": cross_note,
        "grounding_score": grounding_score,
        "questions": questions,
        "citations": cites,
        "source_count": src_count,
    }


def humanize_search_response(query, hits, brief):
    """Turn raw search hits + brief into grammatically cohesive, context-aware prose with [N] citations."""
    if not hits:
        return ""
    domain = detect_domain([query] + [h.get("body", "") for h in hits[:4]])
    items = []
    for item in brief[:3]:
        cleaned = polish_grammar(clean_book_prose(item["text"], hits[item["num"] - 1].get("heading", "")))
        if cleaned:
            items.append((item["num"], cleaned, item.get("title", "")))

    if not items:
        first = hits[0]
        sents = _sentences(clean_book_prose(first.get("body", ""), first.get("heading", "")))
        if sents:
            items.append((1, polish_grammar(sents[0]), first.get("title", "")))

    if not items:
        return ""

    num0, txt0, src0 = items[0]
    align0 = frame_alignment(query, txt0)
    lower0 = txt0[0].lower() + txt0[1:] if len(txt0) > 1 and not txt0[:2].isupper() else txt0
    if domain == "scientific":
        lead = f"Based on the indexed evidence, {lower0} [{num0}]"
    elif domain == "technical":
        lead = f"From the technical material, {lower0} [{num0}]"
    else:
        lead = f"{txt0} [{num0}]"

    parts = [lead]
    for idx, (num, txt, src) in enumerate(items[1:]):
        align = frame_alignment(query, txt)
        rel_align = frame_alignment(txt0, txt)
        woven = weave_human_paragraph([txt0, txt])
        second_part = woven[len(polish_grammar(txt0)):].strip() or txt
        has_transition = bool(re.match(r"^(?:By contrast|In practice|Empirically),", second_part))
        body = second_part[0].lower() + second_part[1:] if len(second_part) > 1 and not second_part[:2].isupper() else second_part
        src_hint = f"{src} notes that " if src and src != src0 else ""
        if align < 0.0 <= align0:
            raw_second = txt[0].lower() + txt[1:] if len(txt) > 1 and not txt[:2].isupper() else txt
            parts.append(f"In a distinct grammatical context, {src_hint}{raw_second} [{num}]")
        elif has_transition and not src_hint:
            parts.append(f"{second_part} [{num}]")
        elif rel_align < 0.0:
            raw_second = txt[0].lower() + txt[1:] if len(txt) > 1 and not txt[:2].isupper() else txt
            parts.append(f"By contrast, {src_hint}{raw_second} [{num}]")
        else:
            conn = "Supporting this," if idx == 0 else "In addition,"
            if src_hint:
                raw_second = txt[0].lower() + txt[1:] if len(txt) > 1 and not txt[:2].isupper() else txt
                parts.append(f"{conn} {src_hint}{raw_second} [{num}]")
            else:
                parts.append(f"{conn} {body} [{num}]")

    return " ".join(parts)
