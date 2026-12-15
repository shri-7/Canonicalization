"""Book-grade textbook compiler: clusters canonical lessons into Macro-Chapters with rich prose, exercises, cross-book boxes, reconciliations, and apparatus."""
import math
import re
from collections import Counter, defaultdict

import numpy as np

from .author import (
    _cite_label,
    _dedupe_sentences,
    _grounding_overlap,
    _sentences,
    clean_book_prose,
    detect_domain,
)
from .curriculum import (
    CHAPTER_PREFIX,
    GENERIC_HEADINGS,
    STOP_WORDS,
    build,
    claim_direction,
    consistent,
    outline,
)
from .discourse import analyze_frames, frame_alignment, polish_grammar, prewarm_frames
from .embeddings import (
    MODEL_HASH,
    active_model_name,
    embed_texts,
    ensure_project_vectors,
    project_passage_vectors,
)
from .summarizer import (
    _classify_role,
    _lexrank_scores,
    _mmr_select,
    _salience_boost,
    ensure_project_summaries,
    is_back_or_front_matter,
)

BOILERPLATE_RE = re.compile(r"(?:ALL RIGHTS RESERVED|Library of Congress|ISBN\s+\d)", re.I)

EXERCISE_CUE_RE = re.compile(
    r"(?:^try\s+(?!not\b)|"
    r"\b(?:try\s+(?:this|to|it|setting|testing|writing|explaining|recalling|closing|"
    r"using|quizzing|making|teaching|spacing|mixing|interleaving|mapping|pausing|asking|"
    r"studying|[a-z]+ing)\b|"
    r"set\s+a\s+timer|test\s+yourself|closed[\s-]book|step\s*1\b|"
    r"exercise\b|drill\b|now\s+you\s+try|how\s+to\s+|quiz\s+yourself))",
    re.I,
)
STEP_CONTINUATION_RE = re.compile(
    r"^(?:step\s*\d+|next\b|then\b|after\s+(?:that|ward)|finally\b|repeat\b|check\b|write\b|review\b|compare\b)",
    re.I,
)
CONCRETE_HOOK_RE = re.compile(
    r"\b(?:for\s+example|for\s+instance|consider|imagine|suppose|story|"
    r"experiment|researchers?|students?|participants?|surgeons?|pilots?|athletes?|"
    r"study\s+found|demonstrated\s+that|in\s+(?:19|20)\d{2})\b",
    re.I,
)
CONCLUSION_CUE_RE = re.compile(
    r"\b(?:ultimately|therefore|in\s+sum|in\s+short|above\s+all|mastery|"
    r"durable|long[\s-]term|lasting|key\s+to|most\s+important|when\s+we|together)\b",
    re.I,
)
CONTRAST_FOCUS_WORDS = {
    "flashcards", "flashcard", "software", "anki", "app", "quiz", "quizzes",
    "practice", "abstraction", "context", "contexts", "spacing", "interleaving",
    "retrieval", "feedback", "generation", "elaboration", "reflection", "transfer",
    "sleep", "consolidation", "habit", "habits", "worked",
    "novice", "novices", "expert", "experts", "drill", "drills", "immersion",
    "rereading", "highlighting", "testing", "self-testing", "notes", "outlining",
    "diagram", "diagrams", "teaching", "explanation", "schedule", "timing",
    "environment", "cue", "cues", "attention", "effort", "difficulty", "fluency",
    "comprehension", "memory", "recall", "retention", "skill", "skills", "theory",
}
EXTRA_STOP = STOP_WORDS | {
    "also", "even", "just", "like", "made", "make", "makes", "many", "much",
    "often", "well", "work", "works", "way", "ways", "thing", "things",
    "book", "chapter", "section", "page", "study", "studies", "research",
    "example", "examples", "instance",
}


def _content_terms(text):
    return {
        w for w in re.findall(r"[a-z]{3,}", (text or "").casefold())
        if w not in EXTRA_STOP
    }


def _page_label(kind, page_no):
    return "Web" if kind == "web" else f"p. {page_no}"


def _make_short_tag(title, used_tags):
    base = re.split(r"[:\-–—(]", title.strip(), maxsplit=1)[0].strip() or title.strip()
    base = re.sub(r"\bVolume\b", "Vol.", base)
    if len(base) > 22:
        words = base.split()
        acc = []
        for w in words:
            candidate = " ".join(acc + [w])
            if len(candidate) <= 20 or not acc:
                acc.append(w)
            else:
                break
        base = " ".join(acc)[:22].strip()
    tag = base or "Source"
    idx = 2
    while tag in used_tags:
        tag = f"{base[:18]} ({idx})"
        idx += 1
    used_tags.add(tag)
    return tag


def _truncate_clean(text, limit=220):
    s = " ".join((text or "").split()).strip()
    if len(s) <= limit:
        return s
    cut = s.rfind(" ", 0, limit - 1)
    snippet = (s[:cut] if cut > 40 else s[:limit - 1]).rstrip(",;:")
    words = snippet.split()
    dangling = {"a", "an", "the", "to", "of", "in", "on", "at", "for", "with", "and", "or", "by", "as", "be", "is", "are", "was"}
    while len(words) > 4 and words[-1].rstrip(".").casefold() in dangling:
        words.pop()
    return " ".join(words).rstrip(",;:.") + "…"


def _lesson_vectors(lessons, vectors, model_name):
    vecs = []
    missing_idx = []
    missing_texts = []
    for idx, lesson in enumerate(lessons):
        p_vecs = [
            vectors[r["passage_id"]]
            for r in lesson.get("refs", [])
            if r.get("passage_id") in vectors
        ]
        if p_vecs:
            mean_v = np.mean(np.vstack(p_vecs), axis=0).astype(np.float32)
            norm = float(np.linalg.norm(mean_v))
            vecs.append(mean_v / norm if norm > 0 else mean_v)
        else:
            vecs.append(None)
            missing_idx.append(idx)
            kws = " ".join(lesson.get("keywords") or [])
            missing_texts.append(f"{lesson['title']}. {kws} {lesson.get('summary') or ''}")
    if missing_texts:
        computed = embed_texts(missing_texts, model_name=model_name)
        for pos, idx in enumerate(missing_idx):
            vecs[idx] = computed[pos]
    return vecs


def _pick_macro_title(member_lessons, centroid, vec_by_id, used_titles):
    best = member_lessons[0]
    best_score = -1e9
    kw_counts = Counter()
    for lesson in member_lessons:
        for kw in lesson.get("keywords") or []:
            kw_counts[kw.casefold()] += 1
        clean = CHAPTER_PREFIX.sub("", lesson["title"]).strip() or lesson["title"]
        is_generic = clean.casefold() in GENERIC_HEADINGS
        last_w = clean.split()[-1].casefold() if clean.split() else ""
        truncated_title = last_w in {"the", "a", "an", "of", "to", "in", "for", "with", "and", "or", "by", "your"}
        l_vec = vec_by_id.get(lesson["id"])
        sim = float(np.dot(l_vec, centroid)) if l_vec is not None else 0.0
        sc = (
            sim
            + (0.0 if not is_generic else -0.5)
            + (-0.35 if truncated_title else 0.0)
            + 0.04 * min(4, lesson.get("source_count", 1))
        )
        if sc > best_score:
            best_score = sc
            best = lesson

    title = CHAPTER_PREFIX.sub("", best["title"]).strip() or best["title"]
    if title.casefold() in GENERIC_HEADINGS and kw_counts:
        top_kws = [k.title() for k, _ in kw_counts.most_common(3)]
        title = " & ".join(top_kws[:2]) if len(top_kws) >= 2 else top_kws[0]

    if title in used_titles:
        alt_kw = next(
            (k for k, _ in kw_counts.most_common(6) if k not in title.casefold()),
            None,
        )
        if alt_kw:
            title = f"{title}: {alt_kw.title()}"
        else:
            n = 2
            base = title
            while f"{base} ({n})" in used_titles:
                n += 1
            title = f"{base} ({n})"
    used_titles.add(title)
    return title


def _group_into_macro_chapters(lessons, vectors, model_name=None):
    """Group canonical lessons into 1-to-1 chapters (<12 lessons) or 8-18 Macro-Chapters (>=12 lessons)."""
    if not lessons:
        return []
    if len(lessons) < 12:
        return [
            {"title": lesson["title"], "kicker": "", "lessons": [lesson]}
            for lesson in lessons
        ]

    model = model_name or active_model_name()
    n = len(lessons)
    target_k = max(8, min(18, round(n * 0.45)))
    l_vecs = _lesson_vectors(lessons, vectors, model)
    vec_by_id = {lessons[i]["id"]: l_vecs[i] for i in range(n)}

    clusters = []
    for idx, lesson in enumerate(lessons):
        kws = {w.casefold() for w in (lesson.get("keywords") or [])}
        kws |= _content_terms(lesson["title"])
        clusters.append({
            "members": [idx],
            "centroid": l_vecs[idx].copy(),
            "pos": idx / max(1, n - 1),
            "kws": kws,
        })

    max_size = max(3, math.ceil(n * 1.65 / target_k))
    while len(clusters) > target_k:
        best_pair = None
        best_score = -1e9
        m = len(clusters)
        for i in range(m):
            ci = clusters[i]
            for j in range(i + 1, m):
                cj = clusters[j]
                cos = float(np.dot(ci["centroid"], cj["centroid"]))
                union_kw = ci["kws"] | cj["kws"]
                kw_jac = (len(ci["kws"] & cj["kws"]) / len(union_kw)) if union_kw else 0.0
                pos_dist = abs(ci["pos"] - cj["pos"])
                prog_bonus = 0.16 * (1.0 - pos_dist)
                # Keep early foundations separate from late synthesis unless semantically tight.
                far_penalty = 0.35 * max(0.0, pos_dist - 0.38) if cos < 0.78 else 0.0
                combined_len = len(ci["members"]) + len(cj["members"])
                size_penalty = 0.28 * max(0, combined_len - max_size)
                score = cos + 0.18 * kw_jac + prog_bonus - far_penalty - size_penalty
                if score > best_score:
                    best_score = score
                    best_pair = (i, j)
        if best_pair is None:
            break
        a, b = best_pair
        ca, cb = clusters[a], clusters[b]
        na, nb = len(ca["members"]), len(cb["members"])
        merged_vec = ca["centroid"] * na + cb["centroid"] * nb
        norm = float(np.linalg.norm(merged_vec))
        ca["members"] = sorted(ca["members"] + cb["members"])
        ca["centroid"] = (merged_vec / norm) if norm > 0 else ca["centroid"]
        ca["pos"] = (ca["pos"] * na + cb["pos"] * nb) / (na + nb)
        ca["kws"] |= cb["kws"]
        clusters.pop(b)

    clusters.sort(key=lambda c: (round(c["pos"], 4), c["members"][0]))
    used_titles = set()
    macro = []
    k = len(clusters)
    c1 = max(1, round(k / 3))
    c2 = max(c1 + (1 if k >= 3 else 0), round(2 * k / 3))
    for idx, cl in enumerate(clusters):
        member_lessons = [lessons[i] for i in cl["members"]]
        title = _pick_macro_title(member_lessons, cl["centroid"], vec_by_id, used_titles)
        if idx < c1:
            kicker = "PART I · FOUNDATIONS"
        elif idx < c2:
            kicker = "PART II · CORE METHODS"
        else:
            kicker = "PART III · MASTERY & SYNTHESIS"
        macro.append({"title": title, "kicker": kicker, "lessons": member_lessons})
    return macro


def _choose_primary_source(refs):
    by_sid = {}
    words_by_sid = Counter()
    for ref in refs:
        sid = ref["source_id"]
        by_sid.setdefault(sid, ref)
        words_by_sid[sid] += len((ref.get("body") or "").split())
    non_web = [sid for sid, ref in by_sid.items() if ref.get("kind") != "web"]
    pool = non_web or list(by_sid.keys())
    return max(pool, key=lambda sid: (words_by_sid[sid], -sid))


def _extract_section_prose_and_exercises(lesson, primary_sid, model_name):
    refs = [r for r in lesson["refs"] if r["source_id"] == primary_sid] or lesson["refs"][:1]
    raw_items = []
    for ref in refs:
        prose = clean_book_prose(ref["body"], ref.get("heading", ""))
        sents = _sentences(prose)
        if not sents and prose:
            sents = [prose]
        for s in sents:
            if not BOILERPLATE_RE.search(s):
                raw_items.append((s, ref))

    deduped = _dedupe_sentences(raw_items)
    exercises = []
    seen_ex = set()
    ex_indices = set()

    for i, (sent, ref) in enumerate(deduped):
        if i in ex_indices:
            continue
        if EXERCISE_CUE_RE.search(sent):
            ex_indices.add(i)
            block = [polish_grammar(sent)]
            for step_idx in (i + 1, i + 2):
                if step_idx < len(deduped) and len(block) < 3:
                    nxt, nxt_ref = deduped[step_idx]
                    if nxt_ref["source_id"] == ref["source_id"] and (
                        STEP_CONTINUATION_RE.search(nxt) or EXERCISE_CUE_RE.search(nxt)
                    ):
                        ex_indices.add(step_idx)
                        block.append(polish_grammar(nxt))
                    else:
                        break
            body_text = " ".join(block).rstrip(".")
            norm_ex = re.sub(r"\W+", " ", body_text.casefold()).strip()
            if body_text and norm_ex not in seen_ex and len(exercises) < 3:
                seen_ex.add(norm_ex)
                sec_label = CHAPTER_PREFIX.sub("", lesson["title"]).strip() or lesson["title"]
                ex_title = (
                    f"NOW YOU TRY! — {sec_label}"
                    if not exercises
                    else f"NOW YOU TRY! — Practice {len(exercises) + 1}: {sec_label}"
                )
                exercises.append({
                    "title": ex_title,
                    "body": f"{body_text} ({_cite_label(ref)}).",
                })

    prose_items = [(s, r) for i, (s, r) in enumerate(deduped) if i not in ex_indices]
    if not prose_items:
        prose_items = deduped

    # Retain full un-chopped textbook prose unless a single section exceeds ~1,800 words.
    total_words = sum(len(s.split()) for s, _ in prose_items)
    if total_words > 1800 and len(prose_items) > 12:
        texts = [s for s, _ in prose_items]
        vecs = embed_texts(texts, model_name=model_name)
        scores = _lexrank_scores(vecs) + np.array([_salience_boost(t) for t in texts], dtype=np.float32)
        items = [{"text": s, "ref": r, "role": _classify_role(s)} for s, r in prose_items]
        picked = _mmr_select(items, vecs, scores, k=min(len(items), 55), lam=0.72, dup_thresh=0.88)
        if sum(len(it["text"].split()) for it in picked) < 600:
            picked = _mmr_select(items, vecs, scores, k=min(len(items), 55), lam=0.72, dup_thresh=0.98)
        if sum(len(it["text"].split()) for it in picked) < 600:
            top_idx = sorted(
                np.argsort(-scores)[:min(len(items), 55)].tolist()
            )
            picked = [items[i] for i in top_idx]
        selected = []
        acc_words = 0
        for it in picked:
            w_cnt = len(it["text"].split())
            if acc_words + w_cnt > 1750 and selected:
                break
            selected.append((it["text"], it["ref"]))
            acc_words += w_cnt
        prose_items = selected

    # Group polished sentences into natural multi-sentence textbook paragraphs (~90-170 words).
    paragraphs = []
    buf = []
    buf_words = 0
    buf_ref = None
    for s, ref in prose_items:
        ps = polish_grammar(s)
        if not ps:
            continue
        sw = len(ps.split())
        new_ref_page = (buf_ref is not None and ref["page_no"] != buf_ref["page_no"] and buf_words >= 75)
        if buf and (buf_words + sw > 165 or len(buf) >= 5 or new_ref_page):
            body = " ".join(buf).rstrip(".")
            paragraphs.append(f"{body} ({_cite_label(buf_ref)}).")
            buf = []
            buf_words = 0
        buf.append(ps)
        buf_words += sw
        buf_ref = ref
    if buf and buf_ref is not None:
        body = " ".join(buf).rstrip(".")
        paragraphs.append(f"{body} ({_cite_label(buf_ref)}).")

    if not paragraphs and refs:
        fallback = polish_grammar(clean_book_prose(refs[0]["body"], refs[0].get("heading", "")))
        if fallback:
            paragraphs.append(f"{fallback.rstrip('.')} ({_cite_label(refs[0])}).")

    return paragraphs, exercises, prose_items


def _pick_concise_quote(passage_body, heading, section_vec, model_name):
    prose = clean_book_prose(passage_body, heading)
    sents = [s for s in _sentences(prose) if not BOILERPLATE_RE.search(s)]
    if not sents:
        return polish_grammar(prose) if prose else ""
    if len(sents) == 1:
        return polish_grammar(sents[0])
    vecs = embed_texts(sents, model_name=model_name)
    best_idx = 0
    best_score = -1e9
    for idx, sent in enumerate(sents):
        cos = float(np.dot(vecs[idx], section_vec)) if section_vec is not None else 0.0
        role = _classify_role(sent)
        role_bonus = 0.12 if role in {"evidence", "mechanism", "definition"} else 0.04
        words = len(sent.split())
        len_bonus = 0.08 if 10 <= words <= 45 else -0.05
        sc = cos + 0.35 * _salience_boost(sent) + role_bonus + len_bonus
        if sc > best_score:
            best_score = sc
            best_idx = idx
    chosen = polish_grammar(sents[best_idx])
    if len(chosen.split()) < 16 and best_idx + 1 < len(sents):
        nxt = polish_grammar(sents[best_idx + 1])
        if len((chosen + " " + nxt).split()) <= 55:
            chosen = f"{chosen} {nxt}"
    return _truncate_clean(chosen, limit=320)


def _build_from_other_books(
    lesson,
    primary_sid,
    section_vec,
    section_terms,
    non_primary_rows,
    vectors,
    use_minilm,
    model_name,
    used_passage_ids,
    short_tags,
):
    in_lesson_by_pid = {
        r["passage_id"]: r
        for r in lesson["refs"]
        if r["source_id"] != primary_sid
    }

    candidates = []
    seen_pids = set()
    for pid, ref in in_lesson_by_pid.items():
        seen_pids.add(pid)
        p_vec = vectors.get(pid)
        cos = float(np.dot(section_vec, p_vec)) if (section_vec is not None and p_vec is not None) else 0.45
        p_terms = _content_terms(f"{ref.get('heading', '')} {ref.get('body', '')}")
        shared = len(section_terms & p_terms)
        candidates.append((1, cos, shared, ref))

    for row in non_primary_rows:
        sid = row["source_id"]
        if sid == primary_sid or row["id"] in seen_pids:
            continue
        p_vec = vectors.get(row["id"])
        cos = float(np.dot(section_vec, p_vec)) if (section_vec is not None and p_vec is not None) else 0.0
        p_terms = row["_terms"]
        shared = len(section_terms & p_terms)
        if use_minilm:
            if cos < 0.38:
                continue
        else:
            if shared < 2:
                continue
        candidates.append((0, cos, shared, row))

    candidates.sort(
        key=lambda item: (
            item[0],
            0 if (item[3].get("passage_id") or item[3]["id"]) in used_passage_ids else 1,
            item[1] + 0.04 * min(item[2], 6),
        ),
        reverse=True,
    )

    boxes = []
    meta_entries = []
    seen_books = set()
    for _in_l, _cos, _shared, ref in candidates:
        sid = ref["source_id"]
        if sid in seen_books:
            continue
        pid = ref.get("passage_id") or ref["id"]
        quote = _pick_concise_quote(ref["body"], ref.get("heading", ""), section_vec, model_name)
        if not quote or len(quote.split()) < 5:
            continue
        seen_books.add(sid)
        used_passage_ids.add(pid)
        page_str = _page_label(ref["kind"], ref["page_no"])
        boxes.append({
            "book": ref["title"],
            "quote": quote,
            "page": page_str,
        })
        meta_entries.append({
            "source_id": sid,
            "book": ref["title"],
            "tag": short_tags.get(sid, ref["title"]),
            "quote": quote,
            "page": page_str,
            "kind": ref["kind"],
            "page_no": ref["page_no"],
            "web_url": ref.get("web_url"),
        })
        if len(boxes) >= 4:
            break
    return boxes, meta_entries


def _distinctive_focus(terms, other_terms, sentence):
    contrast_hits = sorted((terms - other_terms) & CONTRAST_FOCUS_WORDS)
    if contrast_hits:
        return contrast_hits[0]
    other_hits = sorted(terms - other_terms)
    if other_hits:
        # Prefer terms that appear in the sentence directly with good length.
        other_hits.sort(key=lambda w: (-len(w), w))
        return other_hits[0]
    frames = analyze_frames(sentence)
    if frames:
        fr = frames[0]
        if fr["patient"] and fr["patient"] not in other_terms:
            return fr["patient"]
        if fr["action"] and fr["action"] not in {"be", "have", "do"}:
            return fr["action"]
    return ""


def _build_where_books_differ(section_title, primary_entry, other_entries):
    """Compare predicates, claim directions, and operational keywords across books without fabrication."""
    if not other_entries:
        return None

    all_entries = [primary_entry] + other_entries[:3]
    sent_terms = [_content_terms(e["quote"]) for e in all_entries]
    p_sent = primary_entry["quote"]
    p_dir = claim_direction(p_sent)

    diverging_others = []
    opposing_found = False
    low_align_found = False
    for idx, other in enumerate(other_entries[:3], start=1):
        o_sent = other["quote"]
        o_dir = claim_direction(o_sent)
        align = frame_alignment(p_sent, o_sent)
        opposing = not consistent(p_dir, o_dir)
        union_t = sent_terms[0] | sent_terms[idx]
        jac = (len(sent_terms[0] & sent_terms[idx]) / len(union_t)) if union_t else 1.0
        focus_p = (sent_terms[0] - sent_terms[idx]) & CONTRAST_FOCUS_WORDS
        focus_o = (sent_terms[idx] - sent_terms[0]) & CONTRAST_FOCUS_WORDS
        distinct_enough = bool(focus_p or focus_o) or (
            len(sent_terms[0] - sent_terms[idx]) >= 2
            and len(sent_terms[idx] - sent_terms[0]) >= 2
            and jac < 0.45
        )
        if opposing or align < 0.25 or (distinct_enough and jac < 0.55):
            diverging_others.append(other)
            if opposing:
                opposing_found = True
            if align < 0.25:
                low_align_found = True

    if not diverging_others:
        return None

    active = [primary_entry] + diverging_others
    active_terms = [_content_terms(e["quote"]) for e in active]
    positions = []
    focus_labels = []
    for idx, entry in enumerate(active):
        others_union = set().union(*(active_terms[j] for j in range(len(active)) if j != idx))
        focus = _distinctive_focus(active_terms[idx], others_union, entry["quote"])
        if focus:
            focus_labels.append((entry["tag"], focus))
        tag = f"{entry['tag']} · {focus}" if focus else entry["tag"]
        stance = f"{_truncate_clean(entry['quote'], 210).rstrip('.')} ({entry['page']})."
        positions.append({
            "book": entry["book"],
            "tag": tag,
            "stance": stance,
        })

    clean_sec = CHAPTER_PREFIX.sub("", section_title).strip() or section_title
    shared = sorted(set.intersection(*active_terms) - _content_terms(clean_sec))
    if opposing_found:
        axis = f"Empirical direction and conditions for {clean_sec}"
    elif focus_labels:
        axis = f"Mechanism & method emphasis: {' vs. '.join(f for _, f in focus_labels[:3])}"
    elif low_align_found:
        axis = f"Operational context and actor-action framing in {clean_sec}"
    else:
        axis = f"Complementary angles on {clean_sec}"

    if opposing_found:
        synthesis = (
            f"While these sources examine {clean_sec}, they report diverging outcomes across conditions "
            f"({', '.join(f'{t}: {f}' for t, f in focus_labels[:3])})."
            if focus_labels
            else f"These sources examine {clean_sec} under differing conditions that yield contrasting outcomes."
        )
    else:
        shared_phrase = ", ".join(shared[:2]) if shared else clean_sec
        if focus_labels:
            levers = "; ".join(f"{t} emphasizes {f}" for t, f in focus_labels[:3])
            synthesis = (
                f"Across {clean_sec}, these books converge on {shared_phrase}, "
                f"while emphasizing distinct practical levers ({levers})."
            )
        else:
            synthesis = (
                f"Across {clean_sec}, these books converge on {shared_phrase} "
                f"while illustrating distinct operational contexts."
            )

    return {
        "axis": axis,
        "positions": positions,
        "synthesis": synthesis,
    }


def _build_introduction(project_name, sources, book_summaries, substantive_rows, chapters):
    # 1. Highest-impact concrete story/example from early-to-mid substantive passages.
    hook_candidates = []
    def_candidates = []
    for row in substantive_rows:
        prose = clean_book_prose(row["body"], row["heading"])
        sents = _sentences(prose)
        if not sents:
            continue
        early_bonus = 0.4 if row["page_no"] <= max(5, int(row["page_count"] * 0.35)) else 0.0
        for s in sents[:4]:
            if BOILERPLATE_RE.search(s) or len(s.split()) < 9:
                continue
            hook_hits = len(CONCRETE_HOOK_RE.findall(s))
            if hook_hits or re.search(r"\b\d+(?:\.\d+)?\s*(?:%|percent)\b", s, re.I):
                score = hook_hits * 0.45 + _salience_boost(s) + early_bonus
                hook_candidates.append((score, s, row))
            if _classify_role(s) == "definition":
                def_candidates.append((_salience_boost(s) + early_bonus + 0.3, s, row))

    paragraphs = []
    hook_title = f"The Architecture of {project_name}"
    hook_sid = None

    if hook_candidates:
        hook_candidates.sort(key=lambda x: x[0], reverse=True)
        _, best_hook, hook_row = hook_candidates[0]
        hook_sid = hook_row["source_id"]
        clean_h = CHAPTER_PREFIX.sub("", hook_row["heading"]).strip()
        if clean_h and clean_h.casefold() not in GENERIC_HEADINGS and len(clean_h) <= 60:
            hook_title = f"Opening Inquiry: {clean_h}"
        # Take up to 2 sentences from the hook passage for narrative context.
        hook_sents = [
            polish_grammar(s)
            for s in _sentences(clean_book_prose(hook_row["body"], hook_row["heading"]))[:2]
            if not BOILERPLATE_RE.search(s)
        ]
        hook_text = " ".join(hook_sents) or polish_grammar(best_hook)
        paragraphs.append(f"{hook_text.rstrip('.')} ({_cite_label(hook_row)}).")
    elif substantive_rows:
        r0 = substantive_rows[0]
        s0 = polish_grammar(_sentences(clean_book_prose(r0["body"], r0["heading"]))[0] if _sentences(clean_book_prose(r0["body"], r0["heading"])) else clean_book_prose(r0["body"], r0["heading"]))
        if s0:
            hook_sid = r0["source_id"]
            paragraphs.append(f"{s0.rstrip('.')} ({_cite_label(r0)}).")

    # 2. Core definition sentence (preferring a second book if available).
    if def_candidates:
        def_candidates.sort(
            key=lambda x: (1 if x[2]["source_id"] != hook_sid else 0, x[0]),
            reverse=True,
        )
        _, best_def, def_row = def_candidates[0]
        paragraphs.append(f"{polish_grammar(best_def).rstrip('.')} ({_cite_label(def_row)}).")
    elif book_summaries:
        exec_sum = (book_summaries[0].get("executive_summary") or "").strip()
        first_exec = _sentences(exec_sum)[0] if _sentences(exec_sum) else ""
        if first_exec:
            paragraphs.append(polish_grammar(first_exec))

    # 3. 3-arc roadmap previewing the Macro-Chapters.
    arcs = []
    arc_names = [
        "Part 1: Foundations",
        "Part 2: Core Methods & Mechanisms",
        "Part 3: Mastery & Synthesis",
    ]
    if chapters:
        n = len(chapters)
        c1 = max(1, round(n / 3))
        c2 = max(c1 + (1 if n >= 3 else 0), round(2 * n / 3))
        if n == 1:
            slices = [chapters, chapters, chapters]
        elif n == 2:
            slices = [[chapters[0]], [chapters[0], chapters[1]], [chapters[1]]]
        else:
            slices = [chapters[:c1], chapters[c1:c2], chapters[c2:]]
        for name, grp in zip(arc_names, slices):
            ch_range = (
                f"Chapter {grp[0]['chapter_no']}"
                if len(grp) == 1
                else f"Chapters {grp[0]['chapter_no']}–{grp[-1]['chapter_no']}"
            )
            titles = ", ".join(ch["title"] for ch in grp[:4])
            if len(grp) > 4:
                titles += f", and {len(grp) - 4} more"
            kws = []
            for ch in grp:
                for kw in ch["keywords"]:
                    if kw not in kws:
                        kws.append(kw)
            kw_tail = f", focusing on {', '.join(kws[:4])}" if kws else ""
            arcs.append({
                "name": name,
                "chapter_range": ch_range,
                "summary": f"Explores {titles}{kw_tail}.",
            })

    if sources:
        src_desc = f"{len(sources)} independent source" + ("s" if len(sources) != 1 else "")
        paragraphs.append(
            f"Drawing across {src_desc}, this volume progresses from {arc_names[0]} "
            f"through {arc_names[1]} to {arc_names[2]} across {len(chapters)} structured chapters."
        )

    return {
        "hook_title": hook_title,
        "paragraphs": paragraphs,
        "arcs": arcs,
    }


def _build_conclusion(sources, rows_by_source):
    passages = []
    for src in sources:
        s_rows = rows_by_source.get(src["id"], [])
        if not s_rows:
            continue
        start_idx = max(0, int(len(s_rows) * 0.70))
        late_rows = s_rows[start_idx:] or s_rows[-1:]
        best_score = -1e9
        best_text = ""
        best_row = late_rows[-1]
        for r in late_rows:
            prose = clean_book_prose(r["body"], r["heading"])
            sents = [s for s in _sentences(prose) if not BOILERPLATE_RE.search(s)]
            if not sents and prose:
                sents = [prose]
            for s in sents:
                if len(s.split()) < 7:
                    continue
                role = _classify_role(s)
                role_bonus = 0.25 if role in {"insight", "mechanism", "evidence"} else 0.1
                cue_bonus = 0.25 * len(CONCLUSION_CUE_RE.findall(s))
                sc = _salience_boost(s) + role_bonus + cue_bonus
                if sc > best_score:
                    best_score = sc
                    best_text = polish_grammar(s)
                    best_row = r
        if best_text:
            passages.append({
                "source": src["title"],
                "page": _page_label(src["kind"], best_row["page_no"]),
                "text": best_text,
            })
    return {"passages": passages}


def _build_glossary(book_summaries, chapters, substantive_rows):
    candidates = []
    seen_terms = set()
    for bsum in book_summaries:
        for concept in bsum.get("key_concepts") or []:
            norm = concept.strip().casefold()
            if norm and len(norm) >= 3 and norm not in EXTRA_STOP and norm not in seen_terms:
                seen_terms.add(norm)
                candidates.append(norm)
    for ch in chapters:
        for kw in ch.get("keywords") or []:
            norm = kw.strip().casefold()
            if norm and len(norm) >= 3 and norm not in EXTRA_STOP and norm not in seen_terms:
                seen_terms.add(norm)
                candidates.append(norm)

    # Pre-extract substantive sentences once for fast glossary matching.
    sent_pool = []
    for row in substantive_rows:
        prose = clean_book_prose(row["body"], row["heading"])
        for s in _sentences(prose):
            if BOILERPLATE_RE.search(s) or len(s.split()) < 8 or len(s.split()) > 55:
                continue
            sent_pool.append((s, s.casefold(), _classify_role(s), row))

    glossary = []
    used_sents = set()
    for term in candidates[:28]:
        pat = re.compile(rf"\b{re.escape(term)}\b", re.I)
        matches = []
        for s, low_s, role, row in sent_pool:
            if pat.search(low_s):
                base_sc = _salience_boost(s)
                if role == "definition":
                    base_sc += 3.0
                elif role == "mechanism":
                    base_sc += 1.1
                elif role == "evidence":
                    base_sc += 0.5
                if pat.search(" ".join(low_s.split()[:6])):
                    base_sc += 1.2
                if s in used_sents:
                    base_sc -= 2.5
                matches.append((base_sc, s, row))
        if not matches:
            continue
        matches.sort(key=lambda x: x[0], reverse=True)
        # Run analyze_frames only on top 5 candidates for speed, boosting existential_state definitions.
        prewarm_frames([s for _, s, _ in matches[:5]])
        best_item = matches[0]
        best_final = -1e9
        for base_sc, s, row in matches[:5]:
            frames = analyze_frames(s)
            frame_bonus = 2.0 if any(f["predicate_type"] == "existential_state" for f in frames) else 0.0
            final_sc = base_sc + frame_bonus
            if final_sc > best_final:
                best_final = final_sc
                best_item = (base_sc, s, row)
        _, chosen_sent, chosen_row = best_item
        used_sents.add(chosen_sent)
        glossary.append({
            "term": term.title(),
            "definition": polish_grammar(chosen_sent),
            "source": chosen_row["title"],
            "page": _page_label(chosen_row["kind"], chosen_row["page_no"]),
        })
        if len(glossary) >= 24:
            break

    glossary.sort(key=lambda item: item["term"].casefold())
    return glossary


def _build_index(chapters, glossary):
    term_pool = []
    seen = set()
    for item in glossary:
        low = item["term"].casefold()
        if low not in seen:
            seen.add(low)
            term_pool.append(item["term"])
    for ch in chapters:
        for kw in ch.get("keywords") or []:
            low = kw.strip().casefold()
            if low and len(low) >= 3 and low not in EXTRA_STOP and low not in seen:
                seen.add(low)
                term_pool.append(kw.strip().title())

    chapter_blobs = []
    for ch in chapters:
        blob = " ".join(
            [ch["title"]]
            + ch["keywords"]
            + [s["title"] for s in ch["sections"]]
            + ch["paragraphs"]
        ).casefold()
        chapter_blobs.append((ch["chapter_no"], blob))

    index_terms = []
    for term in term_pool:
        pat = re.compile(rf"\b{re.escape(term.casefold())}\b", re.I)
        ch_nos = [cno for cno, blob in chapter_blobs if pat.search(blob)]
        if ch_nos:
            index_terms.append({"term": term, "chapters": ch_nos})

    index_terms.sort(key=lambda item: item["term"].casefold())
    return index_terms[:50]


def compile_book_plan(conn, project_id, project_name):
    """Compile a unified, publication-grade textbook plan across a project's sources, summaries, and vectors."""
    source_rows = conn.execute(
        "SELECT id, title, kind, uri, page_count FROM sources WHERE project_id=? ORDER BY id",
        (project_id,),
    ).fetchall()

    if not source_rows:
        return {
            "title": project_name,
            "subtitle": "Add sources to compile a unified textbook.",
            "sources": [],
            "book_summaries": [],
            "introduction": {"hook_title": project_name, "paragraphs": [], "arcs": []},
            "chapters": [],
            "conclusion": {"passages": []},
            "glossary": [],
            "index_terms": [],
            "avg_grounding": 1.0,
            "total_words": 0,
            "read_mins": 0,
        }

    lessons = outline(conn, project_id)
    if not lessons:
        if conn.in_transaction:
            build(conn, project_id)
        else:
            with conn:
                build(conn, project_id)
        lessons = outline(conn, project_id)

    if conn.in_transaction:
        book_summaries = [s for s in ensure_project_summaries(conn, project_id) if s]
        ensure_project_vectors(conn, project_id, batch_limit=5000)
    else:
        with conn:
            book_summaries = [s for s in ensure_project_summaries(conn, project_id) if s]
            ensure_project_vectors(conn, project_id, batch_limit=5000)

    vectors = project_passage_vectors(conn, project_id)
    model_name = active_model_name()
    use_minilm = model_name != MODEL_HASH

    bsum_by_sid = {s["source_id"]: s for s in book_summaries}
    all_passage_rows = conn.execute(
        """SELECT p.id, p.source_id, p.position, p.page_no, p.heading, p.body,
                  s.title, s.kind, s.uri, s.page_count
           FROM passages p
           JOIN sources s ON s.id = p.source_id
           WHERE s.project_id = ?
           ORDER BY s.id, p.position""",
        (project_id,),
    ).fetchall()

    words_by_sid = Counter()
    substantive_rows = []
    rows_by_source = defaultdict(list)
    for row in all_passage_rows:
        r_dict = dict(row)
        r_dict["web_url"] = row["uri"] if row["kind"] == "web" and (row["uri"] or "").startswith("https://") else None
        words_by_sid[row["source_id"]] += len((row["body"] or "").split())
        if not is_back_or_front_matter(row["heading"], row["body"], row["page_no"], row["page_count"]):
            r_dict["_terms"] = _content_terms(f"{row['heading']} {row['body']}")
            substantive_rows.append(r_dict)
            rows_by_source[row["source_id"]].append(r_dict)
    if not substantive_rows:
        for row in all_passage_rows:
            r_dict = dict(row)
            r_dict["web_url"] = row["uri"] if row["kind"] == "web" and (row["uri"] or "").startswith("https://") else None
            r_dict["_terms"] = _content_terms(f"{row['heading']} {row['body']}")
            substantive_rows.append(r_dict)
            rows_by_source[row["source_id"]].append(r_dict)

    used_tags = set()
    short_tags = {}
    sources_meta = []
    for s in source_rows:
        sid = s["id"]
        tag = _make_short_tag(s["title"], used_tags)
        short_tags[sid] = tag
        bsum = bsum_by_sid.get(sid)
        wc = bsum["word_count"] if bsum and bsum.get("word_count") else words_by_sid[sid]
        sources_meta.append({
            "id": sid,
            "title": s["title"],
            "short_tag": tag,
            "kind": s["kind"],
            "uri": s["uri"],
            "page_count": s["page_count"],
            "word_count": wc,
        })

    macro_groups = _group_into_macro_chapters(lessons, vectors, model_name=model_name)
    used_other_passage_ids = set()
    chapters = []

    for ch_no, group in enumerate(macro_groups, 1):
        member_lessons = group["lessons"]
        sections = []
        ch_keywords = []
        seen_kw = set()
        ch_cites = []
        seen_cite = set()
        ch_source_titles = []
        seen_src_title = set()
        ch_raw_bodies = []
        ch_summary_points = []
        seen_summary = set()
        ch_questions = []
        seen_q = set()
        ch_action_contexts = []
        seen_ctx = set()
        ch_callout_candidates = []

        for lesson in member_lessons:
            primary_sid = _choose_primary_source(lesson["refs"])
            primary_ref = next((r for r in lesson["refs"] if r["source_id"] == primary_sid), lesson["refs"][0])
            primary_title = primary_ref["title"]
            if primary_title not in seen_src_title:
                seen_src_title.add(primary_title)
                ch_source_titles.append(primary_title)

            paragraphs, exercises, prose_items = _extract_section_prose_and_exercises(
                lesson, primary_sid, model_name
            )

            p_vecs = [
                vectors[r["passage_id"]]
                for r in lesson["refs"]
                if r["source_id"] == primary_sid and r.get("passage_id") in vectors
            ]
            if p_vecs:
                sec_vec = np.mean(np.vstack(p_vecs), axis=0).astype(np.float32)
                norm = float(np.linalg.norm(sec_vec))
                sec_vec = (sec_vec / norm) if norm > 0 else sec_vec
            else:
                sec_vec = embed_texts([lesson["title"] + " " + " ".join(lesson.get("keywords") or [])], model_name=model_name)[0]

            sec_terms = _content_terms(
                lesson["title"] + " " + " ".join(s for s, _ in prose_items[:8])
            )

            from_other_books, other_meta = _build_from_other_books(
                lesson=lesson,
                primary_sid=primary_sid,
                section_vec=sec_vec,
                section_terms=sec_terms,
                non_primary_rows=substantive_rows,
                vectors=vectors,
                use_minilm=use_minilm,
                model_name=model_name,
                used_passage_ids=used_other_passage_ids,
                short_tags=short_tags,
            )

            best_primary_sent, best_primary_ref = max(
                prose_items,
                key=lambda sr: _salience_boost(sr[0]) + (0.25 if _classify_role(sr[0]) in {"definition", "mechanism"} else 0.0),
                default=(lesson.get("study_point") or lesson["title"], primary_ref),
            )
            primary_entry = {
                "source_id": primary_sid,
                "book": primary_title,
                "tag": short_tags.get(primary_sid, primary_title),
                "quote": polish_grammar(best_primary_sent),
                "page": _page_label(best_primary_ref["kind"], best_primary_ref["page_no"]),
            }

            where_books_differ = _build_where_books_differ(
                lesson["title"], primary_entry, other_meta
            )

            sec_title = (
                CHAPTER_PREFIX.sub("", lesson["title"]).strip() or lesson["title"]
                if len(member_lessons) > 1
                else lesson["title"]
            )
            sections.append({
                "title": sec_title,
                "primary_source": primary_title,
                "paragraphs": paragraphs,
                "from_other_books": from_other_books,
                "where_books_differ": where_books_differ,
                "exercises": exercises,
            })

            # Aggregate chapter-level apparatus.
            for kw in lesson.get("keywords") or []:
                low = kw.casefold()
                if low not in seen_kw:
                    seen_kw.add(low)
                    ch_keywords.append(kw)

            for r in lesson["refs"]:
                ch_raw_bodies.append(r["body"])
                key = (r["source_id"], r["page_no"])
                if key not in seen_cite:
                    seen_cite.add(key)
                    ch_cites.append({
                        "title": r["title"],
                        "kind": r["kind"],
                        "page_no": r["page_no"],
                        "web_url": r.get("web_url"),
                    })
                if r["title"] not in seen_src_title:
                    seen_src_title.add(r["title"])
                    ch_source_titles.append(r["title"])

            for om in other_meta:
                key = (om["source_id"], om["page_no"])
                if key not in seen_cite:
                    seen_cite.add(key)
                    ch_cites.append({
                        "title": om["book"],
                        "kind": om["kind"],
                        "page_no": om["page_no"],
                        "web_url": om.get("web_url"),
                    })
                if om["book"] not in seen_src_title:
                    seen_src_title.add(om["book"])
                    ch_source_titles.append(om["book"])
                ch_raw_bodies.append(om["quote"])

            for s, r in prose_items:
                role = _classify_role(s)
                if role in {"definition", "mechanism"}:
                    ch_callout_candidates.append((_salience_boost(s) + (0.3 if role == "definition" else 0.15), s))
                if len(ch_action_contexts) < 4:
                    for fr in analyze_frames(s):
                        if fr["action"] and (fr["agent"] or fr["patient"]):
                            label = " → ".join(
                                x for x in (fr["agent_phrase"] or fr["agent"], fr["action"], fr["patient_phrase"] or fr["patient"]) if x
                            )
                            low_l = label.casefold()
                            if label and low_l not in seen_ctx and len(ch_action_contexts) < 4:
                                seen_ctx.add(low_l)
                                ch_action_contexts.append(label)

            # Summary point(s) for this section
            ranked_sec = sorted(
                prose_items,
                key=lambda sr: _salience_boost(sr[0]) + (0.25 if _classify_role(sr[0]) in {"definition", "mechanism", "evidence"} else 0.0),
                reverse=True,
            )
            take_n = 3 if len(member_lessons) == 1 else 1
            for s, r in ranked_sec[:take_n]:
                pt = f"{polish_grammar(s).rstrip('.')} ({_cite_label(r)})."
                norm_pt = re.sub(r"\W+", " ", pt.casefold()).strip()
                if norm_pt not in seen_summary and len(ch_summary_points) < 6:
                    seen_summary.add(norm_pt)
                    ch_summary_points.append(pt)

            for q in lesson.get("questions") or []:
                nq = q.strip()
                if nq and nq.casefold() not in seen_q and len(ch_questions) < 4:
                    seen_q.add(nq.casefold())
                    ch_questions.append(nq)

        if not ch_questions:
            ch_questions.append(
                f"In your own words, explain the core mechanisms behind {group['title']} and the evidence supporting them."
            )
        if len(ch_questions) < 2 and len(sections) > 1:
            ch_questions.append(
                f"How do {sections[0]['title']} and {sections[1]['title']} reinforce each other in practice?"
            )

        callout = ""
        if ch_callout_candidates:
            ch_callout_candidates.sort(key=lambda x: x[0], reverse=True)
            callout = clean_book_prose(ch_callout_candidates[0][1], group["title"])
        elif member_lessons:
            callout = clean_book_prose(member_lessons[0].get("study_point") or "", group["title"])

        flat_paragraphs = [p for sec in sections for p in sec["paragraphs"]]
        # Include cross-book quotes in raw grounding pool so chapter grounding reflects all cited claims.
        grounding = _grounding_overlap(flat_paragraphs, ch_raw_bodies, ch_source_titles)

        src_count = len(ch_source_titles)
        cross_note = ""
        if src_count > 1:
            listed = ", ".join(ch_source_titles[:6])
            if src_count > 6:
                listed += f", and {src_count - 6} more"
            cross_note = (
                f"Synthesized across {src_count} independent sources ({listed}), "
                f"preserving converging mechanisms and distinct perspectives."
            )

        if len(member_lessons) > 1:
            sec_names = ", ".join(s["title"] for s in sections[:4])
            if len(sections) > 4:
                sec_names += f", and {len(sections) - 4} more"
            subtitle = f"Integrated topics: {sec_names}"
        else:
            subtitle = (
                f"Core concepts: {', '.join(ch_keywords[:5])}"
                if ch_keywords
                else "Conceptual synthesis"
            )

        chapters.append({
            "chapter_no": ch_no,
            "kicker": group["kicker"],
            "title": group["title"],
            "subtitle": subtitle,
            "keywords": ch_keywords[:8],
            "action_contexts": ch_action_contexts,
            "grounding_score": grounding,
            "source_count": src_count,
            "sections": sections,
            "callout": callout,
            "summary_points": ch_summary_points,
            "questions": ch_questions,
            "citations": ch_cites,
            "paragraphs": flat_paragraphs,
            "cross_note": cross_note,
        })

    introduction = _build_introduction(project_name, source_rows, book_summaries, substantive_rows, chapters)
    conclusion = _build_conclusion(source_rows, rows_by_source)
    glossary = _build_glossary(book_summaries, chapters, substantive_rows)
    index_terms = _build_index(chapters, glossary)

    avg_grounding = (
        round(sum(ch["grounding_score"] for ch in chapters) / len(chapters), 3)
        if chapters
        else 1.0
    )

    word_chunks = list(introduction["paragraphs"])
    for ch in chapters:
        word_chunks.extend(ch["paragraphs"])
        word_chunks.extend(ch["summary_points"])
        if ch["callout"]:
            word_chunks.append(ch["callout"])
        for sec in ch["sections"]:
            for ex in sec["exercises"]:
                word_chunks.append(ex["body"])
            for ob in sec["from_other_books"]:
                word_chunks.append(ob["quote"])
    for p in conclusion["passages"]:
        word_chunks.append(p["text"])
    for g_item in glossary:
        word_chunks.append(g_item["definition"])
    total_words = sum(len(chunk.split()) for chunk in word_chunks)
    read_mins = max(1, round(total_words / 200)) if chapters else 0

    domain = detect_domain([project_name] + [s["title"] for s in sources_meta])
    subtitle = (
        f"A Unified {domain.title()} Textbook Synthesized Across {len(sources_meta)} Sources"
        if len(sources_meta) > 1
        else f"A Unified {domain.title()} Textbook from {sources_meta[0]['title']}"
    )

    return {
        "title": project_name,
        "subtitle": subtitle,
        "sources": sources_meta,
        "book_summaries": book_summaries,
        "introduction": introduction,
        "chapters": chapters,
        "conclusion": conclusion,
        "glossary": glossary,
        "index_terms": index_terms,
        "avg_grounding": avg_grounding,
        "total_words": total_words,
        "read_mins": read_mins,
    }
