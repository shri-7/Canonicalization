"""Grammatical & Semantic-Role Context Engine using spaCy dependency parsing, WordNet, and lemminflect."""
from functools import lru_cache
import os
import re

from nltk.corpus import wordnet as wn

_NLP = None
_LEMMA_INFLECT = None
_FRAME_CACHE = {}
_FRAME_CACHE_MAX = 16384

STATE_LEMMAS = {"be", "exist", "remain", "seem", "appear", "mean", "represent", "consist", "contain", "define"}
EMPIRICAL_LEMMAS = {"show", "find", "demonstrate", "reveal", "observe", "measure", "test", "report", "indicate", "confirm"}
QUANT_RE = re.compile(r"\b(?:\d+(?:\.\d+)?\s*(?:percent|%)|[12]\d{3}\b|\d+\s+(?:students|participants|trials|weeks|days|years|percent))\b", re.I)


def _load_nlp():
    """Lazily load spaCy en_core_web_sm (fast CPU tagger/parser with NER disabled for speed)."""
    global _NLP
    if _NLP is False:
        return None
    if _NLP is not None:
        return _NLP
    try:
        import spacy
        _NLP = spacy.load("en_core_web_sm", disable=["ner"])
    except Exception:
        _NLP = False
        return None
    return _NLP


def _inflect_verb(lemma, tag):
    """Inflect an English verb lemma accurately using lemminflect with clean fallback."""
    global _LEMMA_INFLECT
    if _LEMMA_INFLECT is None:
        try:
            import lemminflect
            _LEMMA_INFLECT = lemminflect.getInflection
        except Exception:
            _LEMMA_INFLECT = False
    if _LEMMA_INFLECT:
        forms = _LEMMA_INFLECT(lemma, tag=tag)
        if forms:
            return forms[0]
    return lemma


def _phrase_head_and_text(token):
    """Extract a clean minimal noun/predicate phrase anchored on token (excluding trailing relative clauses)."""
    parts = []
    for child in sorted([token, *[c for c in token.children if c.dep_ in {"det", "amod", "compound", "poss", "nummod"}]], key=lambda t: t.i):
        parts.append(child.text)
    return " ".join(parts), token.lemma_.casefold()


def _fast_regex_frames(text):
    """Fallback SVO frame extraction when spaCy is unavailable or disabled."""
    """Approximate simple subject/verb/object clauses when no parser is installed."""
    frames = []
    copulas = {"is", "are", "was", "were", "be", "am"}
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        tokens = re.findall(r"[a-z]+", sentence.casefold())
        words = [w for w in tokens if w not in {"the", "a", "an"}]
        if not words:
            continue
        pivot = next((i for i, w in enumerate(words[1:5], 1)
                      if w in copulas or w.endswith(("ed", "ens", "izes", "ces", "tes"))), 1)
        agent = words[pivot-1]
        verb = words[pivot] if pivot < len(words) else ""
        state = verb in copulas
        obj = []
        for word in words[pivot+1:]:
            if word in {"with", "at", "on", "in", "across", "from", "toward", "by", "to"}:
                break
            obj.append(word)
        frames.append({
            "sentence": sentence, "agent": agent, "agent_phrase": " ".join(words[:pivot]),
            "agent_plural": agent.endswith("s"), "action": "be" if state else verb.removesuffix("ed"),
            "action_pos": "VERB", "patient": obj[-1] if obj and not state else "",
            "patient_phrase": " ".join(obj) if not state else "", "context_mods": (),
            "negated": any(w in {"no", "not", "never", "neither", "cannot"} for w in words),
            "passive": False, "predicate_type": "existential_state" if state else "transitive_action",
            "has_clause_root": bool(verb),
        })
    return frames


def _frames_from_doc(doc, clean):
    frames = []
    for sent in doc.sents:
        root = sent.root
        predicates = [root] + [c for c in root.children if c.dep_ == "conj" and c.pos_ in {"VERB", "AUX"}]
        for pred in predicates:
            children = list(pred.children)
            negated = any(c.dep_ == "neg" or c.lemma_.casefold() in {"no", "never", "neither"} for c in children)
            subj = next((c for c in children if c.dep_ in {"nsubj", "nsubjpass", "csubj"}), None)
            expl = next((c for c in children if c.dep_ == "expl"), None)
            passive = any(c.dep_ in {"nsubjpass", "auxpass"} for c in children)
            obj = next((c for c in children if c.dep_ in {"dobj", "obj", "attr", "oprd", "acomp"}), None)
            if obj is None:
                for prep in children:
                    if prep.dep_ in {"prep", "agent"}:
                        pobj = next((gc for gc in prep.children if gc.dep_ == "pobj"), None)
                        if pobj is not None:
                            obj = pobj
                            break

            mods = []
            for c in children:
                if c.dep_ in {"advmod", "npadvmod"} and c.lemma_.casefold() not in {"not", "never", "also", "then"}:
                    mods.append(c.lemma_.casefold())
                elif c.dep_ == "prep":
                    pobj = next((gc for gc in c.children if gc.dep_ == "pobj"), None)
                    if pobj is not None:
                        mods.append(f"{c.lemma_.casefold()}:{pobj.lemma_.casefold()}")

            has_clause_root = pred.pos_ in {"VERB", "AUX"}
            action = pred.lemma_.casefold() if has_clause_root else ""
            if expl is not None and subj is None and obj is not None:
                subj = obj
                obj = None

            agent_phrase, agent_lemma = _phrase_head_and_text(subj) if subj is not None else ("", "")
            agent_plural = bool(subj is not None and ("Plur" in subj.morph.get("Number") or subj.tag_ in {"NNS", "NNPS"}))
            patient_phrase, patient_lemma = _phrase_head_and_text(obj) if obj is not None else ("", "")

            if passive and agent_lemma and not patient_lemma:
                by_agent = next(
                    (next((gc for gc in c.children if gc.dep_ == "pobj"), None)
                     for c in children if c.dep_ == "agent"),
                    None,
                )
                patient_lemma = agent_lemma
                patient_phrase = agent_phrase
                if by_agent is not None:
                    agent_phrase, agent_lemma = _phrase_head_and_text(by_agent)
                else:
                    agent_phrase, agent_lemma = "", ""

            has_cond = any(c.dep_ in {"advcl", "mark"} and c.lemma_.casefold() in {"if", "when", "while", "although", "whereas", "unless"} for c in sent)
            if QUANT_RE.search(sent.text) or action in EMPIRICAL_LEMMAS:
                ptype = "empirical_evidence"
            elif has_cond:
                ptype = "conditional_context"
            elif action in STATE_LEMMAS and (not obj or obj.dep_ in {"attr", "acomp"} or any(m in {"there", "here"} for m in mods)):
                ptype = "existential_state"
            else:
                ptype = "transitive_action"

            frames.append({
                "sentence": sent.text.strip(),
                "agent": agent_lemma,
                "agent_phrase": agent_phrase,
                "agent_plural": agent_plural,
                "action": action,
                "action_pos": pred.pos_,
                "patient": patient_lemma,
                "patient_phrase": patient_phrase,
                "context_mods": tuple(mods[:4]),
                "negated": negated,
                "passive": passive,
                "predicate_type": ptype,
                "has_clause_root": has_clause_root,
            })
    return tuple(frames or _fast_regex_frames(clean))


def _cache_frames(key, val):
    if len(_FRAME_CACHE) >= _FRAME_CACHE_MAX:
        _FRAME_CACHE.clear()
    _FRAME_CACHE[key] = val


def prewarm_frames(texts):
    """Batch-parse unique sentences using spaCy nlp.pipe for faster CPU throughput."""
    if os.environ.get("CANON_DISABLE_SPACY") == "1":
        return
    nlp = _load_nlp()
    if nlp is None:
        return
    todo = []
    seen = set()
    for raw in texts:
        clean = " ".join((raw or "").split())
        if clean and clean not in _FRAME_CACHE and clean not in seen:
            seen.add(clean)
            todo.append(clean)
    if not todo:
        return
    for clean, doc in zip(todo, nlp.pipe([t[:1500] for t in todo], batch_size=64)):
        _cache_frames(clean, _frames_from_doc(doc, clean))


def analyze_frames(text):
    """Parse sentence(s) into structured grammatical & semantic action frames.

    Example contrast:
      - 'The ball is there.' -> agent='ball', action='be', patient='', mods=('there',), type='existential_state'
      - 'The man kicked the ball.' -> agent='man', action='kick', patient='ball', type='transitive_action'
    """
    clean = " ".join((text or "").split())
    if not clean:
        return ()
    cached = _FRAME_CACHE.get(clean)
    if cached is not None:
        return cached
    if os.environ.get("CANON_DISABLE_SPACY") == "1":
        res = tuple(_fast_regex_frames(clean))
        _cache_frames(clean, res)
        return res

    nlp = _load_nlp()
    if nlp is None:
        res = tuple(_fast_regex_frames(clean))
        _cache_frames(clean, res)
        return res

    res = _frames_from_doc(nlp(clean[:1500]), clean)
    _cache_frames(clean, res)
    return res


@lru_cache(maxsize=2048)
def _verb_similarity(v1, v2):
    """Compare two verb lemmas via WordNet semantic similarity (cached for speed)."""
    if not v1 or not v2:
        return 0.0
    if v1 == v2:
        return 1.0
    if {v1, v2} <= STATE_LEMMAS:
        return 0.75
    if (v1 in STATE_LEMMAS) != (v2 in STATE_LEMMAS):
        return 0.0
    try:
        s1 = wn.synsets(v1, pos=wn.VERB)[:2]
        s2 = wn.synsets(v2, pos=wn.VERB)[:2]
        best = 0.0
        for a in s1:
            for b in s2:
                sim = a.wup_similarity(b)
                if sim and sim > best:
                    best = sim
        return float(best)
    except Exception:
        return 0.0


def frame_alignment(query_text, passage_text):
    """Score grammatical agent-action-patient & predicate-type context alignment in [0, 1].

    High when query and passage match on acting verbs and entity roles
    (e.g. 'man kicked the ball' matches 'The man kicked the red ball across the field'
    far more strongly than 'The ball is there').
    Returns a small negative adjustment (-0.25) when nouns match only under opposing or purely static vs kinetic roles.
    """
    q_frames = analyze_frames(query_text)
    p_frames = analyze_frames(passage_text)
    if not q_frames or not p_frames:
        return 0.0

    best_score = -1.0
    for qf in q_frames:
        q_entities = {e for e in (qf["agent"], qf["patient"]) if e}
        for pf in p_frames:
            p_entities = {e for e in (pf["agent"], pf["patient"]) if e}
            score = 0.0

            # Role-faithful agent and patient matching
            if qf["agent"] and qf["agent"] == pf["agent"]:
                score += 0.30
            if qf["patient"] and qf["patient"] == pf["patient"]:
                score += 0.30
            # Reversed roles (e.g. "dog bit man" vs "man bit dog") get penalized relative to aligned roles.
            if qf["agent"] and qf["patient"] and qf["agent"] == pf["patient"] and qf["patient"] == pf["agent"]:
                score -= 0.35
            elif q_entities and p_entities and (q_entities & p_entities):
                score += 0.12

            # Action / predicate similarity (e.g. "kick" vs "kick" = 1.0; "kick" vs "be" = 0.0)
            v_sim = _verb_similarity(qf["action"], pf["action"])
            if qf["action"] and pf["action"]:
                if v_sim >= 0.70:
                    score += 0.35 * v_sim
                elif qf["predicate_type"] != pf["predicate_type"] and (
                    {qf["predicate_type"], pf["predicate_type"]} == {"existential_state", "transitive_action"}
                ):
                    # Shared noun only, completely different static vs action context ("ball is there" vs "man kicked the ball")
                    score -= 0.25

            # Negation / modality mismatch guard
            if qf["negated"] != pf["negated"]:
                score -= 0.25

            if score > best_score:
                best_score = score

    return round(max(-0.35, min(1.0, best_score)), 4)


def actions_compatible(heading_a, text_a, heading_b, text_b):
    """Guard canonical lesson merging when shared nouns operate in incompatible grammatical roles."""
    fa = analyze_frames(f"{heading_a}. {text_a[:320]}")
    fb = analyze_frames(f"{heading_b}. {text_b[:320]}")
    if not fa or not fb:
        return True
    # Pick primary action frames from body (skip bare title fragment if body frame exists)
    body_a = [f for f in fa[1:] if f["action"]] or list(fa)
    body_b = [f for f in fb[1:] if f["action"]] or list(fb)
    for x in body_a[:2]:
        for y in body_b[:2]:
            if x["negated"] != y["negated"] and x["agent"] == y["agent"] and _verb_similarity(x["action"], y["action"]) >= 0.65:
                return False
            # Reject inverted actor-patient claims ("teacher tests students" vs "students test teacher")
            if x["agent"] and x["patient"] and x["agent"] == y["patient"] and x["patient"] == y["agent"]:
                return False
            # Reject state-subject shifted into object under a different actor ("ball is there" vs "man kicked the ball")
            if x["predicate_type"] == "existential_state" and y["predicate_type"] == "transitive_action":
                if x["agent"] and y["patient"] == x["agent"] and y["agent"] != x["agent"]:
                    return False
            if y["predicate_type"] == "existential_state" and x["predicate_type"] == "transitive_action":
                if y["agent"] and x["patient"] == y["agent"] and x["agent"] != y["agent"]:
                    return False
    return True


def polish_grammar(sentence):
    """Normalize typography, terminal punctuation, and balanced quotes/spacing without changing facts."""
    s = " ".join((sentence or "").split()).strip()
    if not s:
        return ""
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    if s[0].islower():
        s = s[0].upper() + s[1:]
    if s[-1] not in ".!?…":
        s += "."
    return s


def weave_human_paragraph(sentences):
    """Synthesize a smooth, author-edited paragraph across verified sentences using dependency grammar.

    Applies natural anaphora reduction when adjacent sentences repeat the exact multi-word
    subject phrase and adds context-sensitive grammatical transitions without altering facts.
    """
    if not sentences:
        return ""
    out = []
    prev_agent = ""
    prev_phrase = ""
    prev_plural = False
    prev_type = ""
    prev_neg = False

    for idx, raw in enumerate(sentences):
        s = polish_grammar(raw)
        if not s:
            continue
        frames = analyze_frames(s)
        f = frames[0] if frames else None

        matched_prefix = (
            idx > 0
            and prev_phrase
            and len(prev_phrase.split()) >= 2
            and not s.lower().startswith(("it ", "they ", "this ", "these "))
            and s.lower().startswith(prev_phrase.lower() + " ")
        )
        cur_phrase = (f["agent_phrase"].strip() if f else "") or (prev_phrase if matched_prefix else "")

        if idx > 0 and (matched_prefix or (f and f["has_clause_root"])):
            # 1) Smooth repetitive multi-word subject noun phrases with unambiguous pronoun ("It" / "They")
            if matched_prefix and (
                not f or not f["agent_phrase"] or f["agent_phrase"].strip().casefold() == prev_phrase.casefold()
            ):
                is_plural = f["agent_plural"] if (f and f["agent_phrase"]) else prev_plural
                pron = "They" if is_plural else "It"
                rest = s[len(prev_phrase):].lstrip()
                first_w = rest.split(" ", 1)[0] if rest else ""
                if pron == "It" and first_w.lower() == "are":
                    rest = "is" + rest[3:]
                elif pron == "They" and first_w.lower() == "is":
                    rest = "are" + rest[2:]
                s = f"{pron} {rest}"
            elif f and f["has_clause_root"]:
                # 2) Add subtle authorial transitions on discourse shifts (preserving grounding cleanly)
                if f["negated"] != prev_neg and not re.match(r"^(?:However|By contrast|Yet|Conversely|Instead)\b", s, re.I):
                    s = f"By contrast, {s[0].lower() + s[1:]}" if len(s) > 1 and not s[:2].isupper() else s
                elif (
                    prev_type == "existential_state"
                    and f["predicate_type"] == "transitive_action"
                    and not re.match(r"^(?:In practice|Specifically|When|For example)\b", s, re.I)
                ):
                    s = f"In practice, {s[0].lower() + s[1:]}" if len(s) > 1 and not s[:2].isupper() else s
                elif (
                    prev_type != "empirical_evidence"
                    and f["predicate_type"] == "empirical_evidence"
                    and not re.match(r"^(?:Empiric\w*|Research|Stud(?:y|ies)|Trials?|Experiment\w*|Data|For example|In fact)\b", s, re.I)
                ):
                    s = f"Empirically, {s[0].lower() + s[1:]}" if len(s) > 1 and not s[:2].isupper() else s

            if f:
                prev_agent = f["agent"] or prev_agent
                prev_phrase = cur_phrase or prev_phrase
                prev_plural = f["agent_plural"] if f["agent_phrase"] else prev_plural
                prev_type = f["predicate_type"]
                prev_neg = f["negated"]
        elif f:
            prev_agent = f["agent"]
            prev_phrase = f["agent_phrase"].strip()
            prev_plural = f["agent_plural"]
            prev_type = f["predicate_type"]
            prev_neg = f["negated"]

        out.append(s)
    return " ".join(out)
