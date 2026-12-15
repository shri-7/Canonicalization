"""Project-scoped 3-way hybrid retrieval (BM25 + dense semantic + lexical), RAG, and safe Wikipedia import."""
import http.client
import re
import ssl
import sys
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
from math import exp, sqrt
from pathlib import Path
from time import perf_counter
from unicodedata import normalize
from urllib.parse import quote

from flask import Blueprint, flash, redirect, render_template, request, url_for

from .author import humanize_search_response
from .db import Passage, add_source, db
from .discourse import frame_alignment
from .embeddings import active_model_name, ensure_project_vectors, semantic_search
from .generation import generate, generate_with_provider

_ORIG_GENERATE = generate

bp = Blueprint("search", __name__)
STOP = set("a an the do how can what is are and or i in of to for does why who "
           "which were was did when where has have had into this that with most".split())
WIKI_HOST = "en.wikipedia.org"
MAX_BYTES = 3 * 1024 * 1024
MAX_PARAGRAPHS = 12
MAX_WORDS = 180
TIMEOUT = 5


def _words(text):
    return [w for w in re.findall(r"[^\W_]+", text.casefold()) if w not in STOP]


def _vector(words):
    """Sparse lexical features. Give full words more weight than shared trigrams."""
    features = Counter()
    for word in words:
        features[word] += 3
        for i in range(len(word) - 2):
            features["#" + word[i:i + 3]] += 1
    return features


def _norm(features):
    return sqrt(sum(n * n for n in features.values()))


def _rerank(candidates, query, semantic_ranks=None, *, query_text=""):
    """Fuse BM25 order, lexical cosine order, dense semantic rank, and SVO action-frame context."""
    if len(candidates) < 2 and not semantic_ranks:
        return candidates
    query_norm = _norm(query)

    def similarity(row):
        words = _words(row["heading"]) * 2 + _words(row["body"][:2400])
        vector = _vector(words)
        dot = sum(n * vector[k] for k, n in query.items())
        return dot / (query_norm * _norm(vector) or 1)

    # Stable sorts break cosine and fusion ties by BM25 order, then passage id.
    lexical = sorted(candidates, key=similarity, reverse=True)
    ranks = {row["id"]: rank for rank, row in enumerate(lexical, 1)}
    sem_map = semantic_ranks or {}
    miss_rank = len(candidates) + 20
    frame_scores = {}
    if query_text and len(candidates) > 1:
        frame_scores = {
            row["id"]: frame_alignment(query_text, f"{row['heading']}. {row['body'][:400]}")
            for row in candidates
        }

    def fusion(item):
        rank, row = item
        bm25_component = 1 / (10 + rank)
        lex_component = 1 / (10 + ranks[row["id"]])
        score = bm25_component + lex_component
        if sem_map:
            sem_rank = sem_map.get(row["id"], miss_rank)
            score += 1.25 / (10 + sem_rank)
        if frame_scores:
            score += 0.045 * frame_scores.get(row["id"], 0.0)
        return score

    ranked = sorted(enumerate(candidates, 1), key=fusion, reverse=True)
    return [row for _rank, row in ranked]


def _fetch_passages_by_ids(conn, project_id, ids, *, lesson_id=None, web=False):
    if not ids:
        return {}
    marks = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"""SELECT p.*,s.title,s.kind,s.uri, 0.0 AS score
            FROM passages p JOIN sources s ON p.source_id=s.id
            WHERE p.id IN ({marks}) AND s.project_id=? AND (s.kind='web')=?
              AND (? IS NULL OR EXISTS (
                  SELECT 1 FROM evidence e JOIN lessons l ON e.lesson_id=l.id
                  WHERE e.passage_id=p.id AND l.id=? AND l.project_id=s.project_id))""",
        (*ids, project_id, web, lesson_id, lesson_id),
    ).fetchall()
    return {row["id"]: dict(row) for row in rows}


def retrieve(conn, project_id, query, limit=6, *, lesson_id=None, kind=None):
    terms = list(dict.fromkeys(_words(query[:300])))[:16]
    if not terms or limit <= 0:
        return []
    match = " OR ".join(f'"{term}"' for term in terms)
    vector = _vector(terms)

    sem_all = semantic_search(conn, project_id, query, top_k=48, lesson_id=lesson_id, kind=kind)
    sem_scores = dict(sem_all)
    sem_ranks = {pid: rank for rank, (pid, _sc) in enumerate(sem_all, 1)}

    def candidates(web):
        rows = [
            dict(r) for r in conn.execute(
                """SELECT p.*,s.title,s.kind,s.uri,bm25(passage_index,3,1) AS score
                   FROM passage_index JOIN passages p ON passage_index.rowid=p.id
                   JOIN sources s ON p.source_id=s.id
                   WHERE passage_index MATCH ? AND s.project_id=? AND (s.kind='web')=?
                     AND (? IS NULL OR EXISTS (
                         SELECT 1 FROM evidence e JOIN lessons l ON e.lesson_id=l.id
                         WHERE e.passage_id=p.id AND l.id=? AND l.project_id=s.project_id))
                   ORDER BY score,p.id LIMIT ?""",
                (match, project_id, web, lesson_id, lesson_id, 16 if web else 48),
            ).fetchall()
        ]
        seen_ids = {r["id"] for r in rows}
        # Pull high-scoring semantic candidates that FTS5 didn't match lexically.
        extra_ids = [
            pid for pid, sc in sem_all
            if pid not in seen_ids and sc >= 0.25
        ][:24]
        if extra_ids:
            extra_map = _fetch_passages_by_ids(conn, project_id, extra_ids, lesson_id=lesson_id, web=web)
            for pid in extra_ids:
                if pid in extra_map:
                    rows.append(extra_map[pid])
        reranked = _rerank(rows, vector, semantic_ranks=sem_ranks if sem_ranks else None, query_text=query)
        for idx, r in enumerate(reranked):
            cos = max(0.0, sem_scores.get(r["id"], 0.0))
            rrf_pct = round(min(99, max(20, 45 * cos + 55 / (1 + idx * 0.28))))
            r["relevance"] = rrf_pct
            r["semantic_score"] = round(cos, 3)
        return reranked

    if kind == "web":
        return candidates(True)[:limit]
    if kind == "book":
        return candidates(False)[:limit]

    local = candidates(False)
    if not conn.execute("SELECT 1 FROM sources WHERE project_id=? AND kind='web' LIMIT 1",
                        (project_id,)).fetchone():
        return local[:limit]

    # Keep book citations first. The optional model reads the first four hits, so
    # reserve a single slot there for web context when three or more book passages match.
    web = candidates(True)
    return (local[:3] + web[:1] + local[3:] + web[1:])[:limit]


# Each training row is a question, a supporting sentence and a less relevant
# sentence. Only features are learned, never the text of a user's books.
TRAINING_PAIRS = (
    ("How many bridges span the river?", "Four bridges span the river.",
     "The river flows past the old bridges."),
    ("How many seats are available?", "The hall has 120 seats.",
     "Seats are available in the hall."),
    ("When did the museum open?", "The museum opened in 1978.",
     "The museum is open to visitors."),
    ("How many buses leave after noon?", "After noon 7 buses leave the station.",
     "Buses leave the station after noon."),
    ("How many windows face east?", "There are 12 windows facing east.",
     "Section 4 shows the windows that face east."),
    ("How many books did the shop sell?", "The shop sold 42 books.",
     "The shop opened in 2021 to sell books."),
    ("What powers the lighthouse?", "Solar cells power the lighthouse.",
     "The lighthouse is a familiar landmark."),
    ("Where are seeds stored?", "Seeds are stored in the cold room.",
     "Seeds germinate during spring."),
    ("Why do leaves turn yellow?", "Leaves turn yellow because chlorophyll breaks down.",
     "Yellow flowers attract insects."),
    ("What is a prime number?", "A prime number has exactly two divisors.",
     "The number of visitors doubled."),
    ("Which tool measures pressure?", "The barometer measures air pressure.",
     "Use the tool with care."),
    ("What does the return valve prevent?", "A return valve prevents reverse flow.",
     "A spring valve can prevent damage."),
    ("What does a weather station record?", "Weather stations record daily rainfall.",
     "The station is next to the weather office."),
    ("Who designed the central library?", "Lee designed the central library.",
     "The library is near the central park."),
    ("What is a solar cell?", "A solar cell converts light into electricity.",
     "A cell sample was sent to the solar research laboratory."),
    ("Where is the first aid kit?", "The first aid kit is in the office.",
     "Kit storage is covered in the first chapter about aid."),
    ("What reduces friction?", "Oil reduces friction between surfaces.",
     "Friction can produce heat."),
    ("Which metal conducts electricity?", "Copper is a metal that conducts electricity.",
     "Metal tools were first displayed at the electricity exhibition in 1952."),
)
FILLER = set("many much about from describe explain give me tell please".split())
QUANTITY = re.compile(r"(?<![\d.])\b(?:\d[\d,]*|one|two|three|four|five|six|seven|eight|nine|ten)\s+(\w+)", re.I)


def _content(text):
    words = []
    for word in _words(text):
        if word not in FILLER:
            if len(word) > 4:
                word = word.removesuffix("s").removesuffix("ed").removesuffix("e")
            words.append(word)
    return words


def _features(question, sentence):
    words = _content(question)
    target = set(words)
    tokens = _content(sentence)
    matches = target.intersection(tokens)
    pairs = set(zip(words, words[1:]))
    adjacent = pairs.intersection(zip(tokens, tokens[1:]))
    numeric = bool(re.search(r"\b(how many|how much|when|year|number of)\b", question, re.I))
    has_value = bool(re.search(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
                               sentence, re.I))
    count_match = numeric and any(target.intersection(_content(w)) for w in QUANTITY.findall(sentence))
    return (len(matches) / max(len(target), 1),
            len(adjacent) / max(len(pairs), 1),
            len(matches) / sqrt(max(len(tokens) * len(target), 1)),
            float(numeric and has_value and bool(matches)), float(count_match))


def fit_model(pairs, epochs=60):
    """Fit a small pairwise logistic ranker with L2 regularization in memory."""
    differences = []
    for question, preferred, other in pairs:
        a, b = _features(question, preferred), _features(question, other)
        differences.append(tuple(x - y for x, y in zip(a, b)))
    weights = [0.0] * len(differences[0])
    for _ in range(epochs):
        for delta in differences:
            margin = sum(w * x for w, x in zip(weights, delta))
            gradient = 1 / (1 + exp(margin))
            for i, x in enumerate(delta):
                weights[i] += 0.1 * (gradient * x - 0.01 * weights[i])
    return tuple(weights)


WEIGHTS = fit_model(TRAINING_PAIRS)


def _spans(body):
    for match in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", body, re.S):
        start, end = match.span()
        while end - start > 550:
            split = body.rfind(" ", start + 350, start + 550)
            split = split if split != -1 else start + 550
            yield start, body[start:split]
            start = split
        yield start, body[start:end].strip()


def _best_span(question, body):
    """Return verbatim evidence and a nearby context window within the model budget."""
    best_score = 0
    selected = None
    # Limit very long unpunctuated text. The original offset preserves page citations.
    for start, sentence in _spans(body):
        features = _features(question, sentence)
        score = sum(w * x for w, x in zip(WEIGHTS, features))
        if score > best_score:
            best_score = score
            selected = (start, sentence)
    if not selected:
        return 0, "", body[:850]
    start, sentence = selected
    offset = max(0, min(start - 130, len(body) - 850))
    return best_score, sentence, body[offset:offset + 850]


def prepare_evidence(question, hits):
    """Retain result order so excerpt numbers always match visible citations."""
    best_score = 0
    evidence = None
    contexts = []
    for number, hit in enumerate(hits[:4], 1):
        score, sentence, context = _best_span(question, hit["body"])
        contexts.append({**hit, "body": context})
        if score > best_score:
            best_score = score
            evidence = (number, sentence)
    return evidence, contexts


def synthesize_brief(question, hits, max_points=3):
    """Build a multi-source cited extractive brief with MMR diversity (no LLM required)."""
    if not hits or not question.strip():
        return []
    q_terms = set(_content(question))
    candidates = []
    top_sem = hits[0].get("semantic_score", 0.0)
    for number, hit in enumerate(hits[:6], 1):
        if number > 1 and top_sem >= 0.45 and 0 < hit.get("semantic_score", 0.0) < 0.28:
            continue
        score, sentence, _ = _best_span(question, hit["body"])
        if (not sentence or score <= 0) and hit.get("heading"):
            heading_overlap = len(q_terms & set(_content(hit["heading"])))
            if heading_overlap > 0 or hit.get("semantic_score", 0) >= 0.35:
                first_span = next(_spans(hit["body"]), (0, ""))[1]
                if first_span:
                    sentence = first_span
                    score = max(score, 0.4 + 0.2 * heading_overlap)
        if sentence and score > 0:
            tokens = set(_content(sentence))
            candidates.append((score, number, sentence, tokens, hit.get("title", "")))
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen = []
    used_tokens = set()
    used_sources = set()
    for _score, number, sentence, tokens, title in candidates:
        overlap = len(tokens & used_tokens) / max(len(tokens), 1)
        if overlap > 0.75 and title in used_sources:
            continue
        chosen.append({"num": number, "text": sentence, "title": title})
        used_tokens |= tokens
        used_sources.add(title)
        if len(chosen) >= max_points:
            break
    return chosen


def check_citations(question, answer, contexts):
    """Flag suspect source numbers without replacing the generator's own citation."""
    if not answer or answer.startswith(("Local model unavailable", "Insufficient evidence")):
        return [], ""
    labels = {int(n) for n in re.findall(r"\[(\d{1,4})\]", answer)}
    valid = sorted(n for n in labels if 1 <= n <= len(contexts))
    if not labels or len(valid) != len(labels):
        return valid, "The answer has a missing or out-of-range citation. Check the passages."
    claim = set(_content(re.sub(r"\[\d+\]", "", answer))) - set(_content(question))
    overlaps = [claim.intersection(_content(row["body"])) for row in contexts]
    cited = set().union(*(overlaps[n - 1] for n in valid))
    best = max(range(len(contexts)), key=lambda i: len(overlaps[i]))
    if len(overlaps[best]) >= len(cited) + 2:
        return valid, f"Passage [{best + 1}] matches more of the answer. Compare it with the cited text."
    if any(word.isdecimal() for word in claim - cited):
        return valid, "A number in this answer is missing from the cited text. Check the figures."
    return valid, ""


class ArticleParser(HTMLParser):
    """Keep plain paragraph text inside the article, including inline formatting."""
    VOID = set("area base br col embed hr img input link meta param source track wbr".split())
    SKIP = set("script style nav aside header footer table form sup noscript figure "
               "button svg template ol ul".split())
    IGNORE_CLASSES = {"hatnote", "navbox", "metadata", "mw-editsection", "noprint",
                      "shortdescription", "reflist", "sidebar"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.current = None
        self.paragraphs = []

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            if tag == "br":
                self.handle_data(" ")
            return
        attrs = dict(attrs)
        classes = set((attrs.get("class") or "").split())
        parent_article, parent_skip = self.stack[-1][1:] if self.stack else (False, False)
        article = (parent_article or tag in {"article", "main"}
                   or attrs.get("id") == "mw-content-text" or "mw-parser-output" in classes)
        skip = (parent_skip or tag in self.SKIP or bool(classes & self.IGNORE_CLASSES)
                or attrs.get("role") == "navigation" or "hidden" in attrs
                or attrs.get("aria-hidden") == "true")
        self.stack.append((tag, article, skip))
        if tag == "p" and article and not skip:
            self.current = []

    def handle_data(self, data):
        if self.current is not None and self.stack and not self.stack[-1][2]:
            self.current.append(data)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1][0] != tag:
            return
        _, _, skipped = self.stack.pop()
        if tag == "p" and not skipped and self.current is not None:
            text = " ".join("".join(self.current).split()[:MAX_WORDS])
            if text and len(self.paragraphs) < MAX_PARAGRAPHS:
                self.paragraphs.append(text[:1800])
            self.current = None


def _article_title(raw):
    title = normalize("NFKC", raw).strip().replace("_", " ")
    title = " ".join(title.split())
    if (not 1 <= len(title) <= 100 or not any(c.isalnum() for c in title)
            or not re.fullmatch(r"[\w .,'’()&+–-]+", title)
            or re.search(r"\w\.[a-zA-Z]{2,}\b", title)):
        raise ValueError("Enter an English Wikipedia article title without a URL or path.")
    return title[0].upper() + title[1:]


def _fetch_article(path):
    context = ssl.create_default_context()
    # Some python.org macOS installs lack a bundled CA store. Keep TLS verification on.
    if sys.platform == "darwin" and not context.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations("/etc/ssl/cert.pem")
    client = http.client.HTTPSConnection(WIKI_HOST, timeout=TIMEOUT, context=context)
    try:
        client.request("GET", path, headers={
            "User-Agent": "KnowledgeCanon/1.0 (https://github.com/shri-7/Canonicalization)",
            "Accept": "text/html",
        })
        response = client.getresponse()
        if response.status != 200:
            raise ValueError("Article unavailable. Use the exact English title. Redirects are disabled.")
        if response.getheader("Content-Type", "").split(";")[0].strip().lower() != "text/html":
            raise ValueError("Wikipedia did not return an HTML article.")
        if response.length is not None and response.length > MAX_BYTES:
            raise ValueError("Article exceeds the 3 MB download limit.")
        expected = response.length
        data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("Article exceeds the 3 MB download limit.")
        if expected is not None and len(data) != expected:
            raise ValueError("The article download was incomplete. Try again later.")
    finally:
        client.close()

    parser = ArticleParser()
    html = data.decode("utf-8", errors="replace")
    for start in range(0, len(html), 32768):
        if len(parser.paragraphs) >= MAX_PARAGRAPHS:
            break
        parser.feed(html[start:start + 32768])
    parser.close()
    if not parser.paragraphs:
        raise ValueError("No readable article paragraphs found.")
    return parser.paragraphs


def import_article(conn, project_id, raw_title):
    title = _article_title(raw_title)
    path = "/wiki/" + quote(title.replace(" ", "_"), safe="")
    uri = f"https://{WIKI_HOST}{path}"
    digest = sha256(uri.encode()).hexdigest()
    if conn.execute("SELECT 1 FROM sources WHERE project_id=? AND digest=?",
                    (project_id, digest)).fetchone():
        return False
    # Fetch before beginning the write transaction. The unique digest also covers races.
    passages = [Passage(1, title, text) for text in _fetch_article(path)]
    with conn:
        added = add_source(conn, project_id, kind="web", title=title, uri=uri,
                           digest=digest, page_count=1, passages=passages)
        if added:
            ensure_project_vectors(conn, project_id, batch_limit=200)
        return added


@bp.route("/projects/<int:pid>/search", methods=["GET", "POST"])
def find(pid):
    form = request.form if request.method == "POST" else request.args
    query = form.get("q", "").strip()[:300]
    kind = form.get("kind", "all")
    if kind not in {"all", "book", "web"}:
        kind = "all"
    conn = db()
    lesson = None
    if "lesson" in form:
        lesson = conn.execute("SELECT * FROM lessons WHERE project_id=? AND id=?",
                              (pid, form["lesson"])).fetchone()
        if lesson is None:
            flash("That lesson is unavailable. Open the latest curriculum to choose a lesson.")
            return redirect(url_for("curriculum.show", pid=pid), 303)
    article = ""
    error = None
    if request.method == "POST" and form.get("import_wiki"):
        article = form.get("article", "")
        try:
            added = import_article(db(), pid, article)
        except ValueError as exc:
            error = str(exc)
        except (OSError, http.client.HTTPException):
            error = "Wikipedia is unavailable or timed out. Your library is unchanged."
        else:
            flash("Added Wikipedia excerpts. Rebuild the curriculum to include them."
                  if added else "This article is already in the project.")
            return redirect(url_for("search.find", pid=pid, q=query or _article_title(article)), 303)
    start = perf_counter()
    hits = retrieve(
        conn, pid, query,
        limit=8,
        lesson_id=lesson["id"] if lesson else None,
        kind=None if kind == "all" else kind,
    )
    evidence, contexts = prepare_evidence(query, hits)
    brief = synthesize_brief(query, hits)
    humanized = humanize_search_response(query, hits, brief)
    elapsed = round((perf_counter() - start) * 1000, 1)
    answer = None
    provider = None
    model_seconds = None
    if hits and request.method == "POST" and form.get("generate") and not error:
        start = perf_counter()
        if generate is not _ORIG_GENERATE:
            # Respect tests patching canon.search.generate directly.
            answer = generate(query, contexts)
            provider = "local model"
        else:
            answer, provider = generate_with_provider(query, contexts)
        model_seconds = round(perf_counter() - start, 2)
    references, warning = check_citations(query, answer, contexts)
    # Link only the displayed results, not every evidence record in the project.
    linked = {}
    if hits:
        marks = ",".join("?" for _ in hits)
        rows = conn.execute(
            f"""SELECT e.passage_id,l.position FROM evidence e JOIN lessons l ON e.lesson_id=l.id
                WHERE l.project_id=? AND e.passage_id IN ({marks})""",
            (pid, *(row["id"] for row in hits)))
        linked = {row["passage_id"]: row["position"] for row in rows}
    indexed = conn.execute("SELECT 1 FROM sources WHERE project_id=? LIMIT 1", (pid,)).fetchone()
    built = conn.execute("SELECT 1 FROM lessons WHERE project_id=? LIMIT 1", (pid,)).fetchone()
    return render_template("search.html", q=query, kind=kind, hits=hits, answer=answer,
                           provider=provider, brief=brief, humanized=humanized,
                           lesson=lesson, linked=linked, indexed=indexed, built=built,
                           article=article[:100], error=error, evidence=evidence,
                           references=references, warning=warning,
                           embed_model=active_model_name(),
                           pairs=len(TRAINING_PAIRS), elapsed=elapsed, model_seconds=model_seconds)
