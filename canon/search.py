"""Project-scoped retrieval, local generation and explicit Wikipedia imports."""
import http.client
import re
import ssl
import sys
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
from math import sqrt
from pathlib import Path
from unicodedata import normalize
from urllib.parse import quote

from flask import Blueprint, flash, redirect, render_template, request, url_for

from .db import Passage, add_source, db
from .generation import generate

bp = Blueprint("search", __name__)
STOP = set("a an the do how can what is are and or i in of to for does why who".split())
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
            features["#" + word[i:i+3]] += 1
    return features


def _norm(features):
    return sqrt(sum(n * n for n in features.values()))


def _rerank(candidates, query):
    """Fuse BM25 order and cosine order, retaining the original SQLite row fields."""
    if len(candidates) < 2:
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

    def fusion(item):
        rank, row = item
        return 1 / (10 + rank) + 1 / (10 + ranks[row["id"]])

    ranked = sorted(enumerate(candidates, 1), key=fusion, reverse=True)
    return [row for rank, row in ranked]


def retrieve(conn, project_id, query, limit=6):
    terms = list(dict.fromkeys(_words(query[:300])))[:16]
    if not terms or limit <= 0:
        return []
    match = " OR ".join(f'"{term}"' for term in terms)
    vector = _vector(terms)

    def candidates(web):
        rows = conn.execute(
            """SELECT p.*,s.title,s.kind,s.uri,bm25(passage_index,3,1) AS score
               FROM passage_index JOIN passages p ON passage_index.rowid=p.id
               JOIN sources s ON p.source_id=s.id
               WHERE passage_index MATCH ? AND s.project_id=? AND (s.kind='web')=?
               ORDER BY score,p.id LIMIT ?""",
            (match, project_id, web, 12 if web else 36),
        ).fetchall()
        return _rerank(rows, vector)

    local = candidates(False)
    if not conn.execute("SELECT 1 FROM sources WHERE project_id=? AND kind='web' LIMIT 1",
                        (project_id,)).fetchone():
        return local[:limit]

    # Keep book citations first. The optional model reads the first four hits, so
    # reserve a single slot there for web context when three or more book passages match.
    web = candidates(True)
    return (local[:3] + web[:1] + local[3:] + web[1:])[:limit]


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
        parser.feed(html[start:start+32768])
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
        return add_source(conn, project_id, kind="web", title=title, uri=uri,
                          digest=digest, page_count=1, passages=passages)


@bp.route("/projects/<int:pid>/search", methods=["GET", "POST"])
def find(pid):
    form = request.form if request.method == "POST" else request.args
    query = form.get("q", "").strip()[:300]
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
    hits = retrieve(db(), pid, query)
    answer = None
    if hits and request.method == "POST" and form.get("generate") and not error:
        answer = generate(query, hits)
    return render_template("search.html", q=query, hits=hits, answer=answer,
                           article=article[:100], error=error)
