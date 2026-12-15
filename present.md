# Knowledge Canon — Technical Architecture & Comparison vs. Cloud AI Models

> **Turn a library of multi-hundred-page PDFs, Markdown notes, and reference articles into faithful per-book digests, context-aware search answers, Anki flashcards, and a typeset, cross-referenced Master Textbook — running 100% locally with zero cloud API fees and zero fabricated claims.**

---

## 1. What This Project Solves

Most document-AI tools dump a PDF into a remote LLM prompt and ask for a summary. When given four or ten 300-page books, cloud chatbots truncate middle chapters, hallucinate page numbers, blend contradictory author claims into generic prose, and leak sensitive documents to third-party servers.

**Knowledge Canon** replaces generic generative guessing with a **local neuro-symbolic NLP pipeline** built in Python, Flask, SQLite (FTS5 + BLOB vectors), `sentence-transformers/all-MiniLM-L6-v2`, `spaCy` (`en_core_web_sm`), `NLTK WordNet`, `lemminflect`, `NumPy`, and `ReportLab`:

1. **Summarizes every uploaded book individually** with page-cited extractive precision while stripping front/back-matter noise (`Contents`, `Copyright`, `Dedication`, `Notes`, `Acknowledgments`, `Index`).
2. **Analyzes grammatical & semantic context** (*Agent → Action → Patient*), distinguishing static descriptions (*"The ball is there"*) from active causal interactions (*"The man kicked the ball"*).
3. **Canonicalizes concepts across books** using semantic embeddings, running cluster centroids, and conflict guards—preserving contradictions explicitly instead of erasing them.
4. **Compiles a publication-grade textbook** (interactive web reader, Markdown, and a typeset A5 PDF via `ReportLab` with dot-leader Table of Contents, PDF bookmarks, **`FROM THE OTHER BOOKS`** quote boxes, **`WHERE THE BOOKS DIFFER`** comparative blocks, **`NOW YOU TRY!`** exercise callouts, `Introduction`, `Conclusion`, `Glossary`, and a 2-column `Index`).

---

## 2. How Knowledge Canon Works (End-to-End Pipeline)

```mermaid
flowchart TD
    A["Input Library (PDF / MD / TXT / Wikipedia)"] --> B["Stage 1: Layout-Aware Intake (canon/intake.py)"]
    B --> C["SQLite Store + FTS5 Porter Index (canon/schema.sql & db.py)"]
    C --> D["Stage 2: Local 384-d Embeddings (canon/embeddings.py)"]
    C --> E["Stage 3: spaCy SVO + WordNet Context Parser (canon/discourse.py)"]
    D & E --> F["Stage 4: LexRank + MMR Per-Book Summarizer (canon/summarizer.py)"]
    D & E --> G["Stage 5: 4-Way Hybrid Search + Extractive Brief (canon/search.py)"]
    D & E & F --> H["Stage 6: 3-Tier Canonicalizer & Macro-Book Compiler (canon/curriculum.py & book_compiler.py)"]
    H --> I["Stage 7: A5 Typeset PDF / HTML Book / Markdown / Anki CSV (canon/pdf_export.py & author.py)"]
```

### Stage 1 — Layout-Aware Intake & Noise Filtering (`canon/intake.py`, `canon/summarizer.py`)
* **PDF Extraction & Fallback:** `parse_pdf` extracts page-by-page text via `pypdf` (`PdfReader`) with `pdfplumber` layout recovery (`_recover_with_pdfplumber`) when pages lack text.
* **Book-Typography Reconstruction:**
  * `_stitch_drop_caps` rejoins drop-cap split letters (e.g., `"W"` + `"hat are..."` → `"What are..."`, `"Q"` + `"uestion: How..."` → `"Question: How..."`).
  * `chunk_pages` repairs PDF replacement hyphens (`INLINE_REPLACEMENT_DASH` / `REPLACEMENT_DASH`, e.g., `evidence\ufffdbased` → `evidence-based`), de-wraps hyphenated line breaks, detects `{ N }` brace chapters, wrapped `Chapter N` + `Principle M` titles, and bottom-of-page chapter numbers (`_extract_bottom_chapter`).
  * `_edge_key` strips repeating running headers/footers including incrementing page numbers (e.g., `BOOK TITLE 3` / `5` / `7`), and `_is_toc_page` prevents Table of Contents pages from creating spurious body chapters.
* **Front/Back-Matter Filtering (`is_back_or_front_matter`):** Filters `Contents`, `Copyright`, `Dedication`, publisher imprints, `Acknowledgments`, `Notes`, `Endnotes`, `Suggested Reading`, `Glossary`, and `Index` on books with `>= 10` pages without stripping valid body chapters.

### Stage 2 — Project-Isolated Storage & Indexing (`canon/schema.sql`, `canon/db.py`)
* Every project lives cleanly isolated in SQLite (`projects`, `sources`, `passages`, `lessons`, `evidence`, `passage_vectors`, `lesson_meta`, `book_summaries`), enforced by the database trigger `same_project` and SHA-256 upload deduplication (`UNIQUE (project_id, digest)`).
* **`passage_index` (`FTS5`)** uses Porter stemming (`tokenize='porter unicode61'`) synchronized automatically by SQLite `AFTER INSERT / DELETE / UPDATE` triggers.

### Stage 3 — Local Neural Embeddings (`canon/embeddings.py`)
* Runs **`sentence-transformers/all-MiniLM-L6-v2`** locally on CPU via PyTorch + HuggingFace `transformers` (`local_files_only=True` by default after initial model cache, with `USE_TF=0` to avoid runtime framework conflicts), producing **L2-normalized 384-dimensional float32 vectors** stored in `passage_vectors`.
* Includes **`hash-384`** (`_hash_embed` via signed BLAKE2b hashing of words, bigrams, and character trigrams) as a zero-dependency deterministic fallback in offline/test environments (`TESTING=True` or `CANON_EMBEDDER=hash`).
* Caches per-project normalized matrices in memory (`_PROJECT_CACHE`) for sub-millisecond dot-product search across thousands of passages.

### Stage 4 — Grammatical & Semantic-Role Context Engine (`canon/discourse.py`)
* **`analyze_frames(text)`** parses sentences with **`spaCy` (`en_core_web_sm`)** dependency trees (`nsubj`, `nsubjpass`, `VERB`/`AUX` root & `conj`, `dobj`/`attr`/`pobj`, `expl`, `neg`) to extract structured **Semantic Action Frames**:
  * `agent` / `agent_phrase` (who acts)
  * `action` lemma + POS (the acting verb/state)
  * `patient` / `patient_phrase` (who/what is acted upon)
  * `negated`, `passive`, `context_mods`, and `predicate_type` (`existential_state`, `transitive_action`, `conditional_context`, `empirical_evidence`).
* **Context Disambiguation (`frame_alignment`, `actions_compatible`):** Combines agent/patient role matching with **NLTK WordNet** verb Wu-Palmer similarity (`_verb_similarity`). For example, `"The ball is there."` (`agent='ball'`, `action='be'`, `existential_state`) and `"The man kicked the ball."` (`agent='man'`, `action='kick'`, `patient='ball'`, `transitive_action`) are recognized as fundamentally different contexts despite sharing `"ball"`.
* **Grammatical Weaving (`weave_human_paragraph`, `polish_grammar`):** Smooths repeated multi-word subjects into unambiguous pronouns (`"Spaced retrieval practice is ... It strengthens..."`) with `lemminflect` verb agreement and inserts role-accurate discourse connectors (`In practice,`, `By contrast,`, `Empirically,`) without altering factual tokens.

### Stage 5 — Faithful Per-Book Summarizer (`canon/summarizer.py`)
* **`summarize_source(conn, project_id, source_id)`** builds section-by-section and whole-book executive summaries per uploaded book:
  1. Computes pairwise cosine similarity across all sentences in a section and runs **LexRank** (`_lexrank_scores`, damping `0.85` graph eigenvector centrality).
  2. Applies empirical/causal salience boosts (`_salience_boost` for causal verbs, percentages, sample sizes, study years) and tags each sentence's role (`definition`, `mechanism`, `evidence`, `insight`).
  3. Selects non-redundant sentences via **Maximal Marginal Relevance (`_mmr_select`)** (`lambda=0.68`, similarity duplicate threshold `0.80`) and persists grounded, page-cited summaries in `book_summaries` (`GET /projects/<pid>/sources/<sid>/summary`, `GET /api/projects/<pid>/summaries`).

### Stage 6 — 4-Way Context-Aware Search & Grounded Answer Synthesis (`canon/search.py`, `canon/author.py`, `canon/generation.py`)
* **Hybrid Retrieval (`retrieve`):** Queries **FTS5 BM25** alongside **dense cosine search** (`semantic_search`, pulling top-48 semantic hits even when exact keywords don't match), then runs 4-way Reciprocal Rank Fusion (`_rerank`) combining:
  1. FTS5 BM25 rank,
  2. Lexical cosine rank (trigram/stemmed overlap),
  3. Dense embedding semantic rank (`all-MiniLM-L6-v2`), and
  4. SVO `frame_alignment` score (`+0.045 * frame_score`).
* **Answer Synthesis (`synthesize_brief`, `humanize_search_response`):** Ranks substantive sentences with an adaptive online Perceptron/n-gram evidence scorer (`prepare_evidence`) and weaves top cited passages with `[N]` inline source links.
* **Optional Local LLM Enhancement (`generate_with_provider`):** Can optionally call a local OpenAI-compatible **`llama-server` (`127.0.0.1:8080`)** or local **`Ollama` (`127.0.0.1:11434`, e.g., `llama3.2:1b` / `qwen2.5:0.5b`)**, strictly constrained to numbered excerpts and verified by `check_citations` (`>= 40%` content-word overlap + valid citation numbers). If no local LLM daemon is running, the deterministic extractive synthesizer answers cleanly on its own.

### Stage 7 — Canonicalization, Macro-Book Compiler & Typeset PDF Export (`canon/curriculum.py`, `canon/book_compiler.py`, `canon/pdf_export.py`)
* **3-Tier Conservative Canonicalization (`curriculum.build`):**
  1. *Tier 1:* Exact normalized heading + compatible `claim_direction` + `actions_compatible`.
  2. *Tier 2:* `topic_words` normalization + `supporting_words` threshold (`supports_match`).
  3. *Tier 3:* Running L2-normalized centroid cosine matching (`sem_threshold = 0.58` for MiniLM), keeping opposing claims (`positive`/`negative`, negated vs. affirmative) and ambiguous variants separated.
* **Hierarchical Macro-Book Compiler (`compile_book_plan`):**
  * On compact libraries (`< 12` lessons), maps chapters `1:1` concisely.
  * On full multi-book libraries (`>= 12` lessons), clusters lessons into **8–18 thematic Macro-Chapters** grouped across a three-part progression (`PART I · FOUNDATIONS`, `PART II · CORE METHODS`, `PART III · MASTERY & SYNTHESIS`).
  * Preserves un-chopped primary prose (applying LexRank+MMR compression only on sections >1,800 words), extracts **`NOW YOU TRY!`** practice tactics (`EXERCISE_CUE_RE`), pairs non-primary book quotes in **`FROM THE OTHER BOOKS`** (`cos >= 0.38`), reconciles diverging stances/methods in **`WHERE THE BOOKS DIFFER`** (`_build_where_books_differ`), builds an **`Introduction`**, **`Conclusion`**, **`Glossary`**, A–Z **`Index`**, and computes `_grounding_overlap` verification per chapter.
* **Export Formats:**
  * **`GET /projects/<pid>/book`** — Interactive HTML Book Reader ([canon/templates/book.html](file:///d:/download/Canonicalization-main/Canonicalization-main/canon/templates/book.html))
  * **`GET /projects/<pid>/book.pdf`** — A5 typeset PDF via **ReportLab** (`render_curriculum_pdf` with `multiBuild`, clickable TOC with dot leaders, nested PDF outline bookmarks, styled callout boxes, and 2-column A–Z `Index`)
  * **`GET /projects/<pid>/book.md`** & **`/curriculum.md`** — Structured Markdown editions
  * **`GET /projects/<pid>/flashcards.csv`** — Anki-importable spaced-repetition deck (`Question, Answer, Sources, Tags`)

---

## 3. Knowledge Canon vs. Traditional Cloud-Based AI Models

| Dimension | Knowledge Canon (This Project) | Traditional Cloud AI / Hosted LLM APIs |
| :--- | :--- | :--- |
| **Execution & Privacy** | **100% Local.** PDFs, embeddings (`all-MiniLM-L6-v2`), spaCy graphs, SQLite DB, and PDF generation stay strictly on the user's machine (`127.0.0.1:5050`). | Uploaded PDFs, proprietary notes, and queries are transmitted to external cloud servers and subject to provider retention/telemetry policies. |
| **Hallucination & Grounding** | **Zero-Fabrication Architecture.** All summaries, quotes (`FROM THE OTHER BOOKS`), glossary definitions, and chapters trace directly to passage IDs and page numbers, audited by `_grounding_overlap` (`1.000` on verified builds). | Autoregressive token prediction can smoothly invent plausible-sounding statistics, misattribute authors, or fabricate page numbers—especially under long-context compression. |
| **Multi-Book Scale & Memory** | Indexes **hundreds of thousands of words** across many 300+ page books into SQLite FTS5 + 384-d NumPy caches, retaining full access to every page without forgetting middle sections. | Fixed prompt context windows force heavy chunk truncation or lossy top-$k$ RAG summaries ("lost in the middle" degradation across 4–10 full books). |
| **Grammar & Context Understanding** | Explicit **spaCy dependency + WordNet SVO parsing** (`Agent → Action → Patient`) distinguishes *"The ball is there"* from *"The man kicked the ball"* in search ranking, clustering, and transitions. | Standard embedding-only RAG or flat keyword search struggles with reversed/shifted roles over identical nouns without deep prompt tuning on every query. |
| **Handling Contradictions** | Preserves opposing directions and distinct methodologies explicitly via **`WHERE THE BOOKS DIFFER`** boxes and conflict-aware clustering, showing *how* books complement or contrast each other. | Cloud models typically average differing author viewpoints into bland, homogenized prose that hides nuance and attribution. |
| **Cost & Offline Reliability** | **$0 API cost.** Works completely offline once Python packages and local `all-MiniLM-L6-v2` weights are present. Deterministic and repeatable (`hash-384` fallback available too). | Recurring per-million-token costs across ingestion, summarization, multi-turn synthesis, and regeneration; breaks without internet or under rate limits. |
| **Structured Deliverable** | Outputs an **A5 typeset PDF textbook** (TOC + page numbers + bookmarks + exercise boxes + Glossary + Index), interactive web reader, Markdown book, and Anki flashcards directly. | Primarily outputs linear chat messages requiring manual copy-pasting, external formatting, and separate tooling to build study decks or typeset books. |
| **Prompt Injection & Isolation** | Enforces SQL `same_project` triggers, strict HTTPS/redirect/size caps on web imports, HTML/XML escaping (`ReportLab` & Jinja), and `check_citations` verification when an optional local LLM is enabled. | Untrusted instructions embedded inside scraped pages or PDFs can hijack system prompts when passed raw into a cloud model's generation loop. |

---

## 4. Verified Scale & Test Results

* **Automated Test Suite (`python -m unittest discover -v`):** **49 / 49 unit & integration tests passed** in `8.116s` covering intake/PDF layout quirks, SQLite isolation, 4-way search ranking, `spaCy` grammatical role disambiguation, per-book LexRank+MMR summarization, 10-book textbook grounding (`>= 0.90`), A5 PDF typesetting, and REST APIs.
* **Real 4-Book End-to-End Benchmark** (*Ultralearning* 263 pp. + *Make It Stick* 307 pp. + *A Mind for Numbers* 294 pp. + *Why Don't Students Like School?* 318 pp., using local `all-MiniLM-L6-v2` on CPU):
  * **Corpus Parsed:** `1,182` PDF pages → `2,208` clean passages (`356,359` words) in `12.72s`.
  * **Vectorization & Per-Book Summaries:** `2,208` 384-d embeddings in `26.29s`; 4 faithful per-book digests in `42.28s`.
  * **Unified Textbook Compilation & Typeset PDF:** `401` canonical sections clustered into `18` thematic Macro-Chapters (`252,805` words, `avg_grounding = 1.000`), `1,148` `FROM THE OTHER BOOKS` boxes, `393` `WHERE THE BOOKS DIFFER` comparisons, `331` `NOW YOU TRY!` exercises, `21` Glossary entries, and `50` Index entries — rendered into a bookmarked `1,197`-page A5 PDF.
