# Unified textbook architecture

## Research question

How can a local system remove repeated material from several books while keeping unique content, conflicting evidence and a defensible reading order? A summary optimizes for brevity. A question-driven retriever ranks a subset of passages. This compiler considers the full selected block inventory, records the destination of each block and lets the reader audit its decisions. The experiment is about coverage, traceability and conservative consolidation. It makes no claim of research novelty or superiority to a language model.

## Data flow

```mermaid
flowchart TD
  A[Selected local PDFs] --> B[Physical pages and layout]
  B --> C[Text, sections, crops and warnings]
  C --> D[SQLite content blocks]
  D --> E[Search chunks and compatible vectors]
  E --> F[Corroborate heading variants]
  D --> F
  F --> G[Conservative equivalence and conflict checks]
  G --> H[Prerequisite graph and separate parts]
  H --> I[Extractive chapter plan]
  I --> J[ReportLab PDF and source notes]
  I --> K[Block ledger and learning order]
  J --> L[Local library]
  K --> L
```

## Four review areas

These are suggested ownership boundaries for review. They do not assert who authored the work.

| Review area | Modules | What to inspect |
| --- | --- | --- |
| 1. Document intelligence | `documents.py`, `intake.py` | Physical page accounting, columns, OCR warnings, crop fidelity and original text |
| 2. Indexing and duplicate evidence | `embeddings.py`, `search.py`, equivalence rules in `canonical.py` | Model identity, window coverage, stale data, false merges and missed paraphrases |
| 3. Concept organization | `canonical.py` | Topic variants, qualifications, graph rules, independent parts and cycles |
| 4. Integration and evaluation | `textbooks.py`, `textbook_pdf.py`, templates and tests | Selection boundaries, durable results, visible warnings, layout and gold labels |

### 1. Input and evidence

The existing Flask upload route checks the digest within the current library. PyPDF establishes the physical page count. pdfplumber reads words, font sizes and page coordinates. The layout rule looks for a repeated central gutter, detects ruled tables and uses heading, line-spacing and punctuation cues. PDFium renders selected areas. A fallback uses PyPDF when layout analysis fails or disagrees about page count. The reader attempts a page image for an unreadable scan and records failures. Files without any recoverable material are rejected visibly.

SQLite stores the source filename, page number, warning and timings in `document_pages`. `content_blocks` keeps ordered typed content, parent heading and section, extracted and whitespace-normalized text, available coordinates and image bytes. Image-only pages keep a rendered scan. The external Tesseract command, if present, runs locally with a timeout and produces unverified labels or text. Scans are printed from the source image. Figure captions remain adjacent in source order, with a directly following matching caption attached during export. Surrounding blocks remain accessible in the report.

Rich PDF passages are derived within blocks using sentences and a 220-word search budget. `block_chunks` records offsets in normalized text. The original textbook block is never cut down to this search window. Text notes, old imports and degraded PDF reads have less structure. Previous imports are reconstructed from saved passages with explicit warnings. Old missing visuals cannot be recovered from those passages.

### 2. Vector identity and retrieval

Startup adds revision and preprocessing columns to older vector tables. Old rows with unknown identity are recomputed on demand. SQLite caches each vector with the model name, revision, dimensions and preprocessing identifier. A content edit invalidates the corresponding row. Indexing runs through every batch. A MiniLM failure triggers a full compatible hash index including any early neural batches. A search query and its matrix use the same space. MiniLM pools all tokenizer overflow windows at 256 tokens. The hash vector uses signed word, bigram and character trigram features. It has no learned semantics.

FTS5, lexical cosine, dense ranks and action-frame alignment remain in search. A dense-only hit receives no artificial BM25 rank. Ranked retrieval never limits textbook input. The default pipeline is local. A separately configured search service must report its model revision and preprocessing version. Changing between remote and local modes can force reindexing because one vector is stored per passage.

### 3. Canonicalization and order

The compiler groups normalized headings and simple nominal alternations. It isolates generic headings by source. Headings with an introduction or fundamentals modifier need matching body trigrams, with vector agreement allowed as secondary evidence. This is an indexed candidate rule, without a global passage similarity matrix.

Within a concept and section, exact whitespace-normalized repetitions and restricted definition-marker variants can merge. Short ambiguous fragments, formulas, lists, code and tables receive extra protection. Rendered image bytes use SHA-256. Merged rows point to retained IDs. All supporting source pages appear in the notes. Different numbers or negations with a shared lexical frame trigger comparison labels. Other differences remain in the text even when the check misses them. No score certifies truth.

The directed graph uses explicit prerequisite phrases, definitions referenced elsewhere and repeated adjacent ordering in at least two books. Each edge retains its triggering block and rule. Shared heading terms and mentions can connect a part without asserting direction. Disconnected components become separate parts. Strongly connected components collapse for topological sorting. Cyclic groups and unconstrained ties use stable source title, digest, physical page and block order. Each concept becomes a chapter. Detected subsections use source labels with fresh numbering.

### Reading length and grounding

The Library defaults to a concise view. The existing full mode remains available. The compiler detects slide decks by repeated large type and top-of-page headings. It groups recurring slide titles, restores wrapped lines and suppresses agenda material and probable background artwork. These are layout heuristics. Pages with unusual templates and full-page figures need review.

The concise pass ranks original passages per source and section using TF-IDF unigrams and bigrams against the topic, with bonuses for definitions, cautions and examples. It budgets about one third of the prose while protecting detected conflicts, prerequisites and numbered steps. Some illustrations in consecutive slide sequences are omitted. Every joined or abridged block remains in the local report. This is extractive retrieval. It cannot eliminate selection bias or source errors, and a short version can miss context.

The concise edition attempts local Tectonic compilation with escaped text, fixed asset names, cached packages, a timeout and untrusted mode. ReportLab provides the fallback. For technical notation inspect the original image or page. The app does not automatically verify calculations.

### 4. Publication and storage

A single local worker processes jobs serially. The report polls actual recorded stages. On restart the single-process entry point marks interrupted jobs failed. `textbooks` holds job state, title, backend and final PDF. `textbook_sources` pins selected IDs. `book_edges`, `book_ledger` and `book_timings` are published transactionally with PDF bytes. Source deletion invalidates dependent books. The report checks the library before serving text, visuals or files.

ReportLab builds a numbered contents page, linked chapters, paragraphs, source crops, captions and per-chapter notes. Equations and ruled tables are usually images, so copying their contents from the exported PDF may fail. The report exposes their extracted text. The existing source preview, short study ranking, lessons, course compiler, search and optional cloud features remain distinct.

## Boundaries

- Layout rules are heuristic. Multi-column regions, mixed scripts, line art, running headers, nested headings, split tables and complex math may need human review. Crops preserve the rendered appearance at bounded resolution, not the original image stream. Part boundaries and concept grouping may be too broad or too narrow.
- An incorrectly detected heading can affect ordering or omit body text from the reading copy. Inspect the structural rows. Full part, chapter, section and subsection trees from arbitrary authors are not reconstructed reliably.
- Exact and restricted definition matching favor retaining ambiguous material. Free paraphrases may repeat. Contradictions are flagged for review without adjudication. No cross-encoder, trained entailment model, vision-language model or fine-tuning was added.
- The upload request performs extraction, optional OCR and indexing synchronously. PDF assembly and export run in the background. Images, full reports and PDF generation consume memory. Large textbooks, GPU throughput and simultaneous multi-user use have no benchmark here.
- Only the selected books contribute to the PDF. The library-wide local index can also refresh older passages. Use a single local process per database. No external service is needed for the textbook.
