# Faculty demonstration and evaluation

## Two-minute demonstration

1. With the normal Python environment active, run `python -m tests.evaluate_textbook`, then `python app.py --demo`. Open [the demo library](http://127.0.0.1:5051/). This database is separate from your everyday library.
2. If empty, upload the three PDFs from `output/pdf/synthetic/`. Select **Applied Learning**, **Optimization** and **Field Notes**. Select **Full textbook**, enter **Learning Systems & Biology** and choose **Generate Unified Textbook**. Use **My books** to reopen an existing run.
3. Show the processing report. Explain that the compiler can account for a scan even without OCR. Expand **Gradient Descent** to inspect the repeated definition, both trial outcomes, both learning rates and the original diagram.
4. Open **Learning order**. Follow the two explicit prerequisite statements to explain why Derivatives comes first. Pollination forms an independent second part.
5. Choose **Download PDF**. Use the contents to find chapter 2. Point to the equation, the plotted steps, the table and the chapter notes. The two numbers and opposite claims remain attributed to their respective sources. If the server is unavailable, use the already generated `output/pdf/unified-textbook.pdf`.

### Suggested explanation for faculty

A summary picks a few important lines. Our experiment asks whether multiple books can be consolidated without losing their distinct contributions. Every extracted block gets a recorded decision. We merge a restricted set of repeated claims, keep uncertainty visible and use source statements to justify reading order. The book is assembled locally from source material. This makes the decisions auditable, but factual accuracy still depends on the sources and extraction.

## Audit and changes

The starting checkout matched `origin/main` at `6fd7098`. It was clean. The baseline passed 67 tests in 3.510 seconds. Source preview used the per-book summarizer. Short editions sampled up to 384 candidates per chapter and selected one or four excerpts. Lessons used the separate cross-source course compiler. The new primary workflow bypasses both ranking limits.

The earlier embedding function could return hash features while the storage caller still wrote the MiniLM identifier. Indexing could stop after one batch, passage inputs were truncated and the matrix cache could miss changed rows. The updated implementation validates identity, dimensions, preprocessing and model revision, batches to completion and reloads indexed vectors from SQLite. Search keeps FTS5, lexical and semantic ranking and action-frame alignment.

## Measurements from the synthetic test

Recorded on an Apple M4, 10 logical CPU cores, 16 GiB memory, macOS arm64, Python 3.13.12. Hash-384 ran on CPU. No model download, cloud processing or live OCR was used. These are small, designed examples and include cases used during development. They provide no estimate of general accuracy on academic books.

Run `python -m unittest discover -v` for the full suite. Run `python -m tests.evaluate_textbook` to regenerate the three inputs, exercise Flask using a temporary SQLite database and inspect the PDF with PyPDF. Inputs and labels are defined in [the synthetic fixture](../tests/textbook_fixture.py). [The evaluator](../tests/evaluate_textbook.py) reads the chapter notes and compares them with expected title and page pairs independently of the ledger.

| Check | Observed | Denominator or interpretation |
| --- | --- | --- |
| Page inventory | 6/6 | Three synthetic books with two physical pages each |
| Searchable pages | 5/6 | One scan preserved visually without a transcript |
| Block accounting | 36/36 | 26 retained, 4 merged, 6 structural, 0 failed or pending |
| Unique textual facts | 19/19 | Predeclared strings present in the PDF body after whitespace normalization |
| Citation completeness | 19/19 | Expected textual facts carrying a chapter note marker |
| Citation correctness | 19/19 | Cited facts with exactly the expected set of titles and physical pages |
| Duplicate prose | 2 true positives, 0 false positives, 0 misses | One exact repetition and one definition variant. Precision and recall both 2/2 |
| Concept assignment | 6 correct, 6 predicted, 6 expected | Page-to-concept labels. Micro precision, recall and F1 each 1.00 on this fixture only |
| Prerequisites | 2/2 | Expected directed edges present and in the correct order |
| Differing claims | 4/4 | Both trial values and the opposing convergence statements remained in the PDF |
| Visual retention | 2/2 distinct visuals | One repeated chart and one image-only field sketch. Two more PDF image objects reproduce a table and equation |
| Output | 5 pages, 4 chapters, 2 parts | A contents page and one page per chapter. One source subsection was renumbered |
| Shuffled uploads | Same chapter order and 19/19 citations | Original order and reverse order tested |

The ledger counts decisions against extracted blocks. It cannot measure information missed by extraction. The 19-fact check excludes diagram interpretation and equation transcription. The concept metric checks six simple page labels, not open-domain semantic clustering. Source citations point to the original material, without certifying its truth.

### Harder claim pairs

A separate ten-pair stress test deliberately includes free paraphrases, altered units, different quantities, negation, modality and reversed roles. The conservative rule gave 2 true positives, 5 true negatives, 0 false positives and 3 false negatives. Precision was 2/2, recall was 2/5 and F1 was 4/7 (57.1%). Evaporation, queue order and triangle paraphrases remained duplicated. This is the clearest limitation of the current approach. Prefer keeping them over deleting a distinct fact. These cases are synthetic development checks, without a held-out benchmark or comparison against a proprietary system.

### Timing

One instrumented local test-client run took **91.31 ms** for upload and **64.09 ms** for generation and download. These are individual measurements. Do not extrapolate them to a full course library.

| Stage | Elapsed ms |
| --- | ---: |
| Layout and text extraction within pages | 15.980 |
| Rendering visual content | 66.465 |
| OCR | Disabled |
| Import indexing | 1.145 |
| Cached index check | 0.049 |
| Concept grouping | 0.467 |
| Duplicate checks | 0.244 |
| Dependency ordering | 0.699 |
| Ledger assembly | 0.005 |
| PDF layout and export | 58.780 |

Stage timers exclude some parsing, request, SQL and response overhead. The browser test used the real background worker on localhost. The first upload took 228 ms and the first click-to-report took 873 ms. After reloading the final build, generating from those cached imports took 904 ms to display the ready report. Browser timings include polling and rendering. The browser download matched the evaluation PDF in extracted text and all four image payloads.

## Validation and remaining risks

- All 81 automated tests passed in 4.510 seconds in the recorded run. The 14 additional tests cover selection isolation, repeat uploads, images, visual authorization, HTML escaping, lost layout recovery, mixed scans, mocked OCR, columns, cycles, a 410-statement chapter, a 1,025-passage index, migration, fallback and failed exports.
- The live desktop and mobile-width checks covered upload, selection, title, asynchronous results, image inspection, download, saved books, search, summaries, short books, lessons, flashcards, Markdown and course PDF. No private source was used for scoring. The existing database retained all 5 library records, 11 sources, 587 passages, 254 lessons and 9 editions. Integrity and foreign key checks passed.
- Initial tests exposed a page-count mismatch between extractors. The first PDF missed a prerequisite with terminal punctuation and stranded a reference on a new page. The fallback, token matching and layout were corrected and retested. Rendered inspection confirmed readable margins, figure and caption placement, table, formula, scan, references and contents. The Derivatives chapter has substantial white space because its source contains just two sentences.
- Genuine MiniLM inference, cloud GPU operation, real Tesseract recognition, advanced diagram interpretation, complex multilingual books, commercial-scale throughput and human-rated factual accuracy remain unverified. See [architecture and limitations](TEXTBOOK_ARCHITECTURE.md).

## Changelog and file inventory

This local revision adds the unified workflow and page ledger, repairs vector identity and full-batch indexing, retains images and differing claims, and adds the reproducible faculty demo. Existing source summaries, short editions and lesson exports remain available.

| Area | New or updated files |
| --- | --- |
| Startup and database | `app.py`, `canon/__init__.py`, `canon/db.py`, `canon/schema.sql` |
| Ingestion | `canon/intake.py`, `canon/documents.py` |
| Index and retrieval | `canon/embeddings.py`, `canon/search.py`, `kaggle/gpu_worker.py` |
| Textbook and history | `canon/canonical.py`, `canon/textbooks.py`, `canon/textbook_pdf.py`, `canon/editions.py` |
| Interface | `canon/static/theme.css`, `canon/static/workspace.js`, `canon/templates/library.html`, `canon/templates/editions.html`, `canon/templates/search.html`, `canon/templates/textbook.html` |
| Verification | `tests/textbook_fixture.py`, `tests/evaluate_textbook.py`, `tests/test_textbook.py` |
| Documentation | `README.md`, `docs/BOOK_EVALUATION.md`, `docs/DATABASE.md`, `docs/OPTIONAL_SERVICES.md`, `docs/TEXTBOOK_ARCHITECTURE.md`, `docs/TEXTBOOK_EVALUATION.md` |
