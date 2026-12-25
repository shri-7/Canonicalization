# Knowledge Canon

Combine selected PDFs into one source-grounded textbook. Knowledge Canon compares topics across documents, keeps unique explanations and different claims, orders chapters using source evidence and produces a PDF with chapter-level references. It runs locally with Flask and SQLite. No paid service, model download or API key is required.

[Faculty demo and measurements](docs/TEXTBOOK_EVALUATION.md) · [Architecture and limitations](docs/TEXTBOOK_ARCHITECTURE.md) · [Optional services](docs/OPTIONAL_SERVICES.md)

## Quick start

Use Python 3.11–3.13 with SQLite FTS5. You need internet access for the initial installation.

Clone the repository and open its directory. If you already extracted the demo ZIP, open the directory containing `app.py` and continue with the setup for your operating system.

```sh
git clone https://github.com/shri-7/Canonicalization.git
cd Canonicalization
```

### macOS and Linux

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [Knowledge Canon](http://127.0.0.1:5050/) in your browser. Press Ctrl+C in the terminal to stop the server. On subsequent visits, run `.venv/bin/python app.py` on macOS or Linux, or `.\.venv\Scripts\python.exe app.py` on Windows.

## Model architecture

The default study edition is an **extractive** system. It selects and orders passages from your chosen documents. It generates no new explanations. A repeat build can reuse imported pages and the local index.

| Stage | How it works |
| --- | --- |
| Import | PDF text, bookmarks, page geometry and visuals become source blocks in SQLite. Optional local OCR handles scans. |
| Retrieval | SQLite FTS5 supports keyword search. The vector index uses 384-dimensional hash features by default when MiniLM is unavailable. Model identity, revision and preprocessing keep incompatible vectors separate. |
| Chapter assembly | The app restores paragraphs, groups concepts, checks for duplicates and preserves differing claims. Source statements about prerequisites guide reading order. |
| Study ranking | A TF-IDF and multinomial Naive Bayes classifier scores chapter membership on held-out pages. Separate similarity scores compare passages with chapter headings and other passages. The selector also considers page coverage, context and chapter length. |
| Publication | The app checks candidates against source blocks, fits the layout to the page budget, renders the PDF and checks text and page markers. SQLite stores the PDF, task timings and source decisions. |

The detailed ranking and PDF verification steps apply to Essential, Balanced and Detailed editions with at least 12 input pages. Search with an optional language model, cloud summaries and the full textbook use separate paths. See [reading length and LaTeX](#reading-length-and-latex) for the differences.

## Evaluation results

The December 2026 local checks passed **100 automated tests** on Python 3.13.12. The browser check used three synthetic PDFs and covered upload, selection, generation, preview, page navigation and download. External services were simulated in the test suite.

The Balanced benchmark used *A Mind for Numbers*, *Make It Stick*, *Ultralearning* and *Why Don’t Students Like School?*. The reference curriculum was excluded from generation. These private inputs and generated files are excluded from Git.

| Measurement | Result |
| --- | --- |
| Reading length | 1,182 input pages → 474 output pages (40.1%), target 473 |
| Source and PDF checks | 2,284 excerpts checked, zero detected text or page-marker mismatches, zero blank pages detected |
| Timing in one local run | 54.88 s for import plus 5.73 s for generation and verification, 60.61 s total |
| Chapter prediction | 972 held-out passages across 50 chapters. Accuracy 73.35%, macro precision 72.01%, macro recall 67.01%, macro F1 66.75% |
| Synthetic full textbook | 19 of 19 expected facts with correct citations, 36 of 36 blocks accounted for, 5 output pages |

On a separate ten-pair duplicate detection test, the app identified 2 of 5 duplicates and made no incorrect merges. Three paraphrases remained duplicated. See the [stress test](docs/TEXTBOOK_EVALUATION.md#harder-claim-pairs) for details.

The classifier previously scored 68.00% on the same development split. The updated score reflects tuning on these books. Independent books and human review are still needed to assess generalization, relevance and factual accuracy.

### Agreement with the reference curriculum

A positive means the source chapter or page was detected in the reference. The chapter comparison requires matches on at least two distinct pages. The page comparison covers 965 pages within numbered chapters.

| Unit | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chapter | 39 | 11 | 0 | 0 | 78.00% | 78.00% | 100.00% | 87.64% |
| Source page | 602 | 342 | 6 | 15 | 63.94% | 63.77% | 99.01% | 77.58% |

The edition included all 50 chapters, matching the always-include baseline. It covered 602 of the 608 source pages detected in the reference and included 342 additional pages. This shows broad coverage and limited selectivity. Text matching can miss paraphrases and cannot detect every omission or misleading excerpt.

## Check a guide against an existing curriculum

Keep the reference PDF out of the generation selection. After downloading the new PDF, run the following command with the original bookmarked inputs.

```sh
python -m tests.evaluate_guide reference.pdf guide.pdf source1.pdf source2.pdf --csv comparison.csv
```

Add `--training` to the command to reimport the inputs in a temporary library and evaluate the chapter classifier. Every fifth physical page in each document is held out before vocabulary fitting. The report includes accuracy and macro precision, recall and F1. It evaluates passage classification on those books. Use independent documents and reviewer labels to assess quality on new material.

The curriculum comparison unit is a numbered source chapter. A match requires a sequence of eight words unique to a source page, found on at least two distinct original pages per chapter. The evaluation prints a confusion matrix and metrics for one, two and three pages, plus an always-include baseline. Use two as the primary threshold. This measures overlap in chapter selection. It can miss paraphrases and cannot assess factuality, agreement between authors, or teaching quality. Review the CSV before drawing conclusions.

## Generate a unified textbook

1. Open **Library** and add searchable PDFs. You may also use Markdown or text notes. The limit is 100 MB per upload.
2. Check the books to combine. Optionally enter a title. Use the live page estimate to choose **Essential**, **Balanced** or **Detailed**. Choose **Generate Unified Textbook**.
3. Keep the server running. The generation bar shows the active task, each layout pass and the number of PDF pages checked. Expand the completed task list for timings. Task counts vary by reading length and layout passes. It reaches 100% when the PDF is saved. You can leave the page and return through **My books**.
4. Check warnings, chapter evidence, differing claims and the learning order. Expand a chapter to see individual blocks, their physical pages, figures and merge decisions.
5. Inspect the PDF preview. Use the arrows or enter a page number, zoom in, or choose **Open PDF** to use your browser’s PDF reader. Choose **Download PDF** to save the same file.

The Library first measures bytes uploaded. Once the server accepts the files, a second percentage tracks page processing and one final indexing and save step per file. Elapsed time per step can vary. The app retries interrupted status checks. After the upload finishes, refreshing the Library reconnects to an active import. Check the number added and any file warnings. Imports run in one local process and their status is temporary. After restarting the server, check the Library and retry any missing files.

Image-only pages use local Tesseract when available on your PATH. Without it, recoverable scans are retained as images. OCR text may be wrong. Diagrams are reproduced without generated interpretations. Some complicated layouts need manual review. Earlier imports have only their saved passages. To recover images from originals without deleting old sources, import the files in the separate demo library.

### Reading length and LaTeX

**Balanced** is the Library default. For selections of at least 12 pages it targets 40% of the total page count. **Essential** targets one third rounded up and **Detailed** targets one half rounded down. For example, 1,182 source pages give targets of 394, 473 and 591 pages. The A5 layout uses source paragraphs, original subheadings where recoverable, a linked contents list and related chapter links. A small page marker beside an excerpt points to its source PDF.

The app reuses the local index and checks each candidate passage against the original text blocks on its source page. It scores similarity to the chapter title and the other passages in that chapter. It also divides pages into five groups. For each group, it fits TF-IDF and multinomial Naive Bayes on the other groups, then predicts chapter membership using the passage and nearby text from its page. Pages scored by a model are excluded from that model's training data.

Each chapter gets a proportional word budget. The app favors coverage of different pages and tries to keep an example with its preceding explanation. It restores source order and adjusts the selection using the actual typeset page count for up to seven passes. It keeps the closest result, preferring one within the range. Sparse or highly illustrated inputs, repeated text and small chapters can miss the target.

Generation progress shows work milestones, not estimated time remaining. Completed tasks and timings stay available after a refresh. The app renders every study page to check for blank pages, then compares the ordered PDF text and page markers with the selected excerpts. A blank page stops publication. A text or marker mismatch is flagged for review in the report. A match checks fidelity to imported text. OCR errors, incorrect source claims and missing context still require human review.

No separate training command, model download, GPU or cloud account is required. The model is fitted in memory for each job. It does not train a generative language model. With too little text or more than 512 classes, page coverage and source order still work without the classifier. On numbered books the edition emphasizes text. Use Full textbook to review diagrams, omitted passages and other material. Source excerpts can lose context. Review the originals for important claims.

**Quick review** is an optional short format. Selections under 12 pages also use this layout for the three study lengths. It builds a linked contents page, selects excerpts and adds recall prompts where the source supports them. On slides it can include comparison tables, diagrams, explicit formulas and worked path costs for numeric trees. Page count depends on the material. Long books with numbered chapter bookmarks use local TF-IDF passage ranking and chapter pairing across books. Non-numbered material such as prefaces can be omitted. Compare the passages directly before treating a pairing as agreement. If you imported a book before this upgrade, existing text records may lack bookmarks. Test a fresh import in a separate library to preserve saved books.

**Concise excerpts** retrieves passages from each selected source and section, aiming for about a third of the eligible prose. Numbered steps, differing claims, figures, equations, short sections and tables can change the final length. A page count is never guaranteed. Check the chapter evidence for omitted and joined lines. Use **Full textbook** when completeness matters most.

Study editions and guide formats use the free Tectonic LaTeX engine if it is on PATH and its LaTeX resources are cached. The app runs Tectonic offline with untrusted input protections and falls back to the built-in PDF layout when unavailable. See **Processing details** in the generated book for the renderer used. The full edition uses the built-in layout. Existing downloads stay unchanged until you generate another book.

### Try the synthetic demonstration

Run the following commands from the activated environment. On Windows you can use `.\.venv\Scripts\python.exe` instead of `python`.

```sh
python -m tests.evaluate_textbook
python app.py --demo
```

Open [the isolated demo](http://127.0.0.1:5051/). Add all three PDFs in `output/pdf/synthetic/`. The evaluation also creates `output/pdf/unified-textbook.pdf` for offline use. The demonstration uses a separate local database in `instance/demo.sqlite3`. Use only synthetic documents when presenting it.

### Other reading tools

**Preview** shows a source summary. Expand **Short summaries and study books** for condensed excerpts from selected sources. **Summarize** selects one excerpt per detected chapter and **Create book** selects up to four. **Lessons → Course book** uses the earlier lesson compiler. These tools serve different reading needs from the comprehensive textbook.

## Explore your library

| Screen | What you can do |
| --- | --- |
| Library | Upload files, preview a source and choose which books to include. |
| Search | Find passages across your library, filter by source type or import an English Wikipedia article by title. |
| Lessons | Build a topic outline, review questions, open a course book covering all sources, or export flashcards as CSV and lessons as Markdown. |
| My books | Reopen a unified textbook, saved summary or study book, check a pending request and download a reading copy. |

Use the sun or moon button to switch themes. Your browser remembers the setting.

### Local and cloud processing

**Generate Unified Textbook** always runs locally. For short editions, **This device** is the default. Local summaries and study books use the text stored on your computer. **Cloud processing** is optional and requires a connected account. Selecting it checks availability. The app asks for consent before submitting a book request.

The cloud service receives numerical patterns derived from the selected text and returns sentence positions. Original files stay on your device. Those patterns can reveal repeated terms. Use local processing for sensitive material. A remote request may use your allowance and stays in your account until you remove it there. You can reopen a pending result in **My books** to check progress.

**Get an answer** is separate from book creation. It sends your question and up to four passages to an optional language model. Search and reading work without a model. Wikipedia imports send the article title to Wikipedia. A separately configured online search service may also receive queries and passage text.

See [optional service setup](docs/OPTIONAL_SERVICES.md) for connection instructions, privacy details and local model options.

## Your data

The app creates `instance/canon.sqlite3` automatically. No database server is required. Keep the app on localhost. Each installation has its own library. The app stores extracted text, visual crops, recoverable scans, search data and generated textbook PDFs locally. Allow space for images. Use one server process per database.

- **Upgrading** keeps earlier libraries separate. The newest one with content opens first. Expand **Other saved libraries** in Library to reach earlier books. Old reader links still work.
- **Removing a source** also removes textbooks, summaries and study books that depend on it. Download copies you want to keep first. Adding or removing a source resets the lesson outline.
- **Backing up** requires stopping the app and copying the entire `instance/` folder to a private location. Keep the original files separately. A fresh clone contains no personal library or credentials.

## Troubleshooting

| Symptom | What to try |
| --- | --- |
| A PDF has flagged pages | Inspect the page warnings and images. For better searchable text, enable local OCR before importing. |
| A file is too large | Split it into smaller files or upload fewer books at a time. |
| Cloud processing is unavailable | Choose **This device** or check your account and allowance, then select **Check again**. |
| The browser cannot connect | Keep the server running. If port 5050 is busy, run `python -m flask --app canon run --port 5051` in the activated environment and open [port 5051](http://127.0.0.1:5051/). |

## Testing

From the repository root, use the virtual environment’s Python interpreter.

```sh
python -m unittest discover -v
git diff --check
```

Tests use temporary SQLite databases and simulated external services. See the [database guide](docs/DATABASE.md) and [book evaluation checklist](docs/BOOK_EVALUATION.md) for additional checks.
