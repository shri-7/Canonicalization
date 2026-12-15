# Knowledge Canon

Knowledge Canon turns PDFs and notes into searchable passages, study books, summaries and flashcards. It runs in a browser on your computer. The default workflow needs no cloud account or paid API key.

## Quick start

Install Git and Python 3.11–3.13 with SQLite FTS5. You need internet access for the initial download and installation.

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

## Make your first study book

1. In **Library**, drag in a PDF, Markdown file or plain text file. You can add several files in one upload, up to 100 MB in total.
2. Choose **Preview** to inspect a book. Check the boxes next to the books you want to include.
3. Leave **This device** selected. Choose **Summarize** for one excerpt per detected chapter or **Create book** for up to four.
4. Open **My books** to read the result. Expand a passage to see its original page and surrounding text. Download the reading copy as a PDF or Markdown file.

The reader keeps the source evidence. The reading copy groups related passages into paragraphs and removes page labels and citation clutter. Automatic selection can miss context, especially in slide decks or books with inconsistent headings. Check the original passages before relying on a conclusion.

## Explore your library

| Screen | What you can do |
| --- | --- |
| Library | Upload files, preview a source and choose which books to include. |
| Search | Find passages across your library, filter by source type or import an English Wikipedia article by title. |
| Lessons | Build a topic outline, review questions, open a course book covering all sources, or export flashcards as CSV and lessons as Markdown. |
| My books | Reopen a saved summary or study book, check a pending request and download a reading copy. |

Use the sun or moon button to switch themes. Your browser remembers the setting.

### Local and cloud processing

**This device** is the default. Local summaries and study books use the text stored on your computer. **Cloud processing** is optional and requires a connected account. Selecting it checks availability. The app asks for consent before submitting a book request.

The cloud service receives numerical patterns derived from the selected text and returns sentence positions. Original files stay on your device. Those patterns can reveal repeated terms. Use local processing for sensitive material. A remote request may use your allowance and stays in your account until you remove it there. You can reopen a pending result in **My books** to check progress.

**Get an answer** is separate from book creation. It sends your question and up to four passages to an optional language model. Search and reading work without a model. Wikipedia imports send the article title to Wikipedia. A separately configured online search service may also receive queries and passage text.

See [optional service setup](docs/OPTIONAL_SERVICES.md) for connection instructions, privacy details and local model options.

## Your data

The app creates `instance/canon.sqlite3` automatically. No database server is required. Keep the app on localhost. Each installation has its own library.

- **Upgrading** keeps earlier libraries separate. The newest one with content opens first. Expand **Other saved libraries** in Library to reach earlier books. Old reader links still work.
- **Removing a source** also removes summaries and study books that depend on it. Download copies you want to keep first. Adding or removing a source resets the lesson outline.
- **Backing up** requires stopping the app and copying the entire `instance/` folder to a private location. Keep the original files separately. A fresh clone contains no personal library or credentials.

## Troubleshooting

| Symptom | What to try |
| --- | --- |
| A PDF has skipped pages | Check whether you can select its text. Use OCR for image-only scans before importing. |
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
