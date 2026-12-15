# Knowledge Canon

Use **Library** to upload PDFs, Markdown or plain text. Check the books to include and choose **Summarize selected** for a brief overview or **Generate book** for a longer study edition. Select **This device** for the default offline workflow. **My books** keeps the results, citations, PDF and Markdown downloads. Each entry points into your local SQLite library. Removing a source removes editions that depend on it.

[Clone and run](#clone-and-run) · [Kaggle setup](#optional-kaggle-gpu) · [Tester checklist](docs/BOOK_EVALUATION.md) · [Database](docs/DATABASE.md) · [Tasks](https://github.com/shri-7/Canonicalization/issues)

## Optional Kaggle GPU

After the local setup, stop the app and use the project environment. Run the following once, then sign in with your own Kaggle account in the browser.

```sh
python -m pip install -r requirements-kaggle.txt
kaggle auth login
```

Start with `python app.py` and open the app on localhost. The app reads the signed-in username from the CLI and checks GPU quota in the background. Open **My books → Kaggle → Refresh connection** after signing in or changing accounts. Credentials stay with the CLI. The interface starts in dark mode. The sun or moon button saves your preference in the browser.

1. Select books, choose **Kaggle**, review the disclosure and confirm. A private notebook processes numeric chapter features and returns sentence positions. The desktop keeps source text, headings, citations and exports local. The numeric features still encode patterns of term reuse. Choose local processing for sensitive content.
2. Open **My books** to check a run. The reader refreshes every 20 seconds while open. On restart, reopen it to fetch results. Kaggle may queue or reject jobs depending on GPU eligibility and quota. An available quota does not guarantee GPU access. The notebook requests a T4 and uses Kaggle CPU if CUDA is unavailable. Use **Check hardware on Kaggle** on a completed run to retrieve the device report. Failed book runs can be repeated locally. Remove remote notebooks separately from your Kaggle account when finished.
3. For a separate training test, open **My books → Kaggle → Run private test**. This trains a small pairwise sentence ranker on 12 built-in examples and evaluates 6 held-out examples. It does not fine-tune an LLM, train on uploaded books or change the active search model.

The batch workflow uses the [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md). The older tunnel worker in `kaggle/` is independent. Leave `CANON_EMBED_URL` and `CANON_LLM_URL` unset for local search and indexing. Configuring those services separately may send raw text and queries off device.

## Team assignments

| Member | Work | Branch | Instructions |
|---|---|---|---|
| 1 · @karthik-g2003 | Clean pages, identify headings, preserve page citations | `codex/intake` | [Prompt 1](docs/tasks/1-intake.md) · [#1](https://github.com/shri-7/Canonicalization/issues/1) |
| 2 · @shri-7 | Hybrid search, local RAG, optional web evidence | `codex/search` | [Prompt 2](docs/tasks/2-search.md) · [#2](https://github.com/shri-7/Canonicalization/issues/2) |
| 3 · @fheplayer | Merge lessons, show evidence, export study plan | `codex/curriculum` | [Prompt 3](docs/tasks/3-curriculum.md) · [#3](https://github.com/shri-7/Canonicalization/issues/3) |

Accept your private GitHub invitation. Clone the repo, open the folder in Codex and paste the first block from your prompt above. The local **Team** screen also has copy buttons. Each person owns three files and pushes one branch. GitHub issues and PRs hold shared progress. Each computer has its own private library.

## Clone and run

Use Git and Python 3.11–3.13 with SQLite FTS5. No separate database install or paid API key. First install needs internet.

```sh
git clone https://github.com/shri-7/Canonicalization.git
cd Canonicalization
```

**macOS or Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python app.py
```

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe app.py
```

Open [127.0.0.1:5050](http://127.0.0.1:5050). Stop with Ctrl+C. For later runs use the same environment and run the last command. If the port is busy, stop the other app or run `python -m flask --app canon run --port 5051` in the activated environment.

## Check the product in two minutes

1. Select **Try sample project**. It creates an isolated library with two small original sample sources. No PDF or model download needed.
2. **Search** for `retrieval practice`. Check both source titles and page numbers.
3. Open **Curriculum**, expand the first lesson and see both authors' passages. Download the Markdown outline.
4. Use **+** for a separate project. Add two trusted, selectable-text PDFs, up to 100 MB together. Re-upload one to check duplicate detection. Build the outline after adding sources. Restart and confirm the library persists.
5. Open **Team** to copy your task and visit its GitHub issue.

The project supports pypdf ingestion, SQLite FTS5, hybrid retrieval, optional generation and cited study editions. Scanned-only books require OCR outside this version. Headings and semantic matches require review. No accuracy or runtime measured on a full four-book corpus.

**Optional local RAG** — If you already have llama.cpp and a compatible instruct GGUF, run `llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080` separately. Search, then click **Ask model**. With remote providers unset, the app sends up to four excerpts to that local endpoint on request. Check citations against the displayed passages. Without the model all core screens still work. No requirement to install a model for the sprint.

## Two-hour handoff

| Minutes | Everyone |
|---|---|
| 0–15 | Accept access, clone, claim your issue, verify tests, start Codex |
| 15–80 | Build your feature in your own files. Use the sample or test fixtures, no waiting for teammates |
| 80–100 | Run all tests, check your screen, push, open a draft PR to main, mark ready after passing |
| 100–120 | @shri-7 merges #1, #2, #3 work in order after checking the PRs and runs one clean smoke test |

**Lead** — A pushed branch is separate from main. Review each PR's changed files and test results, then squash merge on GitHub. If a developer lacks access, check [invitations](https://github.com/shri-7/Canonicalization/settings/access). For a fresh copy, run the clone and setup above in another folder after all three merges. For an existing clean checkout, stop the server, activate the environment and run:

```sh
git switch main
git pull --ff-only origin main
python -m pip install -r requirements.txt
python -m unittest discover -v
python app.py
```

Do not share database files through Git. A fresh clone creates its own database. Use **Try sample project** to reproduce the same example on every laptop.
