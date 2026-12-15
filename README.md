# Knowledge Canon
A local research workspace for combining several text PDFs into a study outline with page citations. Built for a three-person, two-hour sprint on ordinary CPU laptops.

**Start here** · [Shared tasks](https://github.com/shri-7/Canonicalization/issues) · [Pull requests](https://github.com/shri-7/Canonicalization/pulls) · [Database and demo queries](docs/DATABASE.md) · [Codex rules](AGENTS.md)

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

The starter implements pypdf ingestion, SQLite FTS5 ranking, optional local generation and a basic exact-heading outline. The sprint adds page cleanup, hybrid ranking, web enrichment and better merging. Scanned-only books require OCR outside this version. Headings and semantic matches require review. No accuracy or runtime measured on a full four-book corpus.

**Optional local RAG** — If you already have llama.cpp and a compatible instruct GGUF, run `llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080` separately. Search, then click **Ask local model**. The app sends up to four excerpts to that local endpoint only on request. Check citations against the displayed passages. Without the model all core screens still work. No requirement to install a model for the sprint.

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
