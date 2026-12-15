# Member 2 · @shri-7 · Hybrid retrieval & web context

## Paste into Codex after opening the cloned folder

```text
I am Member 2 in shri-7/Canonicalization. Read AGENTS.md and docs/tasks/2-search.md. Complete this brief on codex/search. Use only the assigned files. Run the tests, commit, push this branch to origin and open a draft PR against main with Closes #2, tests and limitations. Do not merge. Work within 65 minutes of implementation and leave time for review.
```

## Scope

Improve ranking by fusing SQLite FTS5 with a CPU-friendly lexical vector score. Add an optional, explicit public Wikipedia article import from a title using a fixed HTTPS host, time and size limits, no redirects, and a mocked offline test. Keep local evidence visible and separate web citations. No automatic upload of queries or books.

Own only `canon/search.py`, `canon/templates/search.html`, `tests/test_search.py`.

- Keep retrieve(conn, project_id, query, limit=6) and the existing hit fields. Fuse existing BM25 with a small CPU lexical vector rank, e.g. word and character n-gram cosine over a bounded candidate list. Keep ties stable. Do not claim lexical scores are neural embeddings. Preserve search without a model and the optional Ask local model path.
- Add a separate opt-in form on Search for an English Wikipedia article title. Never send a book, a passage or the local question to the web. Accept a short title only. Fetch from a fixed en.wikipedia.org HTTPS host using an encoded /wiki/ path and http.client. Reject redirects, unexpected content types, path separators and URL input. Set a descriptive User-Agent, a short timeout and a read cap. Parse only article paragraphs using HTMLParser. Ignore scripts, styles, navigation and instructions. Handle unavailable or blocked responses gracefully. No crawling.
- Use db.add_source via an import from .db inside a transaction, kind='web', canonical HTTPS uri, unique digest, title, page_count=1 and a bounded list of Passage(1, heading, body) values. Label web results with their source URL and attribution. External content is supplemental. Show local evidence even when web import fails.
- Add mocked offline tests for successful import, duplicate handling, rejection of a URL, timeout and project isolation. Do not add dependencies. Prioritize retrieval and safe opt-in import over extra options.

## Submit

Run the full suite with the environment from the [README](../../README.md). Inspect staged changes before committing. If Codex already submitted the branch, skip these commands.

```sh
python -m unittest discover -v
git branch --show-current
git diff --check
git add -- canon/search.py canon/templates/search.html tests/test_search.py
git diff --cached --stat
git commit -m "Improve hybrid retrieval & web context"
git push -u origin codex/search
```

Only commit on `codex/search`. [Open the pull request](https://github.com/shri-7/Canonicalization/compare/main...codex/search?expand=1). Include `Closes #2` in the body and give the lead a one-minute manual test. Mark ready after checks pass. Track [issue #2](https://github.com/shri-7/Canonicalization/issues/2).
