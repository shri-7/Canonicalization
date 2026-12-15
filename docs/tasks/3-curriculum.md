# Member 3 · @fheplayer · Canonical lessons & export

## Paste into Codex after opening the cloned folder

```text
I am Member 3 in shri-7/Canonicalization. Read AGENTS.md and docs/tasks/3-curriculum.md. Complete this brief on codex/curriculum. Use only the assigned files. Run the tests, commit, push this branch to origin and open a draft PR against main with Closes #3, tests and limitations. Do not merge. Work within 65 minutes of implementation and leave time for review.
```

## Scope

Conservatively combine equivalent topics across books using headings and text overlap. Keep distinct concepts apart, show evidence from each source, and improve the cited Markdown export. Test merging, distinct topics, reproducible order and page citations.

Own only `canon/curriculum.py`, `canon/templates/curriculum.html`, `tests/test_curriculum.py`.

- Keep build(conn, project_id), outline(conn, project_id), both routes and their SQLite handoffs. Work with source headings and bodies directly. The sample works before Member 1 finishes.
- Normalize chapter prefixes, punctuation and case. Use conservative heading similarity plus supporting text overlap to merge close variants. Keep ambiguous, contradictory or merely related headings separate. Keep the first-seen order deterministic. Avoid exhaustive comparisons on large books by blocking candidates on shared heading words.
- Include cited supporting passages from each book. Distinguish web URLs from book pages in both HTML and Markdown. Add one concise extractive study point per lesson. Avoid copying long excerpts into exports. Escape untrusted Markdown, especially links and raw HTML.
- Test exact duplicates, close variants across two books, unrelated terms, punctuation, stable rebuilds, and retention of both page references. Keep the shared sample lesson and its title.
- Pass when both sample sources support Retrieval practice, while Spacing and Interleaving stay separate.

## Submit

Run the full suite with the environment from the [README](../../README.md). Inspect staged changes before committing. If Codex already submitted the branch, skip these commands.

```sh
python -m unittest discover -v
git branch --show-current
git diff --check
git add -- canon/curriculum.py canon/templates/curriculum.html tests/test_curriculum.py
git diff --cached --stat
git commit -m "Improve canonical lessons & export"
git push -u origin codex/curriculum
```

Only commit on `codex/curriculum`. [Open the pull request](https://github.com/shri-7/Canonicalization/compare/main...codex/curriculum?expand=1). Include `Closes #3` in the body and give the lead a one-minute manual test. Mark ready after checks pass. Track [issue #3](https://github.com/shri-7/Canonicalization/issues/3).
