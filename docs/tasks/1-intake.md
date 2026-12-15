# Member 1 · @karthik-g2003 · PDF intake & page quality

## Paste into Codex after opening the cloned folder

```text
I am Member 1 in shri-7/Canonicalization. Read AGENTS.md and docs/tasks/1-intake.md. Complete this brief on codex/intake. Use only the assigned files. Run the tests, commit, push this branch to origin and open a draft PR against main with Closes #1, tests and limitations. Do not merge. Work within 65 minutes of implementation and leave time for review.
```

## Scope

Parse once, strip repeated running headers and footers conservatively, preserve meaningful headings and physical PDF page numbers, report skipped pages. Add regression tests with repeated headers, mixed blank/text pages and a scanned-only file.

Own only `canon/intake.py`, `canon/templates/library.html`, `tests/test_intake.py`.

- Keep parse_pdf(data) returning (page_count, list[Passage]). Use the existing chunk_pages(pages) entry point. Preserve one-based physical page numbers and avoid crossing page boundaries.
- Normalize whitespace and repeated page-edge noise cautiously. Only remove recurring page-edge lines when multiple pages support the decision. Keep chapter titles and repeated words in paragraphs. Do not delete all text from short books.
- Use plausible headings when available. Show skipped page counts or a warning for partially readable books. Preserve duplicate detection, multiple uploads, sample button and original citations.
- Add tests using tests.support.make_pdf with a running footer, a real heading, similar text within the body and a blank middle page. Keep the scanned-only rejection. No OCR dependencies.
- Pass when the original words remain searchable on the correct page and the duplicate test still passes.

## Submit

Run the full suite with the environment from the [README](../../README.md). Inspect staged changes before committing. If Codex already submitted the branch, skip these commands.

```sh
python -m unittest discover -v
git branch --show-current
git diff --check
git add -- canon/intake.py canon/templates/library.html tests/test_intake.py
git diff --cached --stat
git commit -m "Improve pdf intake & page quality"
git push -u origin codex/intake
```

Only commit on `codex/intake`. [Open the pull request](https://github.com/shri-7/Canonicalization/compare/main...codex/intake?expand=1). Include `Closes #1` in the body and give the lead a one-minute manual test. Mark ready after checks pass. Track [issue #1](https://github.com/shri-7/Canonicalization/issues/1).
