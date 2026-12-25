# Study book evaluation

For the primary unified textbook use the [textbook evaluation](TEXTBOOK_EVALUATION.md).

Add two selectable-text PDFs to a clean test library. Use a temporary database for each corpus. Note the commit, OS, Python version, book and page counts, compute option and any skipped pages. Keep book text and account details off GitHub.

## Repeatable checks

| Check | Measurement | Proposed release target |
|---|---|---|
| Source isolation | Select only one source. Check reader, direct citations, PDF and Markdown for excluded material. Try the same edition ID under a different library ID. | Zero leaks and a 404 in another library |
| Outline | Match numbered chapters to the original contents. Count omissions, invented headings, duplicates and index entries. | All 8 original chapters in the supplied test, zero index entries |
| Exact support | Verify the physical PDF page of each excerpt against the original text, allowing only spacing and typography differences. | 100% matched |
| Context | Read the surrounding paragraphs. Flag predictions presented without results, negations, missing qualifiers or misleading fragments. | Zero reversals of meaning |
| Topic coverage | Before seeing the result, write down two key ideas per chapter. Count ideas supported by representative excerpts. | At least 13 of 16 for this test |
| Selection bias | Run both source orders and compare the sentences per source. Include two books making opposite claims. Check source counts and omissions. | Same selections by source across orders, both positions represented |
| Runtime | Time import, local selection, cloud submission, queue, GPU execution, download and export separately. Repeat three times on the same machine. | Report median by stage, including failures |
| GPU ranking trial | Keep ranking experiments separate from saved books. Record the hardware used and report the six held-out pairs separately from coverage or citation scores. | Compare against CPU using the same split |
| Failure recovery | Inspect a failed run, retry locally and reopen a completed edition after restarting. | No partial exports, no automatic resubmission |

For each failure record the source page, output chapter, expected and observed behavior, reproducible steps and proposed fix. Use synthetic examples in regression tests. A source can be wrong, biased or missing context even when each sentence matches the page.

## Scope

The optional short Library actions produce extractive editions. Sources remain separate and in import order. Each detected chapter contributes one sentence for a summary and up to four for a study book. The ranker uses term overlap, chapter headings, page diversity and a preference for retaining qualifiers. It can miss important ideas. It samples up to 384 candidate sentences per chapter. English heading and sentence heuristics may miss scanned, multilingual or unusually formatted books. Long unnumbered documents use page bands when headings fragment excessively.

**Lessons → Course book** uses the earlier cross-source comparison engine. Review any synthesized comparisons before use.
