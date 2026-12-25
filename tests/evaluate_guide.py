"""Offline comparison of chapter selection, without relying on guide headings or page counts."""

import argparse
from contextlib import closing
import csv
from collections import defaultdict
from pathlib import Path
import re
import unicodedata

from pypdf import PdfReader
import pypdfium2 as pdfium
from canon.documents import NUMBERED_CHAPTER


def pages(path):
    with pdfium.PdfDocument(str(path)) as doc:
        for i in range(len(doc)):
            with closing(doc[i]) as page:
                with closing(page.get_textpage()) as tp:
                    t = unicodedata.normalize("NFKC", tp.get_text_bounded()).casefold()
                    t = re.sub(r"[-\u00ad\x02]\s*[\r\n]+\s*", "", t)
                    yield i + 1, re.findall("[a-z]+", t.replace("\x02", "").replace("\u00ad", ""))


def windows(words):
    # Match 8 consecutive words. Uniqueness is checked against all input pages.
    for i in range(len(words) - 7):
        yield " ".join(words[i : i + 8])


def chapter_index(inputs):
    index = {}
    chapters = {}
    for path in inputs:
        pdf = PdfReader(path)
        marks = {
            pdf.get_destination_page_number(m) + 1: " ".join(m.title.split())
            for m in pdf.outline
            if not isinstance(m, list) and pdf.get_destination_page_number(m) is not None
        }
        chapter = None
        for no, words in pages(path):
            if no in marks:
                title = marks[no]
                chapter = (path.name, title) if NUMBERED_CHAPTER.match(title) else None
                if chapter:
                    chapters[chapter] = []
            key = path.name, no
            if chapter:
                chapters[chapter].append(key)
            for phrase in windows(words):
                if index.setdefault(phrase, key) != key:
                    index[phrase] = None
    if not chapters:
        raise ValueError("This evaluation requires numbered chapter bookmarks")
    return chapters, index


def hits(path, index):
    found = defaultdict(set)
    for no, words in pages(path):
        for phrase in windows(words):
            key = index.get(phrase)
            if key:
                found[key].add(no)
    return found


def scores(labels):
    tp = fp = fn = tn = 0
    for actual, predicted in labels:
        if actual:
            if predicted:
                tp += 1
            else:
                fn += 1
        elif predicted:
            fp += 1
        else:
            tn += 1

    def ratio(a, b):
        return round(100 * a / b, 2) if b else None

    return dict(
        TP=tp,
        FP=fp,
        FN=fn,
        TN=tn,
        accuracy=ratio(tp + tn, tp + fp + fn + tn),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        F1=ratio(2 * tp, 2 * tp + fp + fn),
    )


def evaluate(inputs, reference, guide, target):
    chapters, index = chapter_index(inputs)
    actual = hits(reference, index)
    predicted = hits(guide, index)
    data = []
    for (source, title), keys in chapters.items():
        a = [n for f, n in keys if (f, n) in actual]
        b = [n for f, n in keys if (f, n) in predicted]
        data.append(
            (
                source,
                title,
                keys[0][1],
                keys[-1][1],
                len(a),
                len(b),
                ("T" if (len(a) >= 2) == (len(b) >= 2) else "F") + ("P" if len(b) >= 2 else "N"),
                " ".join(map(str, a)),
                " ".join(map(str, b)),
            )
        )
    with target.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Source",
                "Chapter",
                "First page",
                "Last page",
                "Reference hits",
                "Guide hits",
                "Label",
                "Matched source pages in reference",
                "Matched source pages in guide",
            ]
        )
        for row in data:
            writer.writerow(
                [
                    "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
                    for v in row
                ]
            )
    for threshold in (1, 2, 3):
        print(threshold, scores((a >= threshold, b >= threshold) for *_, a, b, label, x, y in data))
    print("All-chapter baseline", scores((a >= 2, True) for *_, a, b, label, x, y in data))
    print(
        "Source page selection",
        scores((bool(actual[key]), bool(predicted[key])) for keys in chapters.values() for key in keys),
    )
    print("Guide pages with matching text", len(set().union(*predicted.values())))


def evaluate_training(groups):
    """Evaluate chapter classification separately from curriculum selection."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from canon.study_book import fit

    result = fit(groups, holdout=True)
    if result is None:
        print("Not enough labeled pages for evaluation")
        return
    actual, predicted = result
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="macro", zero_division=0
    )
    print("Chapter prediction on every fifth source page")
    print("Passages", len(actual), "chapters", len(set(actual)))
    print(
        "Accuracy",
        round(accuracy_score(actual, predicted) * 100, 2),
        "macro precision",
        round(precision * 100, 2),
        "macro recall",
        round(recall * 100, 2),
        "macro F1",
        round(f1 * 100, 2),
    )


def training_inputs(inputs):
    """Re-run the offline importer in an empty temporary library for the model test."""
    from tempfile import TemporaryDirectory
    from canon import create_app, canonical, reading, study_book
    from canon.db import db

    with TemporaryDirectory() as tmp:
        app = create_app(dict(TESTING=True, DATABASE=Path(tmp) / "evaluation.sqlite3"))
        client = app.test_client()
        for path in inputs:
            with path.open("rb") as stream:
                response = client.post("/library/1/", data={"books": (stream, path.name)})
                if response.status_code != 302:
                    raise ValueError(f"Could not import {path.name}")
        with app.app_context():
            rows = db().execute(
                """SELECT b.*,s.title FROM content_blocks b
                JOIN sources s ON s.id=b.source_id WHERE s.project_id=?
                ORDER BY s.title COLLATE NOCASE,s.digest,b.page_no,b.ordinal""",
                (1,),
            )
            blocks = [dict(r) for r in rows]
            if len({b["source_id"] for b in blocks}) != len(inputs):
                raise ValueError("Check inputs for failed or duplicate imports")
        reading.reflow(blocks)
        study_book.prepare(blocks)
        chapters, _, _ = canonical.assemble(blocks)
        evaluate_training(study_book.collect(chapters))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("guide", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument(
        "--training", action="store_true", help="Check the chapter classifier on held-out pages"
    )
    args = parser.parse_args()
    evaluate(args.inputs, args.reference, args.guide, args.csv)

    if args.training:
        training_inputs(args.inputs)
