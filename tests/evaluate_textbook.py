"""Run with python -m tests.evaluate_textbook. Only uses synthetic data in a temporary DB."""

from io import BytesIO
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

from pypdf import PdfReader

from canon.canonical import assemble
from canon.db import db
from .support import Workspace
from .textbook_fixture import CLAIM_PAIRS, CONCEPTS, DUPLICATES, FACTS, ORDER, SOURCES, corpus

TITLE = "Learning Systems & Biology"


def upload(client, files):
    return client.post(
        "/library/1/", data={"books": [(BytesIO(data), name + ".pdf") for name, data in files.items()]}
    )


def generate(client, ids=("1", "2", "3")):
    response = client.post("/library/1/textbooks/", data={"source": list(ids), "title": TITLE})
    assert response.status_code == 303
    download = client.get(response.location + "?download=pdf")
    assert download.status_code == 200
    return response.location, download.data


def expected_citations(i):
    a, b, c = SOURCES
    if i < 8:
        return {(a, 1)}
    if i < 10:
        return {(a, 2), (b, 1)}
    if i < 12:
        return {(a, 2)}
    if i < 15:
        return {(b, 1)}
    if i < 17:
        return {(b, 2)}
    return {(c, 1)}


def evaluate(conn, path, pdf):
    job = path.split("/")[-1]
    pages = list(PdfReader(BytesIO(pdf)).pages)
    texts = [" ".join(p.extract_text().split()) for p in pages]
    body = " ".join(texts[1:])
    facts = [s for s in FACTS if s in body]
    rows = conn.execute(
        """SELECT l.*,b.original,b.category,b.page_no,s.title,r.original target
        FROM book_ledger l JOIN content_blocks b ON b.id=l.block JOIN sources s ON s.id=b.source_id
        LEFT JOIN content_blocks r ON r.id=l.retained WHERE l.book=?""",
        (job,),
    ).fetchall()
    merges = [
        (r["original"], r["target"])
        for r in rows
        if r["category"] == "paragraph" and r["disposition"] == "merged"
    ]
    assignments = {(r["title"], r["page_no"], r["concept"]) for r in rows}
    expected = {(t, n, name) for (t, n), name in CONCEPTS.items()}
    order = {r["concept"]: r["chapter"] for r in rows}
    edges = {
        (r["prior"], r["subsequent"]) for r in conn.execute("SELECT * FROM book_edges WHERE book=?", (job,))
    }
    # Read the references from the actual output, independently of the ledger.
    correct = cited = 0
    for i, fact in enumerate(FACTS):
        for text in texts[1:]:
            match = re.search(re.escape(fact) + r" \[(\d+)\]", text)
            if not match:
                continue
            cited += 1
            notes = text.split("Source notes")[-1]
            note = re.search(r"\[" + match[1] + r"\] ([^\[]+)", notes)
            if note:
                observed = {
                    (title, int(page))
                    for title, page in re.findall(r"([^/]+?), p\. (\d+)", note[1].replace(" / ", "/"))
                }
                correct += observed == expected_citations(i)
            break
    stats = dict(conn.execute("SELECT status,count(*) FROM document_pages GROUP BY status"))
    images = sum(len(page.images) for page in pages)
    return dict(
        physical_pages=sum(stats.values()),
        page_status=stats,
        ledger=len(rows),
        blocks=conn.execute("SELECT count(*) FROM content_blocks").fetchone()[0],
        retained=sum(r["block"] == r["retained"] for r in rows),
        merged=sum(r["disposition"] == "merged" for r in rows),
        excluded=sum(r["disposition"] == "excluded" for r in rows),
        unique_facts=(len(facts), len(FACTS)),
        cited=(cited, len(FACTS)),
        correct_citations=(correct, cited),
        duplicate_tp_predicted_gold=(len(set(merges) & set(DUPLICATES)), len(merges), len(DUPLICATES)),
        concept_tp_predicted_gold=(len(assignments & expected), len(assignments), len(expected)),
        ordered_edges=sum((order[a], order[b]) in edges and order[a] < order[b] for a, b in ORDER),
        differing_claims=sum(FACTS[i] in body for i in (10, 11, 12, 13)),
        unique_visuals=sum(
            r["category"] in ("figure", "scan") and r["retained"] == r["block"] for r in rows
        ),
        image_objects=images,
        output_pages=len(pages),
        chapter_order=sorted(order, key=order.get),
        timings_ms={
            k: round(v, 3)
            for k, v in conn.execute("SELECT stage,milliseconds FROM book_timings WHERE book=?", (job,))
        },
    )


def stress_pairs():
    tp = fp = fn = tn = 0
    for a, b, gold in CLAIM_PAIRS:
        blocks = [
            dict(
                id=i,
                source_id=i,
                page_no=1,
                ordinal=0,
                heading="Topic",
                section="",
                normalized=text,
                category="paragraph",
            )
            for i, text in enumerate((a, b), 1)
        ]
        chapters, _, _ = assemble(blocks)
        predicted = len(chapters[0]["items"]) == 1
        tp += predicted and gold
        fp += predicted and not gold
        fn += not predicted and gold
        tn += not predicted and not gold
    return tp, fp, fn, tn


def main():
    dest = Path("output/pdf")
    dest.mkdir(parents=True, exist_ok=True)
    fixtures = dest / "synthetic"
    fixtures.mkdir(exist_ok=True)
    files = corpus()
    for k, data in files.items():
        (fixtures / (k + ".pdf")).write_bytes(data)
    w = Workspace()
    w.setUp()
    try:
        with patch("canon.documents.shutil.which", return_value=None):
            start = perf_counter()
            upload(w.client, files)
            uploaded = perf_counter()
            path, data = generate(w.client)
            done = perf_counter()
        (dest / "unified-textbook.pdf").write_bytes(data)
        with w.app.app_context():
            print("Synthetic CPU fixture, OCR disabled")
            print("Separate claim pairs TP FP FN TN", stress_pairs())
            for key, val in evaluate(db(), path, data).items():
                print(key, val)
        print("Upload ms", round(1000 * (uploaded - start), 2))
        print("Generate and download ms", round(1000 * (done - uploaded), 2))
    finally:
        w.doCleanups()


if __name__ == "__main__":
    main()
