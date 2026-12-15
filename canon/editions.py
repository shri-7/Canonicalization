"""Build selected-source study editions from page-bound, verbatim evidence."""
from collections import Counter, defaultdict
from hashlib import sha256
import re
from secrets import token_hex

from flask import Blueprint, Response, abort, flash, g, redirect, render_template, request, url_for

from . import kaggle_batch, study_rank
from .db import db
from .summarizer import BACK_MATTER_HEADINGS, STOP, is_back_or_front_matter

bp = Blueprint("editions", __name__, url_prefix="/projects/<int:pid>/editions")

NUMBERED = re.compile(r"^(?:chapter|unit|part)\s+(\d+|[ivxlcdm]+)\b[\s.:·–—-]*(.*)$", re.I)
QUALIFIER = re.compile(r"\b(?:not|no|never|cannot|however|although|unless|limited|uncertain|except)\b", re.I)
TRAILING = re.compile(r"\b(?:and|the|of|to|for|by|in|on|that|is|with|a|an|from|as|or|at)$", re.I)


def _sections(rows, pages):
    """Use chapter boundaries when available, otherwise group reliable headings."""
    numbered = any(NUMBERED.match(r["heading"]) and r["page_no"] <= max(12, pages * .25)
                   for r in rows)
    groups = defaultdict(list)
    current = None
    for row in rows:
        heading = " ".join(row["heading"].split())
        label = heading.casefold()
        number = NUMBERED.match(heading)
        if numbered and number:
            current = number.group(2) or heading
        if numbered and not current:
            continue
        if pages >= 10 and row["page_no"] > pages * .7 and label in {
            "index", "notes", "endnotes", "references", "bibliography", "acknowledgments",
            "acknowledgements", "suggested reading"
        }:
            break
        if (label in BACK_MATTER_HEADINGS | {"preface", "foreword"}
                or is_back_or_front_matter(heading, row["body"], row["page_no"], pages)):
            continue
        title = current or heading
        if not title or len(title.split()) > 12 or TRAILING.search(title) or title.endswith((",", ";")):
            title = "Key ideas"
        groups[title.casefold()].append((title, row))
    # Avoid promoting page fragments into hundreds of chapters in unstructured PDFs.
    if not numbered and len(groups) > 12:
        buckets = defaultdict(list)
        size = (pages + 11) // 12
        for _, row in sorted((entry for group in groups.values() for entry in group),
                             key=lambda entry: entry[1]["position"]):
            first = (row["page_no"] - 1) // size * size + 1
            buckets[first].append((f"Pages {first}–{min(first+size-1, pages)}", row))
        groups = buckets
    return groups.values()


def _sentences(entries):
    seen = set()
    for _, row in entries:
        body = row["body"]
        start = 0
        if body.startswith(row["heading"] + " "):
            start = len(row["heading"]) + 1
        for match in re.finditer(r'\S.*?[.!?][”"]?(?=\s|$)', body[start:]):
            text = match.group()
            if (not 3 <= len(text.split()) <= 62 or text[0].islower() or
                    text.endswith(("?", "e.g.", "i.e.", "Dr.", "Mr.", "Ms.")) or
                    re.search(r"\b[A-Z]\.$", text) or len(text) > 650):
                continue
            if (text.count("“") != text.count("”") or text.count('"') % 2
                    or text.count("(") != text.count(")")):
                continue
            key = " ".join(text.casefold().split())
            if key in seen:
                continue
            seen.add(key)
            yield row["id"], start + match.start(), start + match.end(), row["page_no"], row["heading"], text


def chapters(conn, pid, sources):
    result = []
    for source in sources:
        rows = conn.execute(
            """SELECT p.* FROM passages p JOIN sources s ON s.id=p.source_id
               WHERE s.project_id=? AND s.id=? ORDER BY p.position""",
            (pid, source["id"]),
        ).fetchall()
        for entries in _sections(rows, source["page_count"]):
            candidates = list(_sentences(entries))
            if not candidates:
                continue
            # Bound both matrix dimensions. Sample across the entire chapter.
            if len(candidates) > 384:
                candidates = [candidates[i * (len(candidates)-1) // 383] for i in range(384)]
            result.append((entries[0][0], candidates))
    return result


def _terms(text):
    return {word for word in re.findall(r"[^\W\d_]{3,}", text.casefold()) if word not in STOP}


def features(title, items):
    """Serialize only chapter-local term IDs, salience and qualification flags."""
    topic = _terms(title)
    terms = [_terms(item[-1]) for item in items]
    counts = Counter(word for words in terms for word in words)
    vocabulary = {word: i for i, word in enumerate(sorted(w for w in counts if counts[w] > 1)[:2048])}
    indices, boosts, cautions = [], [], []
    for words, item in zip(terms, items):
        text = item[-1]
        indices.append(sorted(vocabulary[w] for w in words if w in vocabulary))
        score = 0.12 * len(topic & words) / max(1, len(topic))
        if re.search(r"\b(takeaways?|conclusions?|key points|summary|recommendations?)\b", item[-2], re.I):
            score += 0.105
        if re.search(r"\b(would|predicted|hypothesized|expected|in this chapter|these cases|the same goes|these strategies|our faith in this|these circumstances)\b", text, re.I):
            score -= 0.19
        if re.search(r"\b(because|requires?|helps?|improves?|evidence|results?|leads? to|instead)\b", text, re.I):
            score += 0.035
        score += 0.06 if 9 <= len(text.split()) <= 36 else 0
        score -= 0.12 if re.match(r"^(It|They|He|She|This|That|These|We|I|There)\b", text) else 0
        if len(words) < 4:
            score -= 0.12
        boosts.append(round(score, 4))
        cautions.append(bool(QUALIFIER.search(text)))
    page_ids = {}
    return indices, boosts, cautions, [page_ids.setdefault(i[-3], len(page_ids)) for i in items]


def _sources(conn, pid, ids):
    if not ids or len(ids) > 100 or any(not re.fullmatch(r"[0-9]{1,18}", i) for i in ids):
        abort(400, "Select between 1 and 100 books.")
    selected = set(map(int, ids))
    sources = [dict(s) for s in conn.execute(
        "SELECT id,title,digest,page_count FROM sources WHERE project_id=? AND kind IN ('book','sample') ORDER BY id",
        (pid,)) if s["id"] in selected]
    if len(sources) != len(selected):
        abort(404)
    return sources


def _inputs(conn, pid, sources, mode):
    groups = chapters(conn, pid, sources)
    # Bind a pending result to this exact edition, including its sentence offsets.
    digest = sha256(repr((mode, sources, groups)).encode()).hexdigest()
    return groups, digest


def _payload(job, digest, mode, groups):
    data = dict(job=job, fingerprint=digest, mode=mode)
    if mode == "experiment":
        from .search import TRAINING_PAIRS, _features
        data["pairs"] = [[x-y for x, y in zip(_features(q, a), _features(q, b))]
                         for q, a, b in TRAINING_PAIRS]
    else:
        data.update(limit=1 if mode == "summary" else 4,
                    groups=[features(title, items) for title, items in groups])
    return data


def _save_result(conn, run, groups, result):
    """Do not accept remote prose, titles or citations, only valid local indices."""
    if not isinstance(result, dict) or (result.get("job"), result.get("fingerprint")) != (
            run["id"], run["fingerprint"]):
        raise ValueError("Wrong run")
    if run["mode"] == "experiment":
        stats = result.get("evaluation")
        if (not isinstance(stats, list) or len(stats) != 2 or not all(type(i) is int for i in stats)
                or stats[1] != 6 or not 0 <= stats[0] <= stats[1]):
            raise ValueError("Invalid metrics")
        conn.execute("UPDATE editions SET test_hits=?, test_total=? WHERE id=?", (*stats, run["id"]))
        return
    picks = result.get("picks")
    if not isinstance(picks, list) or len(picks) != len(groups):
        raise ValueError("Missing chapters")
    save = []
    for chapter, ((title, items), indices) in enumerate(zip(groups, picks), 1):
        if (not isinstance(indices, list) or not 1 <= len(indices) <= (1 if run["mode"] == "summary" else 4)
                or any(type(i) is not int or not 0 <= i < len(items) for i in indices)
                or sorted(set(indices)) != indices):
            raise ValueError("Invalid sentence reference")
        for i in indices:
            passage, start, end = items[i][:3]
            save.append((run["id"], chapter, title, passage, start, end))
    conn.executemany("INSERT INTO edition_points VALUES (?,?,?,?,?,?)", save)


def _run(conn, pid, job):
    row = conn.execute("SELECT * FROM editions WHERE project_id=? AND id=?", (pid, job)).fetchone()
    if not row:
        abort(404)
    return row


def _run_sources(conn, pid, job):
    return [dict(row) for row in conn.execute(
        """SELECT s.id,s.title,s.digest,s.page_count FROM sources s JOIN edition_sources es ON s.id=es.source_id
           WHERE s.project_id=? AND es.edition_id=? ORDER BY s.id""", (pid, job))]


@bp.post("/connection")
def connection(pid):
    """Return only public account and accelerator fields to the local UI."""
    return kaggle_batch.connection(refresh=request.form.get("refresh") == "yes")


@bp.get("/")
def history(pid):
    runs = db().execute(
        """SELECT e.*, (SELECT group_concat(s.title, ', ') FROM edition_sources es
           JOIN sources s ON s.id=es.source_id WHERE es.edition_id=e.id AND s.project_id=e.project_id) titles
           FROM editions e WHERE e.project_id=? ORDER BY e.rowid DESC""", (pid,)).fetchall()
    return render_template("editions.html", runs=runs)


@bp.post("/")
def create(pid):
    conn = db()
    mode = request.form.get("mode")
    engine = request.form.get("engine", "local")
    if mode not in {"summary", "book", "experiment"} or engine not in {"local", "kaggle"}:
        abort(400)
    if mode == "experiment" and engine != "kaggle":
        abort(400)
    if engine == "kaggle" and request.host.split(":")[0] not in ("localhost", "127.0.0.1"):
        abort(403, "Launch Kaggle runs from the local app.")
    account = kaggle_batch.owner() if engine == "kaggle" else None
    if engine == "kaggle" and (not account or request.form.get("consent") != "yes"):
        abort(400, "Configure Kaggle and confirm this private run first.")
    sources = [] if mode == "experiment" else _sources(conn, pid, request.form.getlist("source"))
    groups, digest = _inputs(conn, pid, sources, mode)
    if not groups and sources:
        flash("No complete sentences found. Check the selected books for scans or missing text.")
        return redirect(url_for("intake.library", pid=pid))
    job = token_hex(12)
    payload = _payload(job, digest, mode, groups)
    kernel = None
    if engine == "kaggle":
        kernel = f"{account}/canon-{job}"
        try:
            kaggle_batch.submit(kernel, payload)
        except kaggle_batch.BatchError as exc:
            flash(str(exc))
            return redirect(url_for("editions.history" if mode == "experiment" else "intake.library", pid=pid))
    else:
        picks = [study_rank.select(group, payload["limit"]) for group in payload["groups"]]
    with conn:
        conn.execute("""INSERT INTO editions (id,project_id,mode,engine,state,kernel,fingerprint)
                        VALUES (?,?,?,?,?,?,?)""",
                     (job, pid, mode, engine, "queued" if kernel else "ready", kernel, digest))
        # A deletion or re-upload while the job was submitted must not change the inputs.
        if sources and _sources(conn, pid, request.form.getlist("source")) != sources:
            abort(409)
        conn.executemany("INSERT INTO edition_sources VALUES (?,?)", [(job, s["id"]) for s in sources])
        if not kernel:
            _save_result(conn, _run(conn, pid, job), groups,
                         dict(job=job, fingerprint=digest, picks=picks))
    return redirect(url_for("editions.reader", pid=pid, job=job), 303)


def _device_message(result):
    if result.get("device") == "cuda":
        return "Kaggle completed this run on a CUDA GPU."
    if result.get("device") == "cpu":
        return "Kaggle completed this run on CPU because CUDA was unavailable."
    return "Kaggle did not report the hardware used for this run."


@bp.post("/<job>/check")
def check(pid, job):
    conn = db()
    run = _run(conn, pid, job)
    target = url_for("editions.reader", pid=pid, job=job)
    if run["engine"] != "kaggle":
        abort(400)
    if request.host.split(":")[0] not in ("localhost", "127.0.0.1"):
        abort(403)
    if run["state"] == "ready" and request.form.get("hardware") == "yes":
        try:
            state, result = kaggle_batch.check(run["kernel"])
        except kaggle_batch.BatchError as exc:
            flash(str(exc))
        else:
            if (state == "ready" and isinstance(result, dict) and result.get("job") == job
                    and result.get("fingerprint") == run["fingerprint"]):
                flash(_device_message(result))
            else:
                flash("No matching hardware report available on Kaggle.")
    elif run["state"] in ("queued", "running"):
        try:
            state, result = kaggle_batch.check(run["kernel"])
        except kaggle_batch.BatchError as exc:
            flash(str(exc))
            return redirect(target, 303)
        with conn:
            updated = conn.execute("""UPDATE editions SET state=? WHERE id=? AND project_id=?
                                      AND state IN ('queued','running')""", (state, job, pid))
            if updated.rowcount and state == "ready":
                groups, digest = _inputs(conn, pid, _run_sources(conn, pid, job), run["mode"])
                try:
                    if digest != run["fingerprint"]:
                        raise ValueError("Stale edition")
                    _save_result(conn, run, groups, result)
                    flash(_device_message(result))
                except ValueError:
                    conn.execute("UPDATE editions SET state='failed' WHERE id=?", (job,))
                    flash("Kaggle returned incomplete or mismatched results. Run again locally.")
    return redirect(target, 303)


@bp.get("/<job>")
def reader(pid, job):
    conn = db()
    run = _run(conn, pid, job)
    sources = _run_sources(conn, pid, job)
    sections = {}
    for row in conn.execute(
        """SELECT e.chapter,e.heading,e.start_offset,e.end_offset,p.body,p.page_no,s.title,s.id AS sid
           FROM edition_points e JOIN passages p ON p.id=e.passage_id JOIN sources s ON p.source_id=s.id
           JOIN edition_sources es ON es.source_id=s.id AND es.edition_id=e.edition_id
           WHERE e.edition_id=? AND s.project_id=? ORDER BY e.chapter,p.position,e.start_offset""",
        (job, pid)):
        section = sections.setdefault(row["chapter"], dict(
            chapter_no=row["chapter"], title=row["heading"], subtitle=row["title"],
            sid=row["sid"], points=[], paragraphs=[]))
        sentence = row["body"][row["start_offset"]:row["end_offset"]]
        section["points"].append(dict(text=sentence, page=row["page_no"], context=row["body"]))
        section["paragraphs"].append(f"{sentence} (p. {row['page_no']})")
    chapters_list = list(sections.values())
    title = sources[0]["title"] if len(sources) == 1 else g.project["name"]
    if "_" in title and title.islower():
        title = title.replace("_", " ").title()
    count = sum(len(ch["points"]) for ch in chapters_list)
    for source in sources:
        source["count"] = sum(len(ch["points"]) for ch in chapters_list if ch["sid"] == source["id"])
    label = "Book summary" if run["mode"] == "summary" else "Study book"
    download = request.args.get("download")
    if download and not count:
        abort(409)
    if download == "pdf":
        from .pdf_export import render_curriculum_pdf
        pdf = render_curriculum_pdf(dict(title=title, subtitle=f"{label} · Selected excerpts",
                                          chapters=chapters_list, sources=sources, compact=True, digest=run["mode"]=="summary"))
        return Response(pdf, mimetype="application/pdf",
                        headers={"Content-Disposition": "attachment; filename=study.pdf"})
    if download == "md":
        from .curriculum import markdown_text
        lines = ["# " + markdown_text(title), label + " · Selected excerpts"]
        for ch in chapters_list:
            lines += ["## " + markdown_text(ch["title"]), markdown_text(ch["subtitle"])]
            lines.extend("> " + markdown_text(text) for text in ch["paragraphs"])
        return Response("\n\n".join(lines), mimetype="text/markdown",
                        headers={"Content-Disposition": "attachment; filename=study.md"})
    return render_template("reader.html", run=run, sources=sources, chapters=chapters_list,
                           title=title, count=count, label=label)
