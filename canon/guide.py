"""Plan evidence-backed study pages from canonical content, independent of the renderer."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby
import re

import networkx as nx


VISUAL = {"diagram", "figure", "scan", "table"}
NUMBERED = re.compile(r"^(\d+)[.)]\s*(.+)")
FIELD = re.compile(r"^([\w.-]+(?: [\w.-]+){0,2}):\s+(.+)")
COMPARISON = re.compile(r"^(?:properties of|comparing|key differences|comparison|overview of)\b", re.I)
FORMULA = re.compile(
    r"^(?:that is,?\s*)?([a-zA-Z]\(\w+\)\s*=\s*[a-zA-Z]\(\w+\)(?:\s*[-+*/]\s*\w\(\w+\))*)\.?$", re.I
)
CAUTION = re.compile(
    r"\b(?:only if|unless|however|even if|except|incomplete|not optimal|optimal if|may fail|limitation|provided|depends on|suffers|requires?)\b",
    re.I,
)


def text(b):
    return re.sub(
        r"\s+([.,)])", r"\1", b["normalized"].lstrip("•●▪◦\uf0b7\uf095– ").replace("∗", "*")
    ).strip()


def sentence(s):
    s = s.strip().rstrip(" :;,")
    s = re.sub(r"([a-z])\(([A-Z][a-z]+ )", r"\1 (\2", s)
    if not re.match(r"^[a-z]\(", s):
        s = s[:1].upper() + s[1:]
    return s + ("" if s.endswith((".", "!", "?")) else ".")


def valid(b):
    t = text(b)
    return (
        b["category"] == "paragraph"
        and 6 <= len(t.split()) <= 65
        and not t.endswith((":", ",", "?", "-", "="))
        and not re.search(
            r"\?\?|\\| \| |\.{3}|^(\d+|[a-z])[.)]|^(?:it |this |these |that |yes,|no:|that is|for example:|then |since )| (?:of|and|the|to|a|is|in|with|at|on)$",
            t,
            re.I,
        )
        and t.count("(") == t.count(")")
        and not re.search(r"^(?:beyond|which|because|unexpanded)\b", t, re.I)
        and not re.search(r"^([A-Z]\s){2}|^#|\bO\(", t)
    )


@dataclass
class Page:
    title: str
    elements: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

    def add(self, kind, content, *blocks):
        self.elements.append((kind, content))
        for b in blocks:
            self.evidence[b["id"]] = b

    def refs(self):
        refs = defaultdict(set)
        for b in self.evidence.values():
            for s in b.get("support") or [b]:
                refs[s["title"]].add(s["page_no"])
        return "   /   ".join(
            f"{name}, pp. " + ", ".join(map(str, sorted(nums))) for name, nums in refs.items()
        )


def worked_examples(items):
    """Solve only explicit numeric edge lists with a uniquely identifiable tree and goal."""
    examples = []
    for _, group in groupby(items, key=lambda b: (b["source_id"], b["page_no"])):
        group = list(group)
        raw = " ".join(text(b) for b in group)
        if not re.search(r"\bedge costs?\s*:", raw, re.I):
            continue
        links = re.findall(r"\b([A-Z])\s*-\s*([A-Z])\s*:\s*(\d{1,6})(?=\s|$)", raw)
        estimates = re.findall(r"\bh\(([A-Z])\)\s*=\s*(\d{1,6})(?=\s|$)", raw)
        if (
            not 2 <= len(links) <= 20
            or len(dict(estimates)) != len(estimates)
            or len(links) != len(re.findall(r"\b[A-Z]\s*-\s*[A-Z]\s*:", raw))
            or len(estimates) != len(re.findall(r"\bh\([A-Z]\)\s*=", raw))
        ):
            continue
        h = {n: int(v) for n, v in estimates}
        graph = nx.DiGraph()
        graph.add_weighted_edges_from((a, b, int(w)) for a, b, w in links)
        if (
            set(graph) != set(h)
            or graph.number_of_edges() != len(links)
            or not nx.is_arborescence(graph)
        ):
            continue
        goals = [n for n, v in h.items() if v == 0]
        if len(goals) != 1:
            continue
        root = next(n for n in graph if not graph.in_degree(n))
        route = nx.shortest_path(graph, root, goals[0])
        if len(route) < 3:
            continue
        path = " to ".join(route)
        weights = [graph[a][b]["weight"] for a, b in zip(route, route[1:])]
        rows = []
        for node in graph.successors(root):
            cost = graph[root][node]["weight"]
            rows.append(
                (f"{root} to {node}", f"g = {cost},   h = {h[node]},   g + h = {cost + h[node]}")
            )
        if len(rows) > 5:
            continue
        examples.append((group, rows, path, weights, links))
    if not examples:
        return None
    pg = Page("Worked example: path costs")
    pg.add(
        "body",
        "Read each edge in the direction it is listed. Start at the root and follow the path to the node with zero estimated cost. Compare the first steps using actual cost g and the supplied estimate h.",
    )
    for group, rows, path, weights, links in examples[:2]:
        pg.add(
            "sub",
            (group[0]["section"] or group[0]["heading"]) + f"  /  p. {group[0]['page_no']}",
            *group,
        )
        pg.add("table", ("First step", "Cost and estimate", rows))
        pg.add("body", "Edge costs: " + ", ".join(f"{a}-{b} = {v}" for a, b, v in links) + ".")
        pg.add(
            "focus",
            f"Path {path}. Total cost = " + " + ".join(map(str, weights)) + f" = {sum(weights)}.",
        )
    if len(examples) > 1 and examples[0][2] == examples[1][2]:
        pg.add("sub", "Check the inputs")
        pg.add(
            "body",
            "The two examples use the same path. The difference in total cost is "
            + str(abs(sum(examples[0][3]) - sum(examples[1][3])))
            + ". The estimate h helps compare candidates. Only edge costs enter the path total.",
        )
    return pg


def visuals(items):
    """Keep adjacent strips of the same original illustration together."""
    for _, rows in groupby(items, key=lambda b: (b["source_id"], b["page_no"])):
        images = sorted(
            [b for b in rows if b["category"] in VISUAL and b.get("picture") and b["y0"] is not None],
            key=lambda b: (b["y0"], b["x0"]),
        )
        panel = []
        for b in images:
            if panel and (abs(panel[-1]["y1"] - b["y0"]) > 2 or abs(panel[-1]["x0"] - b["x0"]) > 2):
                yield panel
                panel = []
            panel.append(b)
        if panel:
            yield panel


def illustration(pg, items):
    def score(panel):
        b = panel[0]
        w, h = b["x1"] - b["x0"], panel[-1]["y1"] - b["y0"]
        label = b["section"]
        return (
            bool(COMPARISON.search(label)),
            bool(re.match("example", label, re.I)),
            b["category"] == "scan",
            bool(re.search(r"\b(?:algorithm|pseudocode)\b", label, re.I)) is False,
            min(w * h, 180000) * (1 if w / max(h, 1) > 1.45 else 0.6),
        )

    panel = max(visuals(items), key=score, default=None)
    if panel:
        b = panel[0]
        cap = next(
            (
                a
                for a in items
                if a["category"] == "caption"
                and a["source_id"] == b["source_id"]
                and a["page_no"] == b["page_no"]
            ),
            None,
        )
        caption = text(cap) if cap else (b["section"] or b["heading"])
        pg.add("figure", (panel, caption + f"  /  p. {b['page_no']}"), *panel, *([cap] if cap else []))


def fields(items):
    """Detect lists of components and same-page records with named fields."""
    for _, rows in groupby(items, key=lambda b: (b["source_id"], b["page_no"])):
        pairs = []
        for b in rows:
            m = FIELD.match(text(b))
            if m and len(m[2]) < 140 and len(m[2].split()) > 3:
                pairs.append((m[1], sentence(m[2]), b))
        if 3 <= len(pairs) <= 6:
            return pairs
    return []


def components(items):
    result = []
    for b in items:
        match = NUMBERED.match(text(b))
        if match and int(match[1]) == len(result) + 1 and 10 < len(match[2]) <= 300:
            value = match[2].split(". ")[0].rstrip(":")
            result.append((match[1], sentence(value), b))
    return result if 3 <= len(result) <= 6 else []


def choose(items, pattern, used=()):
    return next(
        (b for b in items if b["id"] not in used and valid(b) and re.search(pattern, text(b), re.I)),
        None,
    )


def comparison(groups):
    rows = []
    for name, group in groups.items():
        if not name or COMPARISON.match(name):
            continue
        best = choose(
            group,
            r"\b(chosen for|expands? the|treated as|gradually increasing|idea behind|defined as|selects? the)\b",
        )
        if not best:
            best = choose(group, r".")
        if best:
            rows.append((name, sentence(re.split(r"(?<=\.) ", text(best))[0]), best))
    return rows


def topic(c):
    pg = Page(c["name"])
    items = c["items"]
    groups = defaultdict(list)
    for b in items:
        groups[b["section"]].append(b)
    table = comparison(groups)
    numbered = components(items)
    pairs = fields(items)
    if len(table) >= 4:
        lead = choose(groups[""], r"\border\b|definition") or choose(groups[""], r".")
        if lead:
            pg.add("focus", sentence(text(lead)), lead)
        pg.add("sub", "Compare the approaches")
        pg.add(
            "table",
            ("Method", "Main idea", [(a, t) for a, t, b in table[:7]]),
            *(b for a, t, b in table[:7]),
        )
        illustration(pg, items)
        caution = choose(items, r"\bwhen all\b.*\boptimal\b|only if|incomplete|does not guarantee")
        if caution:
            pg.add("body", sentence(text(caution)), caution)
    elif numbered and not any(b["section"] for _, _, b in numbered):
        lead = choose(items, r"\bis an?\b|\bis defined\b")
        if lead:
            pg.add("focus", sentence(text(lead)), lead)
        pg.add("sub", "Components")
        pg.add(
            "table",
            ("Step", "Description", [(a, t) for a, t, b in numbered]),
            *(b for a, t, b in numbered),
        )
        illustration(pg, items)
        for pattern in (
            r"\bexample\b|\b(?:two|three|four|five) \w+ (?:lead|connect|link|show)\b",
            r"\bquality\b|\boptimal\b",
        ):
            b = choose(items, pattern, pg.evidence)
            if b:
                pg.add("body", sentence(text(b)), b)
    elif pairs and (len(table) < 2 or all("." in key for key, _, _ in pairs)):
        for pattern in (r"\bform a\b|is a representation", r"\bis called\b|is defined\b"):
            b = choose(items, pattern, pg.evidence)
            if b:
                pg.add("body", sentence(text(b)), b)
        pg.add("sub", pairs[0][2]["section"] or "Key terms")
        pg.add("table", ("Field", "Meaning", [(a, t) for a, t, b in pairs]), *(b for a, t, b in pairs))
        illustration(pg, items)
        b = choose(items, r"\bseparates\b|\bmust\b|\bremember\b|depends on", pg.evidence)
        if b:
            pg.add("focus", sentence(text(b)), b)
    else:
        sections = [name for name in groups if name and not COMPARISON.match(name)]
        substantive = [n for n in sections if any(valid(b) for b in groups[n])]
        if not substantive or any(valid(b) for b in groups[""]):
            substantive.insert(0, "")
        for name in substantive[:5]:
            group = groups[name]
            chosen = [b for b in group if valid(b) and not NUMBERED.match(text(b))]
            formulas = [b for b in group if FORMULA.fullmatch(text(b))]
            if not chosen and not formulas:
                continue
            if name:
                pg.add("sub", name)
            if chosen:
                lead = (
                    choose(
                        chosen,
                        r"^[a-z][(]\w[)] =|^The \w+ used|^Each \w+ in|^A \w+ is|^Tries to|^Simple \w+ algorithm",
                    )
                    or chosen[0]
                )
                pg.add("body", sentence(text(lead)), lead)
                more = choose(
                    chosen,
                    r"^The \w+ value|^The goal of|^The first \w+ to|^Space complexity|^The algorithm is|^The next|^For example",
                    pg.evidence,
                )
                if more:
                    pg.add("body", sentence(text(more)), more)
            for b in formulas[:1]:
                pg.add("formula", FORMULA.fullmatch(text(b))[1], b)
            warning = choose(chosen, r"optimal (?:algorithm )?if", pg.evidence) or choose(
                chosen, CAUTION.pattern, pg.evidence
            )
            if warning:
                pg.add("focus", sentence(text(warning)), warning)
        illustration(pg, items)
    if not pg.evidence:
        for b in items[:3]:
            if b.get("picture") and b["y0"] is not None:
                pg.add("figure", ([b], b["category"].capitalize()), b)
            elif text(b):
                pg.add("body", text(b), b)
    return pg


def revision(chapters):
    pg = Page("Revision questions and answers")
    for c in chapters:
        candidates = []
        for b in c["items"]:
            if not valid(b) or len(text(b)) > 225 or b["disposition"] == "conflicting":
                continue
            t = text(b)
            match = re.match(r"^(.{2,55}?) (?:is (?:an? |defined as )|means |refers to )", t)
            condition = re.match(r"^(.{2,55}?) is (?:an? )?optimal(?: algorithm)? if ", t)
            if condition:
                subject = re.sub(r"^The ", "the ", condition[1])
                q = f"When is {subject} optimal?"
            elif re.match(r"^When .+, .+ is optimal\.?$", t):
                q = "When is " + t.split(", ")[-1].split(" is optimal")[0] + " optimal?"
            elif " is called " in t:
                q = "What is " + t.split(" is called ")[-1].split("(")[0].strip(" .") + "?"
            elif match and not re.search(
                r"[,:]|^(?:It|This|That|If|When|There|Therefore|One|[a-z])\b", match[1]
            ):
                subject = re.sub(r"^(The|An?) ", lambda m: m[1].lower() + " ", match[1])
                q = "What is " + subject + "?"
            else:
                continue
            answer = sentence(t)
            candidates.append((bool(condition or t.startswith("When ")), len(t) > 60, q, answer, b))
        if candidates:
            _, _, q, a, b = max(candidates, key=lambda x: x[:2])
            pg.add("qa", (q, a), b)
        if len(pg.elements) >= 6:
            break
    return pg if len(pg.elements) >= 2 else None


def build(chapters, title):
    from . import guide_books

    useful = [c for c in chapters if c["items"]]
    articles = [c for c in useful if c["items"][0].get("article")]
    regular = [c for c in useful if not c["items"][0].get("article")]
    pages = [topic(c) for c in regular]
    pages = [p for p in pages if p.evidence]
    all_items = [b for c in regular for b in c["items"]]
    example = worked_examples(all_items)
    if example:
        pages.append(example)
    if articles:
        pages.extend(guide_books.plan(articles))
    if len(regular) >= 3:
        review = revision(regular)
        if review:
            pages.append(review)
    # Do not discard an alternative value simply because the ranker preferred another.
    used = {i for pg in pages for i in pg.evidence}
    for c in regular:
        rest = [b for b in c["items"] if b["disposition"] == "conflicting" and b["id"] not in used]
        if rest:
            pg = next((p for p in pages if p.title == c["name"]), None)
            if pg:
                pg.add("sub", "Check differing claims")
                for b in rest:
                    pg.add("body", text(b), b)
    if not pages:
        raise ValueError("No readable guide topics")
    intro = Page(title)
    lead = choose(all_items, r"are distinguished by|is defined as|is an? ")
    if not articles:
        lead = choose(all_items, r"are distinguished by") or lead
        if lead and len(pages) > 2:
            intro.add("focus", sentence(text(lead)), lead)
    if len(pages) > 1:
        intro.add("sub", "Contents")
        entries = []
        for pg in pages:
            names = [pg.title]
            if sum(k == "note" for k, v in pg.elements) == 2:
                names.append(next(v for k, v in pg.elements if k == "sub"))
            entries.append("   /   ".join(names))
        intro.add("contents", entries)
    if articles:
        intro.add("sub", "How to read this guide")
        intro.add(
            "body",
            "Read the highlighted claims, then compare the supporting passages. Try each recall prompt before looking back. Numbers in parentheses point to the original PDF pages.",
        )
    elif 3 <= len(regular) <= 6:
        rows = []
        for c in regular:
            names = list(
                dict.fromkeys(
                    b["section"]
                    for b in c["items"]
                    if b["section"] and not COMPARISON.match(b["section"])
                )
            )
            fields_found = fields(c["items"])
            if fields_found and all("." in key for key, _, _ in fields_found):
                names = [key for key, _, _ in fields_found]
            if names:
                rows.append((c["name"], "  ·  ".join(names[:4])))
        if rows:
            intro.add("sub", "At a glance")
            intro.add("table", ("Topic", "Key terms and examples", rows))
    pages.insert(0, intro)
    used = {i for pg in pages for i in pg.evidence}
    for c in chapters:
        for b in c["blocks"]:
            if b["retained"] is not None and b["retained"] not in used:
                b.update(
                    disposition="abridged",
                    retained=None,
                    reason="Outside the selected research guide excerpts",
                )
            elif b["id"] in used:
                b["reason"] += ". Used as evidence for a guide excerpt or calculation."
    return pages
