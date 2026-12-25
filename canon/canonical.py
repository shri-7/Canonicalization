"""Conservative, source-grounded concept grouping and prerequisite ordering."""

from collections import defaultdict
from time import perf_counter
import re

import networkx as nx
import numpy as np

VISUAL = {"figure", "diagram", "scan"}
STRUCTURE = {"heading", "folio"}
GENERIC = {"introduction", "summary", "overview", "conclusion", "examples", "contents", "review"}
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?:%|\s?[A-Za-z]+)?")
NEGATION = re.compile(r"\b(?:not|never|cannot|without|no|false|fails?)\b|n't\b", re.I)
PREREQ = re.compile(
    r"\b(?:requires?|prerequisites?|depends on|assumes?|builds on)\s*[:\-]?\s*(?:a |the )?", re.I
)


def heading_key(title):
    title = re.sub(r"^(?:chapter|part|unit)\s+[\divxlc]+[\s.:·–-]+", "", title, flags=re.I)
    name = " ".join(title.split()).casefold()
    # A narrowly defined nominal alternation, e.g. "propagation of errors".
    match = re.fullmatch(r"([a-z]+(?:tion|ment|ing)) of ([a-z]+)", name)
    return f"{match[2]} {match[1]}" if match else name


def equivalence(text):
    # Preserve identifiers, punctuation, entities, quantities and modality.
    # These variants are equivalent only when the entire remaining string matches.
    return re.sub(r"^(.+?) (?:is defined as|is by definition) ", r"\1 is ", text)


def _topic(name):
    return re.sub(r"^(?:introduction to|fundamentals of|basics of) | (?:basics|fundamentals)$", "", name)


def group(blocks):
    """Compare only headings sharing a core term sequence. Require body evidence for variants."""
    groups, aliases = {}, defaultdict(list)
    for b in blocks:
        title = b["heading"] or b["title"]
        key = heading_key(title)
        if key in GENERIC or re.fullmatch(r"(?:page|chapter|unit|part) \d+", key):
            key = f"{b['source_id']}/{key}"
        c = groups.setdefault(key, dict(name=title, blocks=[], items=[], key=key))
        c["blocks"].append(b)
    result = {}
    for key, c in groups.items():
        core = _topic(key)
        phrases, vectors = set(), []
        for b in c["blocks"]:
            if b["category"] != "paragraph":
                continue
            tokens = re.findall(r"\w+", b["normalized"].casefold())
            phrases.update(zip(tokens, tokens[1:], tokens[2:]))
            if b.get("vector") is not None:
                vectors.append(b["vector"])
        mean = np.mean(vectors, axis=0) if vectors else None
        if mean is not None:
            mean /= max(1e-8, float(np.linalg.norm(mean)))
        for other, known, centroid in aliases[core]:
            overlap = len(known & phrases)
            aligned = mean is not None and centroid is not None and float(centroid @ mean) >= 0.72
            if overlap >= 3 or (overlap >= 1 and aligned):
                for b in c["blocks"]:
                    b["group_rule"] = "Related heading and shared phrases" + (
                        " with vector support" if aligned else ""
                    )
                other["blocks"].extend(c["blocks"])
                break
        else:
            aliases[core].append((c, phrases, mean))
            result[key] = c
    return result


def _signature(text):
    words = re.findall(r"\w+", NUMBER.sub(" ", NEGATION.sub(" ", text)).casefold())
    return " ".join(w.removesuffix("s") for w in words if w not in ("do", "does", "did"))


def deduplicate(groups):
    for c in groups.values():
        seen, claims, aliases = {}, {}, {}
        for b in c["blocks"]:
            kind, text = b["category"], b["normalized"]
            b.update(disposition="preserved", reason="Distinct source block", retained=b["id"])
            if b.get("omit"):
                b.update(disposition="excluded", reason=b["omit"], retained=None)
                continue
            if b.get("join_to"):
                b.update(disposition="joined", reason="Wrapped line restored to its paragraph",
                         retained=aliases.get(b["join_to"], b["join_to"]))
                continue
            if kind in STRUCTURE or kind == "failed":
                b.update(
                    disposition="failed" if kind == "failed" else "excluded",
                    retained=None,
                    reason={
                        "failed": "No recoverable block. Review source page.",
                        "heading": "Used for chapter or section structure",
                        "folio": "Physical page marker",
                    }[kind],
                )
                continue
            section = b["section"]
            key = (section, kind, text)
            if kind in VISUAL:
                key = (section, kind, b["digest"])
            elif kind in {"equation", "code", "table", "list"}:
                # Repeated instructions and steps can be intentional.
                key = (kind, b["id"])
            elif kind == "paragraph":
                key = (section, kind, equivalence(text))
            if kind == "facsimile":
                key = (kind, b["digest"])
            if key in seen and (kind in VISUAL or len(text.split()) >= 4 or kind == "caption"):
                item = seen[key]
                b.update(
                    disposition="merged",
                    retained=item["id"],
                    reason="Identical rendered image"
                    if kind in VISUAL
                    else "Exact text in this section"
                    if text == item["normalized"]
                    else "Same definition after removing definition marker",
                )
                aliases[b["id"]] = item["id"]
                item["support"].append(b)
                continue
            b["support"] = [b.copy()]
            seen[key] = b
            if kind == "paragraph":
                frame = _signature(text)
                value = (tuple(NUMBER.findall(text)), bool(NEGATION.search(text)))
                if len(frame.split()) >= 2 and frame in claims and claims[frame][0] != value:
                    for row in (b, claims[frame][1]):
                        row.update(disposition="conflicting", reason="Check differing value or polarity")
                elif c["items"]:
                    b.update(disposition="complementary", reason="Additional text under the same topic")
                claims[frame] = value, b
            c["items"].append(b)
        # Keep the prerequisite line before the explanation when sources are combined.
        c["items"].sort(
            key=lambda b: 0
            if not b["section"] and re.match(r"^prerequisites?:", b["normalized"], re.I)
            else 1
        )


def order(groups):
    """Explicit references give direction. Shared terminology alone only connects parts."""
    graph, parts = nx.DiGraph(), nx.Graph()
    graph.add_nodes_from(groups)
    parts.add_nodes_from(groups)
    first, headings, definitions, by_source = {}, defaultdict(list), set(), defaultdict(list)
    for key, c in groups.items():
        name = c["name"].casefold()
        if name and name not in GENERIC and key == heading_key(name):
            headings[name.split()[0]].append((name, key))
        for b in c["blocks"]:
            by_source[b["source_id"]].append((b["page_no"], b["ordinal"], key, b["id"]))
            if (
                b["normalized"]
                .casefold()
                .startswith((name + " is ", name + " means ", name + " refers to "))
            ):
                definitions.add(key)
        for token in (
            set(re.findall(r"\w{5,}", name))
            - GENERIC
            - {"chapter", "section", "fundamentals", "basics", "applications"}
        ):
            parts.add_edge(first.setdefault(token, key), key)
    for key, c in groups.items():
        for b in c["blocks"]:
            if b["category"] != "paragraph":
                continue
            text = b["normalized"].casefold()
            for match in re.finditer(r"\S+", text):
                for name, other in headings.get(match[0].rstrip(".,?!:"), ()):
                    end = match.start() + len(name)
                    if (
                        other == key
                        or not text.startswith(name, match.start())
                        or text[end : end + 1].isalnum()
                    ):
                        continue
                    parts.add_edge(other, key)
                    prefix = text[: match.start()]
                    if NEGATION.search(prefix.split(".")[-1]):
                        continue
                    if any(m.end() == match.start() for m in PREREQ.finditer(prefix)):
                        graph.add_edge(other, key, evidence=b["id"], rule="Explicit prerequisite")
                    elif other in definitions and len(name) >= 5 and not graph.has_edge(other, key):
                        graph.add_edge(other, key, evidence=b["id"], rule="Definition before reference")
    pairs = defaultdict(dict)
    for sid, seq in by_source.items():
        seq.sort()
        for left, right in zip(seq, seq[1:]):
            if left[2] != right[2]:
                pairs[left[2], right[2]][sid] = right[3]
    for (left, right), votes in pairs.items():
        if len(votes) >= 2 and not pairs.get((right, left)) and not graph.has_edge(left, right):
            parts.add_edge(left, right)
            graph.add_edge(left, right, evidence=next(iter(votes.values())), rule="Repeated source order")
    rank = {k: i for i, k in enumerate(groups)}
    chapters = []
    for part, component in enumerate(nx.connected_components(parts), 1):
        dag = nx.condensation(graph.subgraph(component))
        for node in nx.lexicographical_topological_sort(
            dag, key=lambda n: min(rank[k] for k in dag.nodes[n]["members"])
        ):
            members = dag.nodes[node]["members"]
            for k in sorted(members, key=rank.get):
                c = groups[k]
                c.update(part=part, chapter=len(chapters) + 1, cycle=len(members) > 1)
                chapters.append(c)
    edges = [
        (groups[a]["chapter"], groups[b]["chapter"], info["evidence"], info["rule"])
        for a, b, info in graph.edges(data=True)
    ]
    return chapters, edges


def assemble(blocks, progress=lambda _: None):
    timings = {}

    def measure(name, fn, arg):
        progress(name)
        start = perf_counter()
        result = fn(arg)
        timings[name] = (perf_counter() - start) * 1000
        return result

    groups = measure("Grouping concepts", group, blocks)
    measure("Checking duplicates", deduplicate, groups)
    chapters, edges = measure("Ordering chapters", order, groups)
    for b in blocks:
        if b.get("group_rule"):
            b["reason"] += ". " + b["group_rule"]
    return chapters, edges, timings
