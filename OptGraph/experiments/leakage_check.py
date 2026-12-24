"""Overlap between retrieval knowledge and test problems.

For every test problem the script finds the knowledge text that shares the most word 8-grams with
it. High overlap means that the graph or the cards contain the problem itself, not a pattern.
Knowledge added by online updates is reported separately, since it is derived from test problems.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_result import read_indexed_csv


def shingles(text, size=8):
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {tuple(words[start:start + size]) for start in range(len(words) - size + 1)}


def knowledge_texts(graph_path=None, cards_path=None):
    if graph_path:
        for node in json.loads(Path(graph_path).read_text(encoding="utf-8"))["nodes"]:
            yield node["id"], node.get("text") or node.get("snippet") or ""
    if cards_path:
        with Path(cards_path).open(encoding="utf-8-sig", newline="") as stream:
            for number, row in enumerate(csv.DictReader(stream), start=2):
                yield f"card_{number}", " ".join(value for value in row.values() if isinstance(value, str))


def check(queries, knowledge, threshold=0.2, size=8):
    index = {}
    for name, text in knowledge:
        for shingle in shingles(text, size):
            index.setdefault(shingle, set()).add(name)
    hits = []
    for row, query in queries.items():
        grams = shingles(query, size)
        counts = {}
        for gram in grams:
            for name in index.get(gram, ()):
                counts[name] = counts.get(name, 0) + 1
        if counts:
            name, shared = max(counts.items(), key=lambda item: (item[1], item[0]))
            if shared / len(grams) >= threshold:
                hits.append({"row_index": row, "knowledge": name, "overlap": round(shared / len(grams), 3)})
    return {
        "problems": len(queries), "flagged": len(hits),
        "flagged_from_online_updates": sum("adaptive_" in hit["knowledge"] for hit in hits),
        "hits": sorted(hits, key=lambda hit: -hit["overlap"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--cards", type=Path)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--query-column", default="Query")
    args = parser.parse_args()
    if not args.graph and not args.cards:
        parser.error("give --graph, --cards, or both")
    rows = read_indexed_csv(args.dataset, {args.query_column})
    queries = {index: row[args.query_column] for index, row in rows.items() if (row[args.query_column] or "").strip()}
    print(json.dumps(check(queries, knowledge_texts(args.graph, args.cards), args.threshold), indent=2))


if __name__ == "__main__":
    main()
