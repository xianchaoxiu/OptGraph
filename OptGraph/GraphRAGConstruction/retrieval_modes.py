"""Compare retrieval arms with a shared corpus and context token limit."""

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from GraphRAGConstruction.retrieve_or_benchmark_graphrag import index_graph, load_graph, tokenize


RELATIONS = (("has_description",), ("formulated_as",), ("implemented_by", "prone_to"), ("fix_with",))
CONTENT_TYPES = {"ProblemDescription", "MathModel", "CodeSnippet", "TypicalError", "FixHint"}
ARMS = ("none", "flat", "structured", "graph")
TOKENIZER = "cl100k_base"


def rank(query, candidates, limit):
    query_terms = Counter(tokenize(query))
    hits = []
    for key, counts, norm in candidates:
        score = sum(count * counts.get(word, 0) for word, count in query_terms.items())
        if score and norm:
            hits.append((score / norm, key))
    return sorted(hits, key=lambda hit: (-hit[0], hit[1]))[:limit]


def vector(key, content):
    counts = Counter(tokenize(content))
    return key, counts, math.sqrt(sum(value * value for value in counts.values()))


@dataclass
class Retrieved:
    text: str
    node_ids: list[str]
    node_types: list[str]
    tokens: int


class MatchedRetriever:
    def __init__(self, path: Path | None, top_k: int, token_cap: int, graph: dict | None = None):
        import tiktoken

        # `graph` is the current in-memory graph G^(q-1); `path` loads a snapshot.
        self.nodes, self.outgoing = index_graph(graph if graph is not None else load_graph(path))
        self.top_k = top_k
        self.token_cap = token_cap
        self.encoding = tiktoken.get_encoding(TOKENIZER)
        self.text = {
            node_id: f"{node['type']}: {node.get('text') or node.get('snippet') or node.get('name') or ''}".strip()
            for node_id, node in self.nodes.items() if node["type"] in CONTENT_TYPES
        }
        self.variants = {
            node_id: tuple(dict.fromkeys(self.expand(node_id)))
            for node_id, node in self.nodes.items() if node["type"] == "Variant"
        }
        eligible = {node for record in self.variants.values() for node in record}
        self.flat = [vector(node, self.text[node]) for node in sorted(eligible)]
        self.seeds = [
            vector(seed, self.nodes[seed].get("name", "") + " " + " ".join(
                self.text[node] for node in record if self.nodes[node]["type"] == "ProblemDescription"
            ))
            for seed, record in self.variants.items() if record
        ]
        if not self.seeds:
            raise ValueError(f"No usable modeling knowledge in {path}")

    def expand(self, seed):
        frontier = [seed]
        for allowed in RELATIONS:
            frontier = list(dict.fromkeys(
                edge["target"] for node_id in frontier for edge in self.outgoing[node_id]
                if edge["type"] in allowed and edge["target"] in self.text
            ))
            yield from frontier

    def retrieve(self, query, arm):
        if arm == "none":
            return Retrieved("", [], [], 0)
        if arm == "flat":
            nodes = [node for _, node in rank(query, self.flat, self.top_k)]
        elif arm == "structured":
            nodes = [node for _, seed in rank(query, self.seeds, self.top_k)
                     for node in self.variants[seed]]
        elif arm == "graph":
            seeds = [seed for _, seed in rank(query, self.seeds, self.top_k)]
            # One typed variant-neighbor hop; the record arm reads seed records only.
            neighbors = sorted(
                (edge for seed in seeds for edge in self.outgoing[seed]
                 if edge["type"] == "similar_to" and self.variants.get(edge["target"])),
                key=lambda edge: (-edge.get("weight", 1.0), edge["target"]),
            )
            extra = [node for node in dict.fromkeys(edge["target"] for edge in neighbors) if node not in seeds]
            # Keep the strongest seed first and give connected knowledge a chance under the same cap.
            ordered = seeds[:1] + extra[:self.top_k] + seeds[1:]
            nodes = [node for seed in ordered for node in self.expand(seed)]
        else:
            raise ValueError(f"Unknown retrieval arm: {arm}")

        parts, kept = [], []
        for node in dict.fromkeys(nodes):
            line = self.text[node]
            candidate = "\n\n".join([*parts, line])
            if len(self.encoding.encode_ordinary(candidate)) > self.token_cap:
                if parts:
                    continue
                line = self.encoding.decode(self.encoding.encode_ordinary(line)[:self.token_cap]).rstrip("\ufffd")
                while len(self.encoding.encode_ordinary(line)) > self.token_cap:
                    line = line[:-1]
            if line:
                parts.append(line)
                kept.append(node)
        text = "\n\n".join(parts)
        return Retrieved(text, kept, [self.nodes[node]["type"] for node in kept],
                         len(self.encoding.encode_ordinary(text)))
