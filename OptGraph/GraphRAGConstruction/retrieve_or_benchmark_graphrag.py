"""Graph retrieval for the OptGraph modeling knowledge base.

The scoring follows Eq. (3)-(5) of the paper:

    S(P, v) = semantic relevance + modeling-pattern relevance,   v in V_var
    R_k(P)  = TopK S(P, v)
    K(P)    = union of the typed multi-hop neighborhood of v for v in R_k(P)

The neighborhood expansion follows the typed edges Variant -> ProblemDescription ->
MathModel -> TypicalError -> FixHint (up to four hops), collects the CodeSnippet
attached to the MathModel, and also lists ``similar_to`` Variants. The workflow
retrieves the top-2 Variants (``GRAPH_RAG_TOP_K``).

Both terms are computed from the graph itself. The semantic term compares the
problem statement with the text attached to a Variant; by default it is a lexical
TF-IDF cosine, and ``OPTGRAPH_GRAPH_SEMANTIC_EMBEDDING=1`` switches it to the same
API embedding model used for the vector knowledge cards. The pattern term measures
how many of the Variant's own modeling keywords the problem exhibits. No rule in
this module refers to a particular benchmark, dataset, or problem family by name.
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

try:
    from GraphRAGConstruction.graph_maintenance import applicability_prior
except ModuleNotFoundError:      # run as a script
    from graph_maintenance import applicability_prior


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_GRAPH_PATH = BASE_DIR / "or_benchmark_graphrag_merged.json"

# Weight of the modeling-pattern term relative to the semantic term in S(P, v).
PATTERN_WEIGHT = 0.5
# Keyword coverage saturates with this half-constant: one matched keyword is a
# weak signal, several matched keywords approach 1.0.
PATTERN_SATURATION = 3.0
# A multi-word keyword that appears verbatim counts twice as much as a single word.
PHRASE_KEYWORD_WEIGHT = 2.0

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at", "from",
    "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these",
    "those", "there", "each", "all", "any", "every", "has", "have", "had", "can", "could",
    "should", "must", "may", "will", "would", "if", "then", "than", "as", "per", "not", "no",
    "what", "which", "who", "whom", "how", "many", "much", "into", "between", "among", "about",
    "over", "under", "up", "down", "out", "also", "so", "such", "other", "others", "some",
    "more", "most", "less", "least", "one", "two", "three", "given", "let", "use", "used",
    "using", "find", "determine", "compute", "calculate", "assume", "you", "your", "company",
    "problem", "formulate", "model", "optimization", "optimize", "maximize", "minimize",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())


def content_tokens(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOPWORDS and len(token) > 1}


def overlap_score(query: str, texts: Iterable[str]) -> float:
    """Fraction of query tokens that occur in the linked texts (kept for callers that report it)."""
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return 0.0
    doc_tokens = set()
    for text in texts:
        doc_tokens.update(tokenize(text))
    return len(q_tokens & doc_tokens) / max(1, len(q_tokens))


def _term_frequencies(text: str) -> dict[str, float]:
    counts: dict[str, int] = defaultdict(int)
    for token in content_tokens(text):
        # Light normalisation so that "costs" and "cost" compare equal.
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        counts[token] += 1
    if not counts:
        return {}
    return {token: 1.0 + math.log(count) for token, count in counts.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(weight * b.get(token, 0.0) for token, weight in a.items())
    norm = math.sqrt(sum(w * w for w in a.values())) * math.sqrt(sum(w * w for w in b.values()))
    return dot / norm if norm else 0.0


def lexical_similarity(left: str, right: str) -> float:
    """Cosine similarity of log-scaled content-word frequencies in [0, 1]."""
    return max(0.0, cosine(_term_frequencies(left), _term_frequencies(right)))


def vector_cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(x * y for x, y in zip(left, right))
    norm = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(y * y for y in right))
    if not norm:
        return 0.0
    return (dot / norm + 1.0) / 2.0


def semantic_similarity(query: str, texts: Iterable[str], embedding_func: Callable[[str], list[float]] | None = None) -> float:
    """Semantic relevance between the problem and a node's linked texts.

    Uses `embedding_func` when one is supplied and falls back to lexical cosine otherwise.
    """
    text = " ".join(part for part in texts if part)
    if not (query or "").strip() or not text.strip():
        return 0.0
    if embedding_func is not None:
        try:
            return vector_cosine(embedding_func(query), embedding_func(text))
        except Exception:
            pass
    return lexical_similarity(query, text)


def looks_like_direct_calculation(query: str) -> bool:
    """A deterministic computation is not an optimization problem; this is a property of the task, not of a dataset."""
    q = (query or "").lower()
    direct_markers = [
        r"\bhow many\b",
        r"\bhow much\b",
        r"\bcalculate\b",
        r"\bcompute\b",
        r"\bdetermine\b",
        r"\bavailable in total\b",
        r"\bby the start of\b",
        r"\bassuming\b",
        r"\bin total\b",
        r"\bwhat is the total\b",
    ]
    optimization_markers = [
        r"\bmaximize\b",
        r"\bminimize\b",
        r"\boptimal\b",
        r"\boptimize\b",
        r"\bdecision\b",
        r"\bobjective\b",
        r"\blp\b",
        r"\bmilp\b",
    ]
    has_direct = any(re.search(pattern, q) for pattern in direct_markers)
    has_optimization = any(re.search(pattern, q) for pattern in optimization_markers)
    return has_direct and not has_optimization


def keyword_coverage(query: str, keywords: list[str]) -> float:
    """Saturating coverage of a Variant's modeling keywords by the problem statement."""
    q = (query or "").lower()
    q_tokens = set(tokenize(q))
    matched = 0.0
    for keyword in keywords or []:
        kw = str(keyword).lower().strip()
        if not kw:
            continue
        hit = kw in q if " " in kw else kw in q_tokens
        if hit:
            matched += PHRASE_KEYWORD_WEIGHT if " " in kw else 1.0
    return matched / (matched + PATTERN_SATURATION)


def pattern_relevance(query: str, node: dict) -> float:
    """Modeling-pattern relevance between the problem and a Variant node."""
    relevance = keyword_coverage(query, node.get("keywords") or [])
    problem_type = (node.get("problem_type") or "").lower()
    if looks_like_direct_calculation(query):
        if "calculation" in problem_type or "deterministic" in problem_type:
            relevance += 0.3
        else:
            relevance -= 0.08
    return relevance


def variant_relevance(query: str, node: dict, linked_texts: list[str], embedding_func=None) -> dict:
    """S(P, v) for one Variant node, split into its semantic and pattern terms."""
    semantic = semantic_similarity(query, linked_texts, embedding_func)
    pattern = pattern_relevance(query, node)
    return {"score": semantic + PATTERN_WEIGHT * pattern, "semantic_score": semantic, "pattern_score": pattern}


def load_graph(path: Path | None = None) -> dict:
    graph_path = DEFAULT_GRAPH_PATH if path is None else path
    return json.loads(Path(graph_path).read_text(encoding="utf-8"))


def index_graph(graph: dict) -> tuple[dict, dict]:
    nodes = {node["id"]: node for node in graph["nodes"]}
    outgoing = defaultdict(list)
    for edge in graph["edges"]:
        outgoing[edge["source"]].append(edge)
    return nodes, outgoing


def _linked_variant_texts(node: dict, outgoing: dict, nodes: dict) -> list[str]:
    texts = [
        node.get("name", ""),
        node.get("problem_type", ""),
        " ".join(node.get("keywords", [])),
    ]
    for edge in outgoing.get(node["id"], []):
        target = nodes.get(edge["target"])
        if target and target["type"] in {"ProblemDescription", "MathModel"}:
            texts.append(target.get("text", ""))
    return texts


def rank_variants(graph: dict, query: str, top_k: int = 3, embedding_func=None, prior_weight: float = 0.0) -> list[dict]:
    """R_k(P): the top-k Variant nodes by S(P, v), optionally adjusted by past usefulness."""
    scored = []
    nodes, outgoing = index_graph(graph)
    for node in graph["nodes"]:
        if node["type"] != "Variant":
            continue
        relevance = variant_relevance(query, node, _linked_variant_texts(node, outgoing, nodes), embedding_func)
        relevance["score"] += prior_weight * applicability_prior(node)
        scored.append({**relevance, "node": node})
    scored.sort(key=lambda item: (item["score"], item["node"]["id"]), reverse=True)
    return scored[:top_k]


def collect_variant_context(graph: dict, variant_id: str) -> dict:
    """Typed multi-hop neighborhood of a Variant.

    Walks Variant -> ProblemDescription -> MathModel, then collects the MathModel's
    CodeSnippet, its TypicalError nodes, and each error's FixHint (four hops), and
    finally the Variant's ``similar_to`` neighbours.
    """
    nodes, outgoing = index_graph(graph)
    variant = nodes[variant_id]
    context = {
        "variant_id": variant_id,
        "problem_type": variant.get("problem_type", ""),
        "variant": variant.get("name", ""),
        "description": "",
        "math_model": "",
        "code_snippet": "",
        "typical_errors": [],
        "fix_hints": [],
        "similar_variants": [],
        "dataset_scope": variant.get("dataset_scope", []),
    }

    for edge in outgoing[variant_id]:
        target = nodes[edge["target"]]
        if edge["type"] == "has_description":
            if context["description"]:
                context["description"] += "\n---\n" + target.get("text", "")
            else:
                context["description"] = target.get("text", "")
            for edge2 in outgoing[target["id"]]:
                model_node = nodes[edge2["target"]]
                if edge2["type"] != "formulated_as":
                    continue
                if context["math_model"]:
                    context["math_model"] += "\n---\n" + model_node.get("text", "")
                else:
                    context["math_model"] = model_node.get("text", "")
                for edge3 in outgoing[model_node["id"]]:
                    target3 = nodes[edge3["target"]]
                    if edge3["type"] == "implemented_by" and target3["type"] == "CodeSnippet" and not context["code_snippet"]:
                        context["code_snippet"] = target3.get("snippet", "")
                    elif edge3["type"] == "prone_to":
                        context["typical_errors"].append({
                            "error_type": target3.get("name", ""),
                            "text": target3.get("text", ""),
                        })
                        for edge4 in outgoing[target3["id"]]:
                            fix = nodes[edge4["target"]]
                            if edge4["type"] == "fix_with":
                                context["fix_hints"].append({
                                    "error_type": target3.get("name", ""),
                                    "text": fix.get("text", ""),
                                })
        elif edge["type"] == "similar_to" and target["type"] == "Variant":
            context["similar_variants"].append({
                "variant": target.get("name", ""),
                "problem_type": target.get("problem_type", ""),
                "weight": edge.get("weight", 1.0),
            })

    context["typical_errors"] = context["typical_errors"][:3]
    context["fix_hints"] = context["fix_hints"][:3]
    context["similar_variants"] = sorted(
        context["similar_variants"],
        key=lambda item: item.get("weight", 0),
        reverse=True,
    )[:3]
    return context


def retrieve_graph_context(
    query: str,
    top_k: int = 3,
    graph_path: Path | None = None,
    graph: dict | None = None,
    embedding_func=None,
    prior_weight: float = 0.0,
) -> dict:
    """K(P) for a problem: the ranked Variant contexts and their neighborhoods.

    `graph` lets callers pass the current in-memory graph G^(q-1); `graph_path` loads a snapshot.
    """
    if graph is None:
        graph = load_graph(graph_path)
    ranked = rank_variants(graph, query, top_k=top_k, embedding_func=embedding_func, prior_weight=prior_weight)
    contexts = []
    for item in ranked:
        context = collect_variant_context(graph, item["node"]["id"])
        context["score"] = item["score"]
        context["semantic_score"] = item["semantic_score"]
        context["pattern_score"] = item["pattern_score"]
        contexts.append(context)
    return {
        "graph": graph.get("meta", {}),
        "ranked_contexts": contexts,
    }


def retrieve_error_aware_context(graph: dict, query: str, feedback: str = "", top_k: int = 3) -> list[dict]:
    """K_err(P): Typical Error and Fix Hint nodes for a rejected result.

    Errors are ranked by relevance to the validation feedback first and to the problem second,
    so that the repair agent sees the errors that actually match the observed failure.
    """
    nodes, outgoing = index_graph(graph)
    incoming = defaultdict(list)
    for edge in graph["edges"]:
        incoming[edge["target"]].append(edge)
    owner = {}
    for edge in graph["edges"]:
        if edge["type"] == "prone_to":
            owner[edge["target"]] = edge["source"]

    ranked = []
    for node in graph["nodes"]:
        if node["type"] != "TypicalError":
            continue
        fix_texts = [
            nodes[edge["target"]].get("text", "")
            for edge in outgoing.get(node["id"], [])
            if edge["type"] == "fix_with" and edge["target"] in nodes
        ]
        error_texts = [node.get("name", ""), node.get("text", ""), *fix_texts]
        score = 0.5 * semantic_similarity(query, error_texts)
        if (feedback or "").strip():
            score += semantic_similarity(feedback, error_texts)
        ranked.append((score, node, fix_texts))
    ranked.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)

    results = []
    for score, error, fix_texts in ranked[:top_k]:
        variant = nodes.get(owner.get(error["id"]), {})
        results.append({
            "score": round(score, 4),
            "error_type": error.get("name", ""),
            "typical_error": error.get("text", ""),
            "fix_hints": [text for text in dict.fromkeys(fix_texts) if text][:2],
            "related_variant": variant.get("name", ""),
        })
    return results


def format_error_aware_context(entries: list[dict]) -> str:
    """Text block injected into the repair agent prompt."""
    if not entries:
        return "No error-aware graph knowledge retrieved."
    lines = []
    for i, entry in enumerate(entries, start=1):
        hints = "\n".join(f"  - {hint}" for hint in entry.get("fix_hints") or []) or "  - N/A"
        lines.append(
            f"[Error-Aware Knowledge {i}; score={entry.get('score', 0):.3f}]\n"
            f"Related Pattern: {entry.get('related_variant', '')}\n"
            f"Typical Error ({entry.get('error_type', '')}): {entry.get('typical_error', '')}\n"
            f"Fix Hints:\n{hints}"
        )
    return "\n\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve OR benchmark GraphRAG context.")
    parser.add_argument("query", help="Natural language optimization problem")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--graph-path", default="")
    parser.add_argument("--feedback", default="", help="Validation feedback used to rank error-aware knowledge")
    args = parser.parse_args()

    path = Path(args.graph_path) if args.graph_path else None
    payload = retrieve_graph_context(args.query, args.top_k, path)
    if args.feedback:
        payload["error_aware_context"] = retrieve_error_aware_context(load_graph(path), args.query, args.feedback, args.top_k)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
