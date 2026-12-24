"""Usage feedback and pruning for the modeling graph.

Per-problem updates only ever add knowledge. This module records how each retrieved Variant
performed, turns the record into a small retrieval prior, and removes online additions that keep
failing. The usage statistics follow the applicability records of AlphaOPT (MIT License); pruning
low-value structure follows the idea of EvoOR-Agent. Both are reimplemented for this graph.

No reference answer is used. The outcome comes from the workflow itself: a result accepted in the
first validation round supports the retrieved Variants, and a failed or fallback run counts
against them. Results accepted after a repair are neutral.
"""

PRIOR_WEIGHT = 0.1
ONLINE_SOURCE = "online_update"


def run_outcome(final_state):
    """'supported', 'failed', or 'neutral' for one finished problem."""
    status = final_state.get("final_status")
    if status in {"FAILED", "FALLBACK_SUCCESS", "ERROR"}:
        return "failed"
    repairs = sum(final_state.get(key) or 0 for key in ("model_retry_count", "code_retry_count", "repair_retry_count"))
    return "supported" if status == "SUCCESS" and repairs == 0 else "neutral"


def record_usage(graph, variant_ids, outcome):
    if outcome not in {"supported", "failed", "neutral"}:
        raise ValueError(f"Unknown outcome: {outcome}")
    wanted = set(variant_ids)
    for node in graph["nodes"]:
        if node["id"] in wanted and node["type"] == "Variant":
            usage = node.setdefault("usage", {"supported": 0, "failed": 0, "neutral": 0})
            usage[outcome] += 1


def applicability_prior(node):
    """Smoothed support rate centered at zero, in (-0.5, 0.5); unused Variants get exactly zero."""
    usage = node.get("usage") or {}
    supported, failed = usage.get("supported", 0), usage.get("failed", 0)
    return (supported + 1) / (supported + failed + 2) - 0.5


def prune_online_variants(graph, min_uses=5, max_support=0.2):
    """Drop online Variants with enough decided uses and a low support rate.

    Seed knowledge is never removed, and neither is a node that a surviving Variant still reaches.
    """
    removed = {
        node["id"] for node in graph["nodes"]
        if node["type"] == "Variant" and str(node.get("source", "")).startswith(ONLINE_SOURCE)
        and (decided := sum((node.get("usage") or {}).get(key, 0) for key in ("supported", "failed"))) >= min_uses
        and node["usage"]["supported"] / decided <= max_support
    }
    if not removed:
        return []
    outgoing = {}
    for edge in graph["edges"]:
        outgoing.setdefault(edge["source"], []).append(edge["target"])

    def reachable(starts):
        seen, stack = set(starts), list(starts)
        while stack:
            for target in outgoing.get(stack.pop(), []):
                if target not in seen and target not in removed:
                    seen.add(target)
                    stack.append(target)
        return seen

    orphaned = reachable(removed) - removed
    kept_variants = [node["id"] for node in graph["nodes"] if node["type"] == "Variant" and node["id"] not in removed]
    dropped = removed | (orphaned - reachable(kept_variants))
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] not in dropped]
    graph["edges"] = [edge for edge in graph["edges"] if edge["source"] not in dropped and edge["target"] not in dropped]
    meta = graph.setdefault("meta", {})
    meta["node_count"], meta["edge_count"] = len(graph["nodes"]), len(graph["edges"])
    meta["pattern_count"] = len(kept_variants)
    meta["pruned_variant_ids"] = [*meta.get("pruned_variant_ids", []), *sorted(removed)]
    return sorted(removed)
