import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(BASE_DIR))

from evaluate_result import EXACT_TOL, REL_FLOOR, REL_TOL, finite_float, read_indexed_csv, read_predictions
from local_config import openai_base_url, require_api_key


GRAPH_DIR = Path(__file__).resolve().parent
DEFAULT_GRAPH = GRAPH_DIR / "or_benchmark_graphrag_adaptive.json"


SYSTEM_PROMPT = """You are an operations research modeling expert updating a GraphRAG knowledge base.
Your job is to read benchmark execution traces and extract reusable modeling knowledge.

Return strict JSON only. Do not use markdown.
The JSON schema is:
{
  "updates": [
    {
      "variant_id": "short_snake_case_id",
      "problem_type": "broad OR category",
      "variant": "specific modeling pattern name",
      "description": "when this pattern applies",
      "math_model": "compact mathematical modeling guidance",
      "code_snippet": "compact Python/Gurobi or Python/PuLP skeleton",
      "keywords": ["retrieval", "keywords"],
      "dataset_scope": ["dataset or application domain"],
      "evidence_problem_ids": ["prob_..."],
      "merge_into_variant_id": "id of an existing variant when this only refines it; null for a new pattern",
      "errors": [
        {
          "error_type": "short error type",
          "typical_error": "common modeling or coding mistake",
          "fix_hint": "actionable correction"
        }
      ]
    }
  ]
}

Rules:
- Prefer reusable patterns over copying one specific problem.
- Add a new variant only when the existing retrieved graph context was too generic, mismatched, or missed a recurring substructure. If the knowledge only refines a pattern that is already in the graph, set "merge_into_variant_id" to that variant instead of creating a new one.
- Typical errors should be concrete and searchable.
- The code snippet must be a compact skeleton written with PuLP, scipy.optimize, or plain Python (no Gurobi or Pyomo) and must print exactly one objective value using `print("result:", value)`.
- Do not include API keys, file paths, or benchmark labels except evidence problem ids.
- If traces do not justify new knowledge, return {"updates": []}.
"""


def compact_model_spec(model_spec: Any) -> Any:
    if not isinstance(model_spec, dict):
        return model_spec
    keep = {}
    for key in ["problem_summary", "problem_type", "objective", "decision_variables", "constraints", "assumptions"]:
        if key in model_spec:
            keep[key] = model_spec[key]
    return keep


def truncate(text: Any, limit: int = 1800) -> str:
    text = str(text or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]..."


def compact_rounds(execution_trace: list[dict]) -> list[dict[str, Any]]:
    """Every validation round of Eq. (12). Rejected rounds keep their code, since they carry the error."""
    rounds = []
    for entry in execution_trace:
        item = {key: entry.get(key) for key in ("round", "status", "answer", "accepted")}
        item["feedback"] = truncate(entry.get("feedback"), 600)
        if not entry.get("accepted"):
            item["code_excerpt"] = truncate(entry.get("solver_code"), 900)
            item["stderr"] = truncate((entry.get("output") or {}).get("stderr"), 400)
        rounds.append(item)
    return rounds


def build_trace(
    dataset_row: dict[str, str], pred: str, row_index: int, final_state: dict, query_column: str, include_label: bool = True,
) -> dict[str, Any]:
    """Build the execution trace xi of one problem.

    With `include_label=False` the trace holds only what Eq. (12) records (formulations, programs,
    outputs, answers, statuses, validation feedback); the reference answer is never exposed. This is
    the mode used by the per-problem graph update during inference.
    """
    model_spec = None
    solver_code = ""
    final_status = ""
    review = ""
    graph_context = []
    retry_counts = {}

    if final_state:
        model_spec = compact_model_spec(final_state.get("model_spec"))
        solver_code = final_state.get("solver_code") or ""
        final_status = final_state.get("final_status") or ""
        review = final_state.get("final_review_feedback") or ""
        retry_counts = {
            "model_retry_count": final_state.get("model_retry_count", 0),
            "code_retry_count": final_state.get("code_retry_count", 0),
            "repair_retry_count": final_state.get("repair_retry_count", 0),
        }
        for ctx in (final_state.get("graph_rag_context") or {}).get("ranked_contexts", [])[:2]:
            graph_context.append({
                "problem_type": ctx.get("problem_type"),
                "variant": ctx.get("variant"),
                "score": ctx.get("score"),
                "typical_errors": ctx.get("typical_errors", [])[:2],
                "fix_hints": ctx.get("fix_hints", [])[:2],
            })

    trace = {
        "problem_id": dataset_row.get("count") or dataset_row.get("Problem") or f"row_{row_index}",
        "row_index": row_index,
        "query": truncate(dataset_row[query_column], 1400),
        "prediction": pred,
        "final_status": final_status,
        "retry_counts": retry_counts,
        "retrieved_graph_context": graph_context,
        "model_spec": model_spec,
        "code_excerpt": truncate(solver_code, 1800),
        "validation_feedback": truncate(review, 900),
        "rounds": compact_rounds(final_state.get("execution_trace") or []) if final_state else [],
    }
    if include_label:
        label = dataset_row.get("Label", "")
        answer, target = finite_float(pred), finite_float(label)
        error = abs(answer - target) if answer is not None and target is not None else float("inf")
        trace.update({
            "label": label,
            "exact": error <= EXACT_TOL,
            "within_5_percent": target is not None and error / max(abs(target), REL_FLOOR) <= REL_TOL,
        })
    return trace


def select_traces(
    dataset: dict[int, dict[str, str]], preds: dict[int, str], log_dir: Path, max_traces: int, query_column: str,
) -> list[dict[str, Any]]:
    traces = []
    missing = 0
    nonnumeric = 0
    for index, prediction in sorted(preds.items()):
        row = dataset.get(index)
        if row is None:
            raise ValueError(f"Prediction row_index {index} is not in the experience dataset")
        query = (row[query_column] or "").strip()
        if not query or not (row["Label"] or "").strip():
            raise ValueError(f"Experience record {index} needs a nonempty query and label")
        if finite_float(row["Label"]) is None:
            nonnumeric += 1
            continue
        states = list((log_dir / str(index)).glob("final_state_*.json"))
        if not states:
            missing += 1
            continue
        if len(states) != 1:
            raise ValueError(f"Expected one final-state log for row_index {index}; found {len(states)}")
        state = json.loads(states[0].read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("row_index") != index or state.get("query_text") != query:
            raise ValueError(f"Final-state log does not match experience record {index}: {states[0]}")
        traces.append(build_trace(row, prediction, index, state, query_column))
    if missing:
        print(f"Skipped {missing} predictions without final-state logs.")
    if nonnumeric:
        print(f"Skipped {nonnumeric} experience records with non-numeric labels.")

    def priority(trace: dict) -> int:
        if not trace["within_5_percent"] or trace["final_status"] not in {"", "SUCCESS", "FALLBACK_SUCCESS"}:
            return 0
        if any(trace["retry_counts"].values()):
            return 1
        return 2

    return sorted(traces, key=priority)[:max_traces]


def existing_variants(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Id, name, type, and keywords of every Variant, so the model can name a merge target."""
    return [
        {
            "id": node["id"],
            "name": node.get("name", ""),
            "problem_type": node.get("problem_type", ""),
            "keywords": node.get("keywords", []),
        }
        for node in graph.get("nodes", [])
        if node.get("type") == "Variant"
    ]


def build_update_prompt(traces: list[dict[str, Any]], graph_meta: dict[str, Any], variants: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
    user_payload = {
        "task": "Update an OR GraphRAG knowledge base from completed experience-set traces.",
        "current_graph_meta": graph_meta,
        "existing_variants": variants or [],
        "trace_selection_policy": "Prefer failed, repaired, or hard cases; generalize them into reusable graph patterns.",
        "traces": traces,
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
    ]


def call_llm(messages: list[dict[str, str]], model: str) -> dict[str, Any]:
    client = OpenAI(api_key=require_api_key("OPENAI_API_KEY"), base_url=openai_base_url())
    params = {"model": model, "messages": messages}
    if model.lower().startswith("gpt-5"):
        params["max_completion_tokens"] = 6000
    else:
        params["temperature"] = 0
        params["max_tokens"] = 6000
    response = client.chat.completions.create(**params)
    text = response.choices[0].message.content or ""
    return parse_llm_json(text)


def parse_llm_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def slug(text: str, limit: int = 90) -> str:
    value = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(text))
    value = "_".join(part for part in value.split("_") if part)
    return value[:limit] or "unknown"


def node_id(prefix: str, text: str) -> str:
    return f"{prefix}_{slug(text)}"


def add_node(nodes: list[dict[str, Any]], seen: set[str], node: dict[str, Any]) -> None:
    if node["id"] in seen:
        return
    seen.add(node["id"])
    nodes.append(node)


def add_edge(edges: list[dict[str, Any]], seen: set[tuple[str, str, str]], source: str, target: str, relation: str, weight: float = 1.0) -> None:
    key = (source, target, relation)
    if key in seen:
        return
    seen.add(key)
    edges.append({
        "id": f"e_{len(edges) + 1:04d}",
        "source": source,
        "target": target,
        "type": relation,
        "weight": weight,
    })


def node_text(node: dict[str, Any]) -> str:
    return str(node.get("text") or node.get("snippet") or node.get("name") or "")


def semantic_similarity(left: Any, right: Any) -> float:
    """Dice coefficient of the content words of two texts, in [0, 1]."""
    a = " ".join(str(left or "").lower().split())
    b = " ".join(str(right or "").lower().split())
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    words_a = {token for token in re.findall(r"[a-zA-Z0-9_]+", a) if len(token) > 1}
    words_b = {token for token in re.findall(r"[a-zA-Z0-9_]+", b) if len(token) > 1}
    return 2 * len(words_a & words_b) / max(1, len(words_a) + len(words_b))


# A candidate node merges with an existing node when their content similarity reaches this value.
MERGE_SIMILARITY_THRESHOLD = 0.8


def find_merge_target(
    nodes: list[dict[str, Any]], candidate: dict[str, Any], edges: list[dict[str, Any]],
    parent_id: str = "", relation: str = "",
) -> dict[str, Any] | None:
    """Find the existing node that a candidate node merges with.

    Functional similarity means the same node type, and additionally the same problem-type family
    for a Variant or the same parent and relation for a member of a pattern chain. Semantic
    similarity is measured on the node content and must reach MERGE_SIMILARITY_THRESHOLD.
    """
    best = None
    for node in nodes:
        if node["type"] != candidate["type"]:
            continue
        if candidate["type"] == "Variant":
            if semantic_similarity(node.get("problem_type"), candidate.get("problem_type")) < 0.5:
                continue
            score = semantic_similarity(
                f"{node.get('name', '')} {node.get('problem_type', '')}",
                f"{candidate.get('name', '')} {candidate.get('problem_type', '')}",
            )
        else:
            if parent_id and not any(
                edge["source"] == parent_id and edge["target"] == node["id"] and edge["type"] == relation
                for edge in edges
            ):
                continue
            score = semantic_similarity(node_text(node), node_text(candidate))
        if score >= MERGE_SIMILARITY_THRESHOLD and (best is None or score > best[0]):
            best = (score, node)
    return best[1] if best else None


def apply_updates(graph: dict[str, Any], updates: list[dict[str, Any]], source_name: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Apply G <- G plus DeltaG (Eq. 14).

    A candidate node is inserted when the graph has no semantically and functionally similar node.
    Otherwise it is merged into that node: list attributes are combined and the candidate's
    relations are attached to the existing node, so the graph does not grow by duplicates.
    """
    new_graph = json.loads(json.dumps(graph, ensure_ascii=False))
    nodes = new_graph.setdefault("nodes", [])
    edges = new_graph.setdefault("edges", [])
    seen_nodes = {node["id"] for node in nodes}
    seen_edges = {(edge["source"], edge["target"], edge["type"]) for edge in edges}
    rag_rows = []
    report: dict[str, list[str]] = {"inserted_node_ids": [], "merged_node_ids": [], "added_edge_ids": []}

    def upsert_node(candidate: dict[str, Any], parent_id: str = "", relation: str = "", hint_id: str = "") -> str:
        if hint_id and hint_id in seen_nodes and any(node["id"] == hint_id and node["type"] == candidate["type"] for node in nodes):
            target_id = hint_id
        elif any(
            node["id"] == candidate["id"] and node["type"] == candidate["type"]
            # An id built from the variant and error type can repeat for different content.
            and (candidate["type"] == "Variant" or not node_text(node)
                 or semantic_similarity(node_text(node), node_text(candidate)) >= MERGE_SIMILARITY_THRESHOLD)
            for node in nodes
        ):
            target_id = candidate["id"]
        else:
            target = find_merge_target(nodes, candidate, edges, parent_id, relation)
            target_id = target["id"] if target else ""
        if target_id:
            target = next(node for node in nodes if node["id"] == target_id)
            for key in ("keywords", "dataset_scope", "evidence_problem_ids"):
                if isinstance(candidate.get(key), list):
                    target[key] = list(dict.fromkeys([*(target.get(key) or []), *candidate[key]]))
            if not node_text(target) and node_text(candidate):
                target["text"] = node_text(candidate)
            report["merged_node_ids"].append(target_id)
            return target_id
        base_id, suffix = candidate["id"], 2
        while candidate["id"] in seen_nodes:
            candidate["id"] = f"{base_id}_{suffix}"
            suffix += 1
        add_node(nodes, seen_nodes, candidate)
        report["inserted_node_ids"].append(candidate["id"])
        return candidate["id"]

    def link(source: str, target: str, relation: str, weight: float = 1.0) -> None:
        before = len(edges)
        add_edge(edges, seen_edges, source, target, relation, weight)
        if len(edges) > before:
            report["added_edge_ids"].append(edges[-1]["id"])

    for update in updates:
        variant_id_raw = update.get("variant_id") or update.get("variant") or "adaptive_variant"
        variant_slug = "adaptive_" + slug(variant_id_raw)
        problem_type = str(update.get("problem_type") or "Adaptive OR Pattern")
        variant = str(update.get("variant") or variant_id_raw)
        errors = update.get("errors") or []
        if not isinstance(errors, list) or not errors:
            errors = [{"error_type": "AdaptiveModelingRisk", "typical_error": "The pattern is applied without checking all stated constraints.", "fix_hint": "Verify objective, constraints, domains, and output value against the problem statement."}]

        pt_id = node_id("pt", problem_type)
        add_node(nodes, seen_nodes, {"id": pt_id, "type": "ProblemType", "name": problem_type})
        merge_hint = str(update.get("merge_into_variant_id") or "").strip()
        hint_ids = {node_id("var", merge_hint), node_id("var", "adaptive_" + merge_hint)} if merge_hint else set()
        hint_id = next(
            (node["id"] for node in nodes
             if node["type"] == "Variant" and (node["id"] in hint_ids or node.get("name", "").strip().lower() == merge_hint.lower())),
            "",
        )

        var_id = upsert_node({
            "id": node_id("var", variant_slug),
            "type": "Variant",
            "name": variant,
            "problem_type": problem_type,
            "keywords": update.get("keywords") or [],
            "dataset_scope": update.get("dataset_scope") or [],
            "source": source_name,
            "evidence_problem_ids": update.get("evidence_problem_ids") or [],
        }, hint_id=hint_id)
        problem_type_of_variant = next(
            (edge["source"] for edge in edges if edge["type"] == "has_variant" and edge["target"] == var_id), pt_id,
        )
        link(problem_type_of_variant, var_id, "has_variant")

        desc_id = upsert_node({
            "id": node_id("desc", variant_slug), "type": "ProblemDescription", "name": f"{variant} description",
            "text": update.get("description") or "",
        }, parent_id=var_id, relation="has_description")
        link(var_id, desc_id, "has_description")
        model_id = upsert_node({
            "id": node_id("model", variant_slug), "type": "MathModel", "name": f"{variant} model",
            "text": update.get("math_model") or "",
        }, parent_id=desc_id, relation="formulated_as")
        link(desc_id, model_id, "formulated_as")
        code_id = upsert_node({
            "id": node_id("code", variant_slug), "type": "CodeSnippet", "name": f"{variant} code skeleton",
            "language": "python-optimization", "snippet": update.get("code_snippet") or "",
        }, parent_id=model_id, relation="implemented_by")
        link(model_id, code_id, "implemented_by")

        for error in errors[:4]:
            error_type = str(error.get("error_type") or "AdaptiveModelingRisk")
            typical_error = str(error.get("typical_error") or "")
            fix_hint = str(error.get("fix_hint") or "")
            err_id = upsert_node({
                "id": node_id("err", f"{variant_slug}_{error_type}"), "type": "TypicalError",
                "name": error_type, "text": typical_error,
            })
            link(model_id, err_id, "prone_to", 0.9)
            fix_id = upsert_node({
                "id": node_id("fix", f"{variant_slug}_{error_type}"), "type": "FixHint",
                "name": f"{error_type} fix", "text": fix_hint,
            }, parent_id=err_id, relation="fix_with")
            link(err_id, fix_id, "fix_with", 0.95)
            link(fix_id, code_id, "implemented_by", 0.7)
            rag_rows.append({
                "id": f"adaptive_{len(rag_rows) + 1:03d}",
                "variant_id": variant_slug,
                "ProblemType": problem_type,
                "Variant": variant,
                "ProblemDescription": str(update.get("description") or ""),
                "MathModel": str(update.get("math_model") or ""),
                "CodeSnippet": str(update.get("code_snippet") or ""),
                "ErrorType": error_type,
                "TypicalError": typical_error,
                "FixHint": fix_hint,
                "DatasetScope": ";".join(update.get("dataset_scope") or []),
                "RetrievalText": " ".join([
                    problem_type,
                    variant,
                    str(update.get("description") or ""),
                    str(update.get("math_model") or ""),
                    " ".join(update.get("keywords") or []),
                    typical_error,
                    fix_hint,
                ]),
                "SourceSeed": source_name,
            })

    # A merged Variant keeps its existing Problem Type, so the candidate type may end up unused.
    used = {edge["source"] for edge in edges} | {edge["target"] for edge in edges}
    unused = [node for node in nodes if node["type"] == "ProblemType" and node["id"] not in used]
    if unused:
        nodes[:] = [node for node in nodes if node not in unused]

    meta = new_graph.setdefault("meta", {})
    meta["adaptive_update"] = {
        "source": source_name,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "added_update_count": len(updates),
        "added_rag_rows": len(rag_rows),
        "inserted_node_count": len(report["inserted_node_ids"]),
        "merged_node_count": len(report["merged_node_ids"]),
        "added_edge_count": len(report["added_edge_ids"]),
    }
    meta["adaptive_history"] = [*meta.get("adaptive_history", []), {
        "step": len(meta.get("adaptive_history", [])) + 1,
        "source": source_name,
        "inserted_node_ids": report["inserted_node_ids"],
        "merged_node_ids": report["merged_node_ids"],
        "added_edge_ids": report["added_edge_ids"],
    }]
    meta["node_count"] = len(nodes)
    meta["edge_count"] = len(edges)
    meta["pattern_count"] = sum(1 for node in nodes if node["type"] == "Variant")
    return new_graph, rag_rows


def write_rag_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptively update GraphRAG from an independent, labeled experience set.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True, help="evaluated_raw.csv from the experience run")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the graph, knowledge cards, and preview")
    parser.add_argument("--query-column", default="Query")
    parser.add_argument("--model", default="gpt-5.1")
    parser.add_argument("--max-traces", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.max_traces < 1:
        parser.error("--max-traces must be positive")
    if not args.log_dir.is_dir():
        parser.error(f"Log directory does not exist: {args.log_dir}")
    try:
        dataset = read_indexed_csv(args.dataset, {args.query_column, "Label"})
        preds = read_predictions(args.results)
        graph = json.loads(args.graph.read_text(encoding="utf-8"))
        traces = select_traces(dataset, preds, args.log_dir, args.max_traces, args.query_column)
        if not traces:
            raise ValueError("No predictions could be matched to final-state logs")
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Cannot prepare graph update: {exc}\n")
    messages = build_update_prompt(traces, graph.get("meta", {}), existing_variants(graph))

    preview = {
        "dataset": str(args.dataset),
        "result": str(args.results),
        "input_graph": str(args.graph),
        "log_dir": str(args.log_dir),
        "selected_trace_count": len(traces),
        "selected_problem_ids": [t["problem_id"] for t in traces],
        "messages": messages,
    }
    prompt_out = args.output_dir / "adaptive_update_prompt_preview.json"
    prompt_out.write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote prompt preview: {prompt_out}")
    print(f"Selected traces: {', '.join(preview['selected_problem_ids'])}")

    if args.dry_run:
        print("Dry run only. No LLM call and no graph update written.")
        return

    update_payload = call_llm(messages, args.model)
    updates = update_payload.get("updates") or []
    if not isinstance(updates, list):
        raise ValueError("LLM output field 'updates' must be a list.")

    new_graph, rag_rows = apply_updates(graph, updates, source_name=f"adaptive_update_from_{args.results.parent.name}")
    graph_out = args.output_dir / "or_benchmark_graphrag_adaptive.json"
    rag_out = args.output_dir / "adaptive_cards_delta.csv"
    graph_out.write_text(json.dumps(new_graph, ensure_ascii=False, indent=2), encoding="utf-8")
    write_rag_csv(rag_out, rag_rows)

    raw_out = graph_out.with_suffix(".llm_output.json")
    raw_out.write_text(json.dumps(update_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"LLM updates: {len(updates)}")
    print(f"Wrote updated graph: {graph_out}")
    print(f"Wrote adaptive RAG rows: {rag_out}")
    print(f"Wrote raw LLM output: {raw_out}")


if __name__ == "__main__":
    main()
