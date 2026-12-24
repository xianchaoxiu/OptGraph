"""Release entry-point checks for the migrated reference workflows."""

import argparse
import hashlib
import json
from pathlib import Path

from local_config import get_setting, require_api_key


ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    file = Path(path).resolve()
    return {"path": str(file), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}


def configure_run(workflow, mode):
    parser = argparse.ArgumentParser(description=f"Run the original OptGraph {mode} control.")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    rows = workflow["load_queries_from_csv"](workflow["DATASET_PATH"], query_column=workflow["QUERY_COLUMN"])
    rows = workflow["filter_rows_for_run"](rows)
    if not rows:
        parser.error("No queries selected.")
    if mode == "vector_rag" and not workflow["RAG_ROWS"]:
        parser.error(f"No usable knowledge cards: {workflow['RAG_FILE_PATH']}")
    if args.check_inputs:
        if mode == "vector_rag":
            workflow["RAG_ENABLE_REAL_EMBEDDING"] = False
            context = workflow["retrieve_rag_examples"](rows[0][workflow["QUERY_COLUMN"]], workflow["RAG_ROWS"])
            if not context["top2"]:
                parser.error("No vector card retrieved for the first query.")
        print(f"{mode}: {len(rows)} selected queries; validation={workflow['ENABLE_VALIDATION_AGENT']}.")
        raise SystemExit(0)

    providers = {workflow["PROVIDER_MODELING"], workflow["PROVIDER_CODING"]}
    if workflow["ENABLE_VALIDATION_AGENT"]:
        providers.add(workflow["PROVIDER_JUDGE"])
    for provider in sorted(providers):
        require_api_key(workflow["PROVIDERS"][provider].api_key_env)

    config = {
        "mode": mode,
        "dataset": fingerprint(workflow["DATASET_PATH"]),
        "workflow": fingerprint(workflow["__file__"]),
        "validation_enabled": workflow["ENABLE_VALIDATION_AGENT"],
        "models": {
            "formulation": workflow["MODELING_MODEL"],
            "code_and_repair": workflow["CODING_MODEL"],
            "validator": workflow["JUDGE_MODEL"],
        },
        "prompt_profile": workflow["PROMPT_PROFILE"],
        "evidence_gate": workflow["EVIDENCE_GATE"],
        "max_repair_rounds": workflow["MAX_REPAIR_ROUNDS"],
        "protocol_seed": get_setting("OPTGRAPH_PROTOCOL_SEED") or None,
        "selected_row_indices": [row["_row_index"] for row in rows],
    }
    if mode == "vector_rag":
        config["vector_cards"] = fingerprint(workflow["RAG_FILE_PATH"])
    output_dir = Path(workflow["RESULT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run_config.json").open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
    return rows
