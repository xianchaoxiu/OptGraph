"""Launch the public workflows using explicit experiment settings."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.workflow_support import ROOT


DATASETS = {
    "nl4opt": "NL4OPT_old.csv",
    "industryor": "IndustryOR.csv",
    "optibench": "OptiBench_605.csv",
    "mamo-e": "MAMO_EasyLP_fixed.csv",
    "mamo-c": "MAMO_ComplexLP_fixed.csv",
    "optmath": "OptMATH_Bench.csv",
    # Not used in the OptGraph paper; create them with experiments/prepare_datasets.py.
    "logior": "LogiOR.csv",
    "nlp4lp": "NLP4LP.csv",
    "complexor": "ComplexOR.csv",
    "bwor": "BWOR.csv",
    "retailopt": "RetailOpt_190.csv",
}
WORKFLOWS = {
    "optgraph": ("WorkFlow.py",),
    "no-retrieval": ("-m", "experiments.WorkFlowNoRAG"),
    "vector-rag": ("-m", "experiments.WorkFlowRAG"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="nl4opt")
    parser.add_argument("--mode", choices=WORKFLOWS, default="optgraph")
    parser.add_argument("--validation", choices=("on", "off"), default="on")
    parser.add_argument("--max-samples", type=int, default=0, help="0 means the full dataset")
    parser.add_argument("--graph", type=Path, help="Graph snapshot (OptGraph only)")
    parser.add_argument("--cards", type=Path, help="Override the vector-card file")
    parser.add_argument(
        "--arm", choices=("legacy", "none", "flat", "structured", "graph"), default="legacy",
        help="Retrieval arm inside the OptGraph workflow. All arms share prompts and repair budget; the last four "
             "also share corpus and token cap. Use these arms, not --mode, for a controlled ablation.",
    )
    parser.add_argument("--online-update", choices=("on", "off"), default="off", help="Update the graph after each problem")
    parser.add_argument("--graph-feedback", action="store_true", help="Usage prior and pruning (needs --online-update on)")
    parser.add_argument("--prompt-profile", choices=("benchmark", "generic"), default="benchmark")
    parser.add_argument("--behavior-check", action="store_true", help="Give the validator perturbation evidence")
    parser.add_argument("--repair-guard", action="store_true", help="Reject repairs that drop problem data")
    parser.add_argument("--max-repair-rounds", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=0, help="Repeat index; recorded in the run name and configuration")
    parser.add_argument("--resume", default="", help="Name of an interrupted run under RESULT")
    parser.add_argument("--record-usage", action="store_true", help="Record tokens and time for each problem")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.max_samples < 0:
        parser.error("--max-samples must be nonnegative")
    if args.graph and args.mode != "optgraph":
        parser.error("--graph is used only in optgraph mode")
    if args.cards and args.mode == "no-retrieval":
        parser.error("--cards is not used in no-retrieval mode")
    if args.max_repair_rounds < 0:
        parser.error("--max-repair-rounds must be nonnegative")
    optgraph_only = {
        "--arm": args.arm != "legacy", "--online-update": args.online_update == "on", "--resume": bool(args.resume),
        "--behavior-check": args.behavior_check, "--repair-guard": args.repair_guard, "--record-usage": args.record_usage,
    }
    used = [name for name, is_used in optgraph_only.items() if is_used]
    if args.mode != "optgraph" and used:
        parser.error(f"only available in optgraph mode: {', '.join(used)}")
    if args.graph_feedback and args.online_update != "on":
        parser.error("--graph-feedback needs --online-update on")
    if args.arm == "none" and args.online_update == "on":
        parser.error("--online-update has no effect without retrieval")
    # Every switch that differs from the default appears in the run name.
    tag = [args.mode if args.mode != "optgraph" else f"optgraph-{args.arm}", f"val-{args.validation}"]
    tag += [name for name, is_used in (
        ("online", args.online_update == "on"), ("feedback", args.graph_feedback), ("behavior", args.behavior_check),
        ("guard", args.repair_guard), ("generic", args.prompt_profile == "generic"),
        (f"T{args.max_repair_rounds}", args.max_repair_rounds != 3), (f"rep{args.repeat}", args.repeat > 0),
    ) if is_used]
    env = os.environ.copy()
    dataset = ROOT / "Dataset" / DATASETS[args.dataset]
    env.update({
        "DATASET_FILENAME": dataset.name,
        "DATASET_PATH": str(dataset),
        "QUERY_COLUMN": "Query",
        "MAX_SAMPLES": str(args.max_samples),
        "START_SOURCE_ROW": "0",
        "END_SOURCE_ROW": "0",
        "RETRY_FROM_RESULT_PATH": "",
        "RETRY_ROWS_PATH": "",
        "ENABLE_VALIDATION_AGENT": "1" if args.validation == "on" else "0",
        "OPTGRAPH_RETRIEVAL_ARM": args.arm,
        "OPTGRAPH_ONLINE_UPDATE": "1" if args.online_update == "on" else "0",
        "OPTGRAPH_GRAPH_FEEDBACK": "1" if args.graph_feedback else "0",
        "OPTGRAPH_PROMPT_PROFILE": args.prompt_profile,
        "OPTGRAPH_BEHAVIOR_CHECK": "1" if args.behavior_check else "0",
        "OPTGRAPH_REPAIR_GUARD": "1" if args.repair_guard else "0",
        "OPTGRAPH_EVIDENCE_GATE": "1",
        "OPTGRAPH_CODE_SAFETY": "1",
        "OPTGRAPH_RESUME_RUN": args.resume,
        "OPTGRAPH_VALIDATE_ONLY": "0",
        "OPTGRAPH_MAX_REPAIR_ROUNDS": str(args.max_repair_rounds),
        "OPTGRAPH_RECORD_USAGE": "1" if args.record_usage else "0",
        "OPTGRAPH_ROW_INDICES": "",
        "OPTGRAPH_RUN_TAG": "_".join(tag),
        "OPTGRAPH_PROTOCOL_SEED": str(args.repeat) if args.repeat else "",
        "OPTGRAPH_SOURCE_MANIFEST": "",
        "PYTHONUTF8": "1",
    })
    if args.mode != "no-retrieval":
        default_cards = "NL4OPT_ModelingPattern_RAG.csv" if args.mode == "vector-rag" else "OR_Benchmark_ModelingPattern_RAG.csv"
        env["RAG_FILE_PATH"] = str(args.cards.resolve() if args.cards else ROOT / "RAG" / default_cards)
    if args.mode == "optgraph":
        default_graph = ROOT / "GraphRAGConstruction" / "or_benchmark_graphrag_merged.json"
        env["GRAPH_RAG_FILE_PATH"] = str(args.graph.resolve() if args.graph else default_graph)
    command = [sys.executable, "-B", *WORKFLOWS[args.mode]]
    if args.check_inputs:
        command.append("--check-inputs")
    raise SystemExit(subprocess.run(command, cwd=ROOT, env=env).returncode)


if __name__ == "__main__":
    main()

