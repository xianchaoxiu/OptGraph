"""Launch the public workflows using explicit experiment settings."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from experiments.workflow_support import ROOT


DATASETS = {
    "nl4opt": "NL4OPT_old.csv",
    "industryor": "IndustryOR.csv",
    "optibench": "OptiBench_605.csv",
    "mamo-e": "MAMO_EasyLP_fixed.csv",
    "mamo-c": "MAMO_ComplexLP_fixed.csv",
    "optmath": "OptMATH_Bench.csv",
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
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.max_samples < 0:
        parser.error("--max-samples must be nonnegative")
    if args.graph and args.mode != "optgraph":
        parser.error("--graph is used only in optgraph mode")
    if args.cards and args.mode == "no-retrieval":
        parser.error("--cards is not used in no-retrieval mode")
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
        "OPTGRAPH_RETRIEVAL_ARM": "legacy",
        "OPTGRAPH_VALIDATE_ONLY": "0",
        "OPTGRAPH_MAX_REPAIR_ROUNDS": "3",
        "OPTGRAPH_RECORD_USAGE": "0",
        "OPTGRAPH_ROW_INDICES": "",
        "OPTGRAPH_RUN_TAG": "",
        "OPTGRAPH_PROTOCOL_SEED": "",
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

