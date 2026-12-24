"""What verification and repair changed, problem by problem.

"Repair success rate" counts every triggered problem that ends up correct, including those that
were already correct before the repair. This script compares the first executed answer with the
final answer, so gains and losses are visible separately. It reads the final_state logs.
"""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.compare_runs import is_correct, load_labels


def transitions(labels, log_dir, criterion="exact"):
    names = ("correct_to_correct", "wrong_to_correct", "correct_to_wrong", "wrong_to_wrong")
    triggered, untouched, missing = dict.fromkeys(names, 0), {"correct": 0, "wrong": 0}, 0
    for index, label in labels.items():
        files = list((Path(log_dir) / str(index)).glob("final_state_*.json"))
        state = json.loads(files[0].read_text(encoding="utf-8")) if len(files) == 1 else {}
        attempts = state.get("execution_attempts") or []
        if not attempts:
            missing += 1
            continue
        after = is_correct(state.get("extracted_value"), label, criterion)
        repairs = sum(state.get(key) or 0 for key in ("model_retry_count", "code_retry_count", "repair_retry_count"))
        if not repairs:
            untouched["correct" if after else "wrong"] += 1
            continue
        before = is_correct(attempts[0].get("extracted_value"), label, criterion)
        triggered[f"{'correct' if before else 'wrong'}_to_{'correct' if after else 'wrong'}"] += 1
    count = sum(triggered.values())
    started_wrong = triggered["wrong_to_correct"] + triggered["wrong_to_wrong"]
    accepted_wrong = untouched["wrong"]

    def rate(part, whole):
        return round(100 * part / whole, 2) if whole else None

    return {
        "criterion": criterion, "problems": len(labels), "without_log": missing,
        "triggered": count, "triggered_transitions": triggered, "not_triggered": untouched,
        "net_gain": triggered["wrong_to_correct"] - triggered["correct_to_wrong"],
        "success_rate_as_usually_reported_pct": rate(triggered["correct_to_correct"] + triggered["wrong_to_correct"], count),
        "true_repair_rate_pct": rate(triggered["wrong_to_correct"], started_wrong),
        "trigger_precision_pct": rate(started_wrong, count),
        "trigger_recall_pct": rate(started_wrong, started_wrong + accepted_wrong),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True, help="LOG/<run name>")
    parser.add_argument("--criterion", choices=("exact", "within5"), default="exact")
    args = parser.parse_args()
    print(json.dumps(transitions(load_labels(args.dataset), args.log_dir, args.criterion), indent=2))


if __name__ == "__main__":
    main()
