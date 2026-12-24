"""Paired comparison of two systems on one dataset.

Each system may supply several result files, one per repeated run. The report gives accuracy with
a 95% bootstrap interval over problems, the spread across repeats, the paired difference, and an
exact McNemar test on the majority outcome of each problem.
"""

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_result import EXACT_TOL, REL_FLOOR, REL_TOL, finite_float, read_indexed_csv, read_predictions


def load_labels(dataset, query_column="Query", label_column="Label"):
    rows = read_indexed_csv(dataset, {query_column, label_column})
    return {
        index: finite_float(row[label_column]) for index, row in rows.items()
        if (row[query_column] or "").strip() and (row[label_column] or "").strip()
    }


def is_correct(prediction, label, criterion):
    prediction = finite_float(prediction)
    if prediction is None or label is None:
        return False
    error = abs(prediction - label)
    return error <= EXACT_TOL if criterion == "exact" else error / max(abs(label), REL_FLOOR) <= REL_TOL


def outcome_table(labels, files, criterion):
    """One row per problem, one 0/1 column per repeated run. A missing prediction is wrong."""
    runs = [read_predictions(path) for path in files]
    return [[int(is_correct(run.get(index), label, criterion)) for run in runs] for index, label in sorted(labels.items())]


def bootstrap_interval(values, samples=2000, seed=0):
    generator, size = random.Random(seed), len(values)
    means = sorted(sum(generator.choices(values, k=size)) / size for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def mcnemar_exact(first, second):
    """Two-sided exact p-value from the discordant pairs."""
    gains = sum(a > b for a, b in zip(first, second))
    losses = sum(a < b for a, b in zip(first, second))
    total = gains + losses
    if not total:
        return gains, losses, 1.0
    tail = sum(math.comb(total, k) for k in range(min(gains, losses) + 1)) / 2 ** total
    return gains, losses, min(1.0, 2 * tail)


def summarize(table):
    per_problem = [statistics.fmean(row) for row in table]
    per_run = [100 * statistics.fmean(column) for column in zip(*table)]
    low, high = bootstrap_interval(per_problem)
    return {
        "accuracy_pct": round(100 * statistics.fmean(per_problem), 2),
        "ci95_pct": [round(100 * low, 2), round(100 * high, 2)],
        "per_run_pct": [round(value, 2) for value in per_run],
        "run_sd_pct": round(statistics.stdev(per_run), 2) if len(per_run) > 1 else None,
    }


def compare(dataset, first_files, second_files, criterion="exact", query_column="Query", label_column="Label"):
    labels = load_labels(dataset, query_column, label_column)
    if not labels:
        raise ValueError("No labeled problems in the dataset")
    first, second = (outcome_table(labels, files, criterion) for files in (first_files, second_files))
    difference = [statistics.fmean(a) - statistics.fmean(b) for a, b in zip(first, second)]
    low, high = bootstrap_interval(difference)
    majority = [[int(2 * sum(row) > len(row)) for row in table] for table in (first, second)]
    gains, losses, p_value = mcnemar_exact(*majority)
    return {
        "dataset": Path(dataset).name, "criterion": criterion, "problems": len(labels),
        "first": summarize(first), "second": summarize(second),
        "difference_pct": round(100 * statistics.fmean(difference), 2),
        "difference_ci95_pct": [round(100 * low, 2), round(100 * high, 2)],
        "only_first_correct": gains, "only_second_correct": losses, "mcnemar_p": round(p_value, 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--first", type=Path, nargs="+", required=True, help="evaluated_raw.csv files of the first system")
    parser.add_argument("--second", type=Path, nargs="+", required=True, help="evaluated_raw.csv files of the second system")
    parser.add_argument("--criterion", choices=("exact", "within5"), default="exact")
    parser.add_argument("--query-column", default="Query")
    parser.add_argument("--label-column", default="Label")
    args = parser.parse_args()
    print(json.dumps(compare(
        args.dataset, args.first, args.second, args.criterion, args.query_column, args.label_column,
    ), indent=2))


if __name__ == "__main__":
    main()
