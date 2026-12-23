"""Score OptGraph CSV predictions against the original dataset records."""

import argparse
import csv
import json
import math
from pathlib import Path


EXACT_TOL = 1e-6
REL_TOL = 0.05
REL_FLOOR = 1e-12


def read_indexed_csv(path: Path, required_columns: set[str]) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required_columns - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing CSV columns: {', '.join(sorted(missing))}")
        return dict(enumerate(reader, start=2))


def read_predictions(path: Path) -> dict[int, str]:
    predictions = {}
    for record, row in read_indexed_csv(path, {"row_index", "prediction"}).items():
        try:
            index = int(row["row_index"] or "")
        except ValueError as exc:
            raise ValueError(f"{path}: invalid row_index at record {record}") from exc
        if index < 2 or index in predictions:
            raise ValueError(f"{path}: invalid or duplicate row_index: {index}")
        predictions[index] = row["prediction"] or ""
    if not predictions:
        raise ValueError(f"{path}: no predictions found")
    return predictions


def finite_float(value: str | None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def evaluate(
    dataset: Path,
    results: Path,
    scope: str = "dataset",
    denominator: str = "valid",
    query_column: str = "Query",
    label_column: str = "Label",
) -> dict:
    rows = read_indexed_csv(dataset, {query_column, label_column})
    predictions = read_predictions(results)
    labels = {
        index: finite_float(row[label_column])
        for index, row in rows.items()
        if (row[query_column] or "").strip() and (row[label_column] or "").strip()
    }
    unexpected = predictions.keys() - rows.keys()
    if unexpected:
        raise ValueError(f"Prediction row_index values outside the dataset: {sorted(unexpected)}")
    selected = rows.keys() if scope == "dataset" else predictions.keys()
    valid = selected & labels.keys()
    count = len(selected) if denominator == "all-records" else len(valid)
    if not valid:
        raise ValueError("No records with both a nonempty query and label in the scoring scope")

    exact = within_5 = numeric = 0
    for index in valid:
        pred = finite_float(predictions.get(index))
        if pred is None:
            continue
        numeric += 1
        label = labels[index]
        if label is None:
            continue
        error = abs(pred - label)
        exact += error <= EXACT_TOL
        within_5 += error / max(abs(label), REL_FLOOR) <= REL_TOL

    return {
        "dataset": dataset.name,
        "scope": scope,
        "denominator_policy": denominator,
        "dataset_records": len(rows),
        "scoped_records": len(selected),
        "valid_records": len(valid),
        "invalid_records": len(selected) - len(valid),
        "nonnumeric_labels": sum(labels[index] is None for index in valid),
        "predictions_present_for_valid_records": len(valid & predictions.keys()),
        "missing_predictions_for_valid_records": len(valid - predictions.keys()),
        "numeric_predictions": numeric,
        "denominator": count,
        "exact_matches": exact,
        "within_5_percent_matches": within_5,
        "exact_accuracy_pct": 100 * exact / count,
        "within_5_percent_accuracy_pct": 100 * within_5 / count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Original dataset CSV")
    parser.add_argument("--results", type=Path, required=True, help="evaluated_raw.csv with row_index")
    parser.add_argument("--scope", choices=("dataset", "attempted"), default="dataset")
    parser.add_argument("--denominator", choices=("valid", "all-records"), default="valid")
    parser.add_argument("--query-column", default="Query")
    parser.add_argument("--label-column", default="Label")
    parser.add_argument("--output", type=Path, help="Optionally write the JSON summary to a new file")
    args = parser.parse_args()
    try:
        summary = evaluate(args.dataset, args.results, args.scope, args.denominator, args.query_column, args.label_column)
        content = json.dumps(summary, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(content + "\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")
    print(content)


if __name__ == "__main__":
    main()
