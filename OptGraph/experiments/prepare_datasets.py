"""Convert the benchmark files of the companion repositories to Query/Label CSV files.

These sets were not used in the OptGraph paper. Labels are copied without changes; records without
a query or a numeric label are reported and skipped. Check the license of each source before
redistributing a converted file.
"""

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALPHAOPT = "AlphaOPT-main/AlphaOPT-main/data/optimization_tasks/clean"
SOURCES = {
    "LogiOR": f"{ALPHAOPT}/logior.json",
    "NLP4LP": f"{ALPHAOPT}/nlp4lp.json",
    "ComplexOR": f"{ALPHAOPT}/complexor.json",
    "BWOR": "EvoORAgent-main",
    "RetailOpt_190": "ReLoop-main",
}
QUERY_KEYS = ("description", "en_question", "question", "prompt")
# RetailOpt prompts end with GurobiPy output rules that contradict the PuLP rules of OptGraph.
OUTPUT_RULES = "[OUTPUT FORMAT]"
LABEL_KEYS = ("ground_truth", "en_answer", "answer")


def locate(base, source, name):
    path = base / source
    if path.is_file():
        return path
    pattern = "bwor" if name == "BWOR" else "retailopt"
    matches = sorted(item for item in path.rglob("*.json*") if pattern in item.name.lower())
    if not matches:
        raise FileNotFoundError(f"{name}: no matching file under {path}")
    return matches[0]


def read_records(path):
    text = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return data if isinstance(data, list) else list(data.values())


def convert(records):
    rows, skipped = [], []
    for index, record in enumerate(records, start=1):
        query = next((str(record[key]).strip() for key in QUERY_KEYS if record.get(key)), "").split(OUTPUT_RULES)[0].strip()
        label = next((record[key] for key in LABEL_KEYS if record.get(key) is not None), None)
        try:
            value = float(str(label).replace(",", ""))
        except ValueError:
            value = math.nan
        if not query or not math.isfinite(value):
            skipped.append(index)
            continue
        rows.append({"Problem": f"prob_{index}", "Query": query, "Label": repr(value)})
    return rows, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT, help="Folder that contains the companion repositories")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "Dataset")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, source in SOURCES.items():
        path = locate(args.source_root, source, name)
        rows, skipped = convert(read_records(path))
        target = args.output_dir / f"{name}.csv"
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["Problem", "Query", "Label"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{target.name}: {len(rows)} problems from {path.relative_to(args.source_root)}; skipped {len(skipped)} {skipped[:10]}")


if __name__ == "__main__":
    main()
