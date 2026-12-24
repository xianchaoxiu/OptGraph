"""Resume an interrupted run without mixing configurations.

A run may continue only when its identity (input hashes, models, prompts, switches) is unchanged.
With online updates the graph is part of the state, so it is saved after every problem and has to
match the recorded predictions exactly.
"""

import csv
import hashlib
import json
import os
from pathlib import Path

CONFIG_NAME = "run_config.json"
GRAPH_CHECKPOINT = "graph_checkpoint.json"


def run_identity(config):
    """Hash of everything that affects predictions; file locations are ignored."""
    def strip(value):
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items() if key not in {"path", "identity"}}
        return value

    payload = json.dumps(strip(config), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_atomic(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def recorded_rows(detail_csv):
    path = Path(detail_csv)
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [int(row["row_index"]) for row in csv.DictReader(stream)]


def save_graph_checkpoint(result_dir, graph, detail_csv):
    write_atomic(Path(result_dir) / GRAPH_CHECKPOINT, {"completed_rows": recorded_rows(detail_csv), "graph": graph})


def load_resume_state(result_dir, detail_csv, config, online_update):
    """Return (completed row indices, graph or None); raise ValueError when resuming is not safe."""
    config_path = Path(result_dir) / CONFIG_NAME
    if not config_path.exists():
        raise ValueError(f"Nothing to resume: {config_path} does not exist")
    previous = json.loads(config_path.read_text(encoding="utf-8"))
    if previous.get("identity") != run_identity(config):
        old, new = previous, config
        changed = sorted(
            key for key in old.keys() | new.keys()
            if key != "identity" and run_identity({key: old.get(key)}) != run_identity({key: new.get(key)})
        )
        raise ValueError(f"Cannot resume, the configuration changed: {', '.join(changed) or 'unknown fields'}")
    rows = recorded_rows(detail_csv)
    if not online_update or not rows:
        return set(rows), None
    checkpoint_path = Path(result_dir) / GRAPH_CHECKPOINT
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else {}
    if checkpoint.get("completed_rows") != rows:
        raise ValueError("Cannot resume, the saved graph does not match the recorded predictions")
    return set(rows), checkpoint["graph"]
