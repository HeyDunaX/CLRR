"""Aggregate completed metrics.json reports into a comparison CSV and stdout table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outputs-dir",
        default="outputs",
        help="Root directory searched recursively for metrics.json files (default: outputs).",
    )
    parser.add_argument("--save", default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    root = Path(args.outputs_dir)
    metric_files = sorted(root.rglob("metrics.json"))
    if not metric_files:
        raise FileNotFoundError(f"No metrics.json files found under {root}")

    rows = []
    for path in metric_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        train_sec = data.get("training_time_seconds")
        rows.append(
            {
                "run": path.parent.name,
                "model": data.get("model", ""),
                "method": data.get("method", ""),
                "trainable_params": data.get("trainable_parameters"),
                "added_params": data.get("added_parameters", data.get("extra_parameters", 0)),
                "train_min": round(train_sec / 60.0, 2) if isinstance(train_sec, (int, float)) else None,
                "eval_chrf++": data.get("eval_chrf++"),
                "test_bleu": data.get("test_bleu"),
                "test_chrf++": data.get("test_chrf++"),
                "test_chrf++_zh": data.get("test_chrf++_zh"),
            }
        )

    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(save_path, index=False, encoding="utf-8")
        print(f"\nSaved summary table to {save_path}")


if __name__ == "__main__":
    main()
