#!/usr/bin/env python
"""Run a simple JSON-defined experiment matrix.

The matrix runner is intentionally small: it loads one base config and applies
per-run overrides. It is meant as the future expansion point for all model x
method x benchmark experiments.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lora_experiments.config import build_experiment_config, deep_update, experiment_to_dict
from lora_experiments.evaluate import evaluate_adapters
from lora_experiments.train import train_adapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, help="Path to a JSON matrix config.")
    parser.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.matrix).open("r", encoding="utf-8") as f:
        matrix = json.load(f)

    base_config = build_experiment_config(matrix.get("base_config"))
    base_dict = experiment_to_dict(base_config)

    for run in matrix["runs"]:
        run_name = run["name"]
        run_dict = deep_update(copy.deepcopy(base_dict), run.get("overrides", {}))
        tmp_path = Path("outputs") / "_generated_configs" / f"{run_name}.json"
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(run_dict, f, ensure_ascii=False, indent=2)
        config = build_experiment_config(tmp_path)

        print(f"\n=== {run_name} ===")
        if args.stage in {"train", "all"} and run.get("train", True):
            train_adapter(config)
        if args.stage in {"eval", "all"} and run.get("eval", True):
            evaluate_adapters(config)


if __name__ == "__main__":
    main()
