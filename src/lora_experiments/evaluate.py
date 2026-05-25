"""Evaluation entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .benchmarks import extract_metrics, find_latest_result_json, load_json, run_lm_eval
from .config import ExperimentConfig, experiment_to_dict, save_json


def evaluate_adapters(config: ExperimentConfig) -> dict[str, Any]:
    output_dir = Path(config.eval.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "experiment_config": experiment_to_dict(config),
        "runs": {},
    }

    for label, adapter_path in config.eval.adapters.items():
        result_dir = run_lm_eval(
            label=label,
            model_config=config.model,
            eval_config=config.eval,
            adapter_path=adapter_path,
        )
        result_json = find_latest_result_json(result_dir)
        result_data = load_json(result_json)
        summary["runs"][label] = {
            "adapter": adapter_path,
            "result_json": str(result_json),
            "metrics": extract_metrics(result_data),
        }

    save_json(output_dir / "summary.json", summary)
    print(f"\nWrote summary to {output_dir / 'summary.json'}")
    return summary

