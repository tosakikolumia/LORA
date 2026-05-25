"""Benchmark registry and lm-evaluation-harness runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import EvalConfig, ModelConfig


BENCHMARK_TASKS = {
    "mmlu": "mmlu",
    "mmlu_pro": "mmlu_pro",
    "gsm8k": "gsm8k",
    "ifeval": "ifeval",
    "wikitext": "wikitext",
    "humaneval": "humaneval",
    "mbpp": "mbpp",
}


def resolve_tasks(tasks: str) -> str:
    names = [item.strip() for item in tasks.split(",") if item.strip()]
    return ",".join(BENCHMARK_TASKS.get(name, name) for name in names)


def run_lm_eval(
    *,
    label: str,
    model_config: ModelConfig,
    eval_config: EvalConfig,
    adapter_path: str | None,
) -> Path:
    result_dir = Path(eval_config.output_dir) / label
    result_dir.mkdir(parents=True, exist_ok=True)

    model_args = [
        f"pretrained={model_config.model_name_or_path}",
        f"dtype={model_config.dtype}",
    ]
    if model_config.trust_remote_code:
        model_args.append("trust_remote_code=True")
    if adapter_path:
        model_args.append(f"peft={adapter_path}")

    cmd = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        ",".join(model_args),
        "--tasks",
        resolve_tasks(eval_config.tasks),
        "--num_fewshot",
        str(eval_config.num_fewshot),
        "--batch_size",
        eval_config.batch_size,
        "--device",
        eval_config.device,
        "--output_path",
        str(result_dir),
    ]
    if eval_config.log_samples:
        cmd.append("--log_samples")
    if eval_config.limit is not None:
        cmd.extend(["--limit", str(eval_config.limit)])

    print(f"\n[{label}] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return result_dir


def find_latest_result_json(result_dir: Path) -> Path:
    candidates = sorted(result_dir.rglob("*.json"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No lm-eval JSON result found under {result_dir}")
    aggregate = [path for path in candidates if "samples" not in path.parts and "sample" not in path.name]
    return aggregate[-1] if aggregate else candidates[-1]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_metrics(results: dict[str, Any]) -> dict[str, Any]:
    task_results = results.get("results", {})
    metric_summary: dict[str, Any] = {}
    selected_values: list[float] = []

    for task_name, metrics in task_results.items():
        if not isinstance(metrics, dict):
            continue
        task_summary = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and (
                key.startswith("acc")
                or key.startswith("exact_match")
                or key.startswith("perplexity")
                or key.startswith("prompt_level")
                or key.startswith("inst_level")
            ):
                task_summary[key] = value
                if key in {"acc", "acc_norm", "exact_match", "prompt_level_strict_acc"}:
                    selected_values.append(float(value))
        metric_summary[task_name] = task_summary

    if selected_values:
        metric_summary["macro_average_selected_metric"] = sum(selected_values) / len(selected_values)
    return metric_summary

