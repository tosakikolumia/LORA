#!/usr/bin/env python
"""Run MMLU evaluation for a base model and, optionally, a LoRA adapter."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--lora_adapter", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--tasks", default="mmlu")
    parser.add_argument("--num_fewshot", type=int, default=5)
    parser.add_argument("--batch_size", default="auto")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--limit", default=None, help="Optional lm-eval limit for smoke tests.")
    parser.add_argument("--log_samples", action="store_true")
    parser.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def run_lm_eval(
    *,
    label: str,
    model_name_or_path: str,
    output_dir: Path,
    tasks: str,
    num_fewshot: int,
    batch_size: str,
    device: str,
    dtype: str,
    lora_adapter: str | None,
    limit: str | None,
    log_samples: bool,
    trust_remote_code: bool,
) -> Path:
    result_dir = output_dir / label
    result_dir.mkdir(parents=True, exist_ok=True)

    model_args = [
        f"pretrained={model_name_or_path}",
        f"dtype={dtype}",
    ]
    if trust_remote_code:
        model_args.append("trust_remote_code=True")
    if lora_adapter:
        model_args.append(f"peft={lora_adapter}")

    cmd = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        ",".join(model_args),
        "--tasks",
        tasks,
        "--num_fewshot",
        str(num_fewshot),
        "--batch_size",
        batch_size,
        "--device",
        device,
        "--output_path",
        str(result_dir),
    ]
    if log_samples:
        cmd.append("--log_samples")
    if limit is not None:
        cmd.extend(["--limit", str(limit)])

    print(f"\n[{label}] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return result_dir


def find_latest_result_json(result_dir: Path) -> Path:
    candidates = sorted(result_dir.rglob("*.json"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No lm-eval JSON result found under {result_dir}")

    # Prefer aggregate result files over per-sample logs.
    aggregate = [path for path in candidates if "samples" not in path.parts and "sample" not in path.name]
    return aggregate[-1] if aggregate else candidates[-1]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_metric(results: dict[str, Any]) -> dict[str, Any]:
    task_results = results.get("results", {})
    metric_summary: dict[str, Any] = {}
    acc_values: list[float] = []

    for task_name, metrics in task_results.items():
        if not isinstance(metrics, dict):
            continue
        task_summary = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and (
                key.startswith("acc") or key.startswith("exact_match")
            ):
                task_summary[key] = value
                if key in {"acc", "acc_norm", "exact_match"}:
                    acc_values.append(float(value))
        metric_summary[task_name] = task_summary

    if acc_values:
        metric_summary["macro_average_selected_accuracy"] = sum(acc_values) / len(acc_values)
    return metric_summary


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = [("base", None)]
    if args.lora_adapter:
        runs.append(("lora", args.lora_adapter))

    summary: dict[str, Any] = {
        "model_name_or_path": args.model_name_or_path,
        "tasks": args.tasks,
        "num_fewshot": args.num_fewshot,
        "runs": {},
    }

    for label, adapter in runs:
        result_dir = run_lm_eval(
            label=label,
            model_name_or_path=args.model_name_or_path,
            output_dir=output_dir,
            tasks=args.tasks,
            num_fewshot=args.num_fewshot,
            batch_size=args.batch_size,
            device=args.device,
            dtype=args.dtype,
            lora_adapter=adapter,
            limit=args.limit,
            log_samples=args.log_samples,
            trust_remote_code=args.trust_remote_code,
        )
        result_json = find_latest_result_json(result_dir)
        result_data = load_json(result_json)
        summary["runs"][label] = {
            "adapter": adapter,
            "result_json": str(result_json),
            "metrics": extract_metric(result_data),
        }

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nWrote summary to {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
