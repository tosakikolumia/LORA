#!/usr/bin/env python
"""Evaluate a base model and optional adapters with lm-evaluation-harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lora_experiments.config import build_experiment_config
from lora_experiments.evaluate import evaluate_adapters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to a JSON experiment config.")
    parser.add_argument("--model_name_or_path", default=None)
    parser.add_argument("--lora_adapter", default=None, help="Compatibility alias for --adapter lora=PATH.")
    parser.add_argument(
        "--adapter",
        action="append",
        default=[],
        help="Adapter run in LABEL=PATH format. Can be passed multiple times.",
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--tasks", default=None)
    parser.add_argument("--num_fewshot", type=int, default=None)
    parser.add_argument("--batch_size", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--limit", default=None)
    parser.add_argument("--log_samples", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


def parse_adapter_specs(specs: list[str]) -> dict[str, str | None]:
    adapters: dict[str, str | None] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Adapter spec must be LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        adapters[label] = path or None
    return adapters


def apply_cli_overrides(config, args: argparse.Namespace):
    if args.model_name_or_path is not None:
        config.model.model_name_or_path = args.model_name_or_path
    if args.dtype is not None:
        config.model.dtype = args.dtype
    if args.trust_remote_code is not None:
        config.model.trust_remote_code = args.trust_remote_code

    for name in ["output_dir", "tasks", "num_fewshot", "batch_size", "device", "limit", "log_samples"]:
        value = getattr(args, name)
        if value is not None:
            setattr(config.eval, name, value)

    adapters = {"base": None}
    if args.lora_adapter:
        adapters["lora"] = args.lora_adapter
    adapters.update(parse_adapter_specs(args.adapter))
    if args.lora_adapter or args.adapter:
        config.eval.adapters = adapters
    return config


def main() -> None:
    args = parse_args()
    config = build_experiment_config(args.config)
    config = apply_cli_overrides(config, args)
    summary = evaluate_adapters(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
