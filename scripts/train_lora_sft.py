#!/usr/bin/env python
"""Train a PEFT adapter for causal language model SFT."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lora_experiments.config import build_experiment_config
from lora_experiments.train import train_adapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to a JSON experiment config.")
    parser.add_argument("--model_name_or_path", default=None)
    parser.add_argument("--method", default=None, choices=["lora", "qlora", "rslora", "adalora", "qalora", "loftq"])
    parser.add_argument("--dataset_name", default=None)
    parser.add_argument("--dataset_config_name", default=None)
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--validation_file", default=None)
    parser.add_argument("--text_column", default=None)
    parser.add_argument("--instruction_column", default=None)
    parser.add_argument("--input_column", default=None)
    parser.add_argument("--output_column", default=None)
    parser.add_argument("--prompt_column", default=None)
    parser.add_argument("--response_column", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--max_seq_length", type=int, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=None)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--num_train_epochs", type=float, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--logging_steps", type=int, default=None)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fp16", action="store_true", default=None)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--r", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--target_modules", default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


def apply_cli_overrides(config, args: argparse.Namespace):
    pairs = [
        ("model", "model_name_or_path"),
        ("model", "trust_remote_code"),
        ("data", "dataset_name"),
        ("data", "dataset_config_name"),
        ("data", "train_file"),
        ("data", "validation_file"),
        ("data", "text_column"),
        ("data", "instruction_column"),
        ("data", "input_column"),
        ("data", "output_column"),
        ("data", "prompt_column"),
        ("data", "response_column"),
        ("data", "max_seq_length"),
        ("data", "max_train_samples"),
        ("data", "max_eval_samples"),
        ("adapter", "r"),
        ("adapter", "lora_alpha"),
        ("adapter", "lora_dropout"),
        ("adapter", "target_modules"),
        ("train", "output_dir"),
        ("train", "per_device_train_batch_size"),
        ("train", "per_device_eval_batch_size"),
        ("train", "gradient_accumulation_steps"),
        ("train", "num_train_epochs"),
        ("train", "learning_rate"),
        ("train", "warmup_ratio"),
        ("train", "weight_decay"),
        ("train", "logging_steps"),
        ("train", "save_steps"),
        ("train", "eval_steps"),
        ("train", "seed"),
        ("train", "bf16"),
        ("train", "fp16"),
        ("train", "gradient_checkpointing"),
        ("quantization", "load_in_4bit"),
    ]
    for section, name in pairs:
        value = getattr(args, name)
        if value is not None:
            setattr(getattr(config, section), name, value)

    if args.method:
        config.adapter.method = args.method
        if args.method == "qlora":
            config.quantization.load_in_4bit = True
        if args.method == "rslora":
            config.adapter.use_rslora = True
        if args.method == "qalora":
            config.adapter.use_qalora = True
        if args.method == "loftq":
            config.adapter.init_lora_weights = "loftq"
    return config


def main() -> None:
    args = parse_args()
    config = build_experiment_config(args.config)
    config = apply_cli_overrides(config, args)
    train_adapter(config)


if __name__ == "__main__":
    main()
