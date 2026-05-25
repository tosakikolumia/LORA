#!/usr/bin/env python
"""Train a PEFT LoRA adapter for causal language model SFT."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--dataset_name", default=None)
    parser.add_argument("--dataset_config_name", default=None)
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--validation_file", default=None)
    parser.add_argument("--text_column", default="text")
    parser.add_argument("--instruction_column", default=None)
    parser.add_argument("--input_column", default=None)
    parser.add_argument("--output_column", default=None)
    parser.add_argument("--prompt_column", default=None)
    parser.add_argument("--response_column", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", default="all-linear")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def load_sft_dataset(args: argparse.Namespace):
    from datasets import load_dataset

    if args.dataset_name:
        return load_dataset(args.dataset_name, args.dataset_config_name)

    if not args.train_file:
        raise ValueError("Provide either --dataset_name or --train_file.")

    data_files = {"train": args.train_file}
    if args.validation_file:
        data_files["validation"] = args.validation_file

    suffix = Path(args.train_file).suffix.lower()
    if suffix == ".jsonl":
        suffix = ".json"
    return load_dataset(suffix.lstrip("."), data_files=data_files)


def main() -> None:
    args = parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16 if args.bf16 else None,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=args.r,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    raw_datasets = load_sft_dataset(args)
    train_columns = raw_datasets["train"].column_names
    if args.text_column not in train_columns:
        has_alpaca = args.instruction_column and args.output_column
        has_prompt_response = args.prompt_column and args.response_column
        if not has_alpaca and not has_prompt_response:
            raise ValueError(
                f"Text column {args.text_column!r} not found. "
                f"Available columns: {train_columns}. Provide --text_column, "
                "--prompt_column/--response_column, or "
                "--instruction_column/--input_column/--output_column."
            )

    def build_text(example: dict) -> str:
        if args.text_column in example and example[args.text_column] is not None:
            return str(example[args.text_column])

        if args.prompt_column and args.response_column:
            prompt = str(example.get(args.prompt_column) or "").strip()
            response = str(example.get(args.response_column) or "").strip()
            return f"{prompt}\n{response}".strip()

        instruction = str(example.get(args.instruction_column) or "").strip()
        input_text = str(example.get(args.input_column) or "").strip() if args.input_column else ""
        output = str(example.get(args.output_column) or "").strip()
        if input_text:
            return (
                "### Instruction:\n"
                f"{instruction}\n\n"
                "### Input:\n"
                f"{input_text}\n\n"
                "### Response:\n"
                f"{output}"
            )
        return (
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Response:\n"
            f"{output}"
        )

    def tokenize_batch(examples):
        texts = [build_text(dict(zip(examples, values))) for values in zip(*examples.values())]
        return tokenizer(
            texts,
            truncation=True,
            max_length=args.max_seq_length,
            padding=False,
        )

    tokenized = raw_datasets.map(
        tokenize_batch,
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
        desc="Tokenizing SFT data",
    )
    if args.max_train_samples:
        tokenized["train"] = tokenized["train"].select(range(min(args.max_train_samples, len(tokenized["train"]))))
    if args.max_eval_samples and "validation" in tokenized:
        tokenized["validation"] = tokenized["validation"].select(
            range(min(args.max_eval_samples, len(tokenized["validation"])))
        )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    has_eval = "validation" in tokenized
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=args.eval_steps if has_eval else None,
        save_total_limit=2,
        bf16=args.bf16,
        fp16=args.fp16,
        optim="paged_adamw_32bit",
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"] if has_eval else None,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
