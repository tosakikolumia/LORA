"""Dataset loading and text formatting for SFT."""

from __future__ import annotations

from pathlib import Path

from .config import DataConfig


def load_sft_dataset(config: DataConfig):
    from datasets import load_dataset

    if config.dataset_name:
        return load_dataset(config.dataset_name, config.dataset_config_name)

    if not config.train_file:
        raise ValueError("Provide either data.dataset_name or data.train_file.")

    data_files = {"train": config.train_file}
    if config.validation_file:
        data_files["validation"] = config.validation_file

    suffix = Path(config.train_file).suffix.lower()
    if suffix == ".jsonl":
        suffix = ".json"
    return load_dataset(suffix.lstrip("."), data_files=data_files)


def build_text(example: dict, config: DataConfig) -> str:
    if config.text_column in example and example[config.text_column] is not None:
        return str(example[config.text_column])

    if config.prompt_column and config.response_column:
        prompt = str(example.get(config.prompt_column) or "").strip()
        response = str(example.get(config.response_column) or "").strip()
        return f"{prompt}\n{response}".strip()

    instruction = str(example.get(config.instruction_column) or "").strip()
    input_text = str(example.get(config.input_column) or "").strip() if config.input_column else ""
    output = str(example.get(config.output_column) or "").strip()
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


def validate_text_columns(dataset, config: DataConfig) -> None:
    train_columns = dataset["train"].column_names
    if config.text_column in train_columns:
        return

    has_alpaca = config.instruction_column and config.output_column
    has_prompt_response = config.prompt_column and config.response_column
    if not has_alpaca and not has_prompt_response:
        raise ValueError(
            f"Text column {config.text_column!r} not found. "
            f"Available columns: {train_columns}. Configure text_column, "
            "prompt_column/response_column, or instruction_column/input_column/output_column."
        )


def tokenize_sft_dataset(raw_datasets, tokenizer, config: DataConfig):
    validate_text_columns(raw_datasets, config)

    def tokenize_batch(examples):
        texts = [build_text(dict(zip(examples, values)), config) for values in zip(*examples.values())]
        return tokenizer(
            texts,
            truncation=True,
            max_length=config.max_seq_length,
            padding=False,
        )

    tokenized = raw_datasets.map(
        tokenize_batch,
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
        desc="Tokenizing SFT data",
    )
    if config.max_train_samples:
        tokenized["train"] = tokenized["train"].select(
            range(min(config.max_train_samples, len(tokenized["train"])))
        )
    if config.max_eval_samples and "validation" in tokenized:
        tokenized["validation"] = tokenized["validation"].select(
            range(min(config.max_eval_samples, len(tokenized["validation"])))
        )
    return tokenized

