"""Training entry points."""

from __future__ import annotations

from .config import ExperimentConfig, experiment_to_dict, save_json
from .data import load_sft_dataset, tokenize_sft_dataset
from .modeling import attach_adapter, load_causal_lm, load_tokenizer


def train_adapter(config: ExperimentConfig) -> None:
    from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

    tokenizer = load_tokenizer(config.model)
    model = load_causal_lm(config.model, config.quantization)
    model.config.use_cache = False

    if config.train.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    model = attach_adapter(model, config.adapter)
    model.print_trainable_parameters()

    raw_datasets = load_sft_dataset(config.data)
    tokenized = tokenize_sft_dataset(raw_datasets, tokenizer, config.data)

    has_eval = "validation" in tokenized
    training_args = TrainingArguments(
        output_dir=config.train.output_dir,
        per_device_train_batch_size=config.train.per_device_train_batch_size,
        per_device_eval_batch_size=config.train.per_device_eval_batch_size,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps,
        num_train_epochs=config.train.num_train_epochs,
        learning_rate=config.train.learning_rate,
        warmup_ratio=config.train.warmup_ratio,
        weight_decay=config.train.weight_decay,
        logging_steps=config.train.logging_steps,
        save_steps=config.train.save_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=config.train.eval_steps if has_eval else None,
        save_total_limit=config.train.save_total_limit,
        bf16=config.train.bf16,
        fp16=config.train.fp16,
        optim=config.train.optim,
        report_to=config.train.report_to,
        seed=config.train.seed,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"] if has_eval else None,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(config.train.output_dir)
    tokenizer.save_pretrained(config.train.output_dir)
    save_json(f"{config.train.output_dir}/experiment_config.json", experiment_to_dict(config))

