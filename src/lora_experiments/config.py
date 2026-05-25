"""Configuration helpers shared by training and evaluation scripts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    model_name_or_path: str = "Qwen/Qwen3-4B"
    trust_remote_code: bool = True
    dtype: str = "bfloat16"
    device_map: str = "auto"


@dataclass
class DataConfig:
    dataset_name: str | None = "tatsu-lab/alpaca"
    dataset_config_name: str | None = None
    train_file: str | None = None
    validation_file: str | None = None
    text_column: str = "text"
    instruction_column: str | None = "instruction"
    input_column: str | None = "input"
    output_column: str | None = "output"
    prompt_column: str | None = None
    response_column: str | None = None
    max_seq_length: int = 1024
    max_train_samples: int | None = None
    max_eval_samples: int | None = None


@dataclass
class AdapterConfig:
    method: str = "lora"
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str | list[str] = "all-linear"
    bias: str = "none"
    use_rslora: bool = False
    use_qalora: bool = False
    qalora_group_size: int = 16
    init_lora_weights: str | bool = True
    adalora_init_r: int = 32
    adalora_target_r: int = 16
    adalora_tinit: int = 100
    adalora_tfinal: int = 800
    adalora_delta_t: int = 10


@dataclass
class QuantizationConfig:
    load_in_4bit: bool = False
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"


@dataclass
class TrainConfig:
    output_dir: str = "outputs/qwen3-4b-lora"
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    num_train_epochs: float = 1.0
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 2
    seed: int = 42
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_32bit"
    report_to: str = "none"


@dataclass
class EvalConfig:
    output_dir: str = "results/mmlu_qwen3_4b"
    tasks: str = "mmlu"
    num_fewshot: int = 5
    batch_size: str = "auto"
    device: str = "cuda"
    limit: str | None = None
    log_samples: bool = False
    adapters: dict[str, str | None] = field(default_factory=lambda: {"base": None})


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_json_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def experiment_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    return asdict(config)


def build_experiment_config(path: str | Path | None = None) -> ExperimentConfig:
    raw = experiment_to_dict(ExperimentConfig())
    raw = deep_update(raw, load_json_config(path))
    return ExperimentConfig(
        model=ModelConfig(**raw["model"]),
        data=DataConfig(**raw["data"]),
        adapter=AdapterConfig(**raw["adapter"]),
        quantization=QuantizationConfig(**raw["quantization"]),
        train=TrainConfig(**raw["train"]),
        eval=EvalConfig(**raw["eval"]),
    )


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

