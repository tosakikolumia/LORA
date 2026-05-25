"""Model, tokenizer, adapter, and quantization builders."""

from __future__ import annotations

from typing import Any

from .config import AdapterConfig, ModelConfig, QuantizationConfig


def torch_dtype(name: str):
    import torch

    mapping = {
        "auto": "auto",
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def build_quantization_config(config: QuantizationConfig):
    if not config.load_in_4bit:
        return None

    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=torch_dtype(config.bnb_4bit_compute_dtype),
    )


def load_tokenizer(model_config: ModelConfig):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path,
        trust_remote_code=model_config.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(model_config: ModelConfig, quantization_config: QuantizationConfig):
    from transformers import AutoModelForCausalLM

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype(model_config.dtype),
        "device_map": model_config.device_map,
        "trust_remote_code": model_config.trust_remote_code,
    }
    bnb_config = build_quantization_config(quantization_config)
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config

    return AutoModelForCausalLM.from_pretrained(model_config.model_name_or_path, **model_kwargs)


def build_peft_config(config: AdapterConfig):
    method = config.method.lower()
    target_modules = config.target_modules

    if method == "adalora":
        from peft import AdaLoraConfig

        return AdaLoraConfig(
            init_r=config.adalora_init_r,
            target_r=config.adalora_target_r,
            tinit=config.adalora_tinit,
            tfinal=config.adalora_tfinal,
            deltaT=config.adalora_delta_t,
            target_modules=target_modules,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            task_type="CAUSAL_LM",
        )

    if method not in {"lora", "qlora", "rslora", "qalora", "loftq"}:
        raise ValueError(f"Unsupported adapter method: {config.method}")

    from peft import LoraConfig

    use_rslora = config.use_rslora or method == "rslora"
    use_qalora = config.use_qalora or method == "qalora"
    init_lora_weights = "loftq" if method == "loftq" else config.init_lora_weights

    kwargs: dict[str, Any] = {
        "r": config.r,
        "lora_alpha": config.lora_alpha,
        "target_modules": target_modules,
        "lora_dropout": config.lora_dropout,
        "bias": config.bias,
        "task_type": "CAUSAL_LM",
        "use_rslora": use_rslora,
        "init_lora_weights": init_lora_weights,
    }
    if use_qalora:
        kwargs["use_qalora"] = True
        kwargs["qalora_group_size"] = config.qalora_group_size
    return LoraConfig(**kwargs)


def attach_adapter(model, adapter_config: AdapterConfig):
    from peft import get_peft_model

    peft_config = build_peft_config(adapter_config)
    return get_peft_model(model, peft_config)

