# 代码结构说明

```text
.
├── README.md
├── requirements.txt
├── configs
│   ├── qwen3_4b_lora_mmlu.json
│   ├── qwen3_4b_qlora_mmlu.json
│   └── qwen3_4b_variants_matrix.json
├── docs
│   └── PROJECT_STRUCTURE.md
├── scripts
│   ├── eval_mmlu_base_vs_lora.py
│   ├── run_experiment_matrix.py
│   └── train_lora_sft.py
└── src
    └── lora_experiments
        ├── __init__.py
        ├── benchmarks.py
        ├── config.py
        ├── data.py
        ├── evaluate.py
        ├── modeling.py
        ├── system.py
        └── train.py
```

## 模块职责

- `config.py`：统一实验配置，包含模型、数据、adapter、量化、训练、评测配置。
- `modeling.py`：加载 tokenizer、模型、BitsAndBytes 量化配置、PEFT adapter 配置。
- `data.py`：加载 Hugging Face 或本地 JSON/JSONL SFT 数据，并格式化训练文本。
- `train.py`：训练 adapter 的主流程。
- `benchmarks.py`：benchmark registry 和 `lm-evaluation-harness` 调用逻辑。
- `evaluate.py`：统一评测入口，支持 base 与多个 adapter 对比。
- `system.py`：预留训练成本、显存、文件大小等系统指标工具。

## 扩展新 LoRA 方法

在 `src/lora_experiments/modeling.py` 的 `build_peft_config` 中新增方法分支。

例如未来加入 DoRA：

```python
if method == "dora":
    kwargs["use_dora"] = True
```

然后在 `configs/*.json` 中新增：

```json
{
  "adapter": {
    "method": "dora"
  }
}
```

## 扩展新 Benchmark

如果 benchmark 已由 `lm-evaluation-harness` 支持，只需要在 `benchmarks.py` 的 `BENCHMARK_TASKS` 中新增别名：

```python
BENCHMARK_TASKS = {
    "cmmlu": "cmmlu",
    "ceval": "ceval-valid"
}
```

然后配置：

```json
{
  "eval": {
    "tasks": "mmlu,gsm8k,ifeval"
  }
}
```

如果未来使用 OpenCompass，建议新增：

```text
src/lora_experiments/opencompass_runner.py
```

并在 `evaluate.py` 中按 `eval.backend` 分流。

## 扩展模型规模

复制任意配置文件，将：

```json
{
  "model": {
    "model_name_or_path": "Qwen/Qwen3-8B"
  }
}
```

或：

```json
{
  "model": {
    "model_name_or_path": "Qwen/Qwen3-14B"
  }
}
```

同时修改 `train.output_dir` 和 `eval.output_dir`，避免覆盖已有结果。

