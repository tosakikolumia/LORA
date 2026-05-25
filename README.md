# Qwen3 LoRA 变体实验框架

本项目用于比较 Qwen3-4B/8B/14B 上不同 LoRA 变体在效果、显存、速度和部署体积之间的折中。

当前已实现：

- Base vs LoRA 的 MMLU 评测基线
- LoRA / QLoRA / rsLoRA / AdaLoRA / QA-LoRA / LoftQ 的配置入口
- Hugging Face 模型和数据集自动下载
- `lm-evaluation-harness` benchmark 评测入口
- JSON 配置驱动的实验矩阵 runner

## 一、代码结构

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
        ├── benchmarks.py
        ├── config.py
        ├── data.py
        ├── evaluate.py
        ├── modeling.py
        ├── system.py
        └── train.py
```

详细扩展说明见 [docs/PROJECT_STRUCTURE.md](/mnt/d/python_web/中文信息处理/docs/PROJECT_STRUCTURE.md)。

## 二、环境安装

```bash
pip install -r requirements.txt
```

模型权重、训练数据和 MMLU 数据会在运行时从 Hugging Face 自动下载。若模型需要权限或网络环境需要认证，先执行：

```bash
huggingface-cli login
```

可选：指定 Hugging Face 缓存目录。

```bash
export HF_HOME=/path/to/hf_cache
export HF_HUB_CACHE=/path/to/hf_cache/hub
```

## 三、单次 LoRA 训练

使用配置文件训练：

```bash
python scripts/train_lora_sft.py \
  --config configs/qwen3_4b_lora_mmlu.json
```

也可以用命令行覆盖配置：

```bash
python scripts/train_lora_sft.py \
  --config configs/qwen3_4b_lora_mmlu.json \
  --model_name_or_path Qwen/Qwen3-4B \
  --method lora \
  --output_dir outputs/qwen3-4b-lora \
  --num_train_epochs 1 \
  --learning_rate 2e-4
```

训练完成后会保存：

```text
outputs/qwen3-4b-lora
outputs/qwen3-4b-lora/experiment_config.json
```

## 四、Base vs LoRA 的 MMLU 评测

```bash
python scripts/eval_mmlu_base_vs_lora.py \
  --config configs/qwen3_4b_lora_mmlu.json
```

等价的显式命令：

```bash
python scripts/eval_mmlu_base_vs_lora.py \
  --model_name_or_path Qwen/Qwen3-4B \
  --lora_adapter outputs/qwen3-4b-lora \
  --output_dir results/mmlu_qwen3_4b_lora \
  --tasks mmlu \
  --num_fewshot 5 \
  --batch_size auto
```

输出：

```text
results/mmlu_qwen3_4b_lora/summary.json
```

## 五、快速冒烟测试

完整 MMLU 耗时较长。先用少量样本确认流程：

```bash
python scripts/eval_mmlu_base_vs_lora.py \
  --config configs/qwen3_4b_lora_mmlu.json \
  --output_dir results/mmlu_smoke \
  --limit 20
```

确认无误后去掉 `--limit`。

## 六、运行 LoRA 变体矩阵

矩阵配置位于：

```text
configs/qwen3_4b_variants_matrix.json
```

只训练：

```bash
python scripts/run_experiment_matrix.py \
  --matrix configs/qwen3_4b_variants_matrix.json \
  --stage train
```

只评测：

```bash
python scripts/run_experiment_matrix.py \
  --matrix configs/qwen3_4b_variants_matrix.json \
  --stage eval
```

训练并评测：

```bash
python scripts/run_experiment_matrix.py \
  --matrix configs/qwen3_4b_variants_matrix.json \
  --stage all
```

矩阵中已预留：

- `lora`
- `qlora`
- `rslora`
- `adalora`
- `qalora`
- `loftq`

## 七、方法配置说明

### LoRA

```json
{
  "adapter": {
    "method": "lora",
    "r": 16,
    "lora_alpha": 32,
    "target_modules": "all-linear"
  }
}
```

### QLoRA

```json
{
  "adapter": {
    "method": "qlora"
  },
  "quantization": {
    "load_in_4bit": true,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": true
  }
}
```

### rsLoRA

```json
{
  "adapter": {
    "method": "rslora",
    "use_rslora": true
  }
}
```

### AdaLoRA

```json
{
  "adapter": {
    "method": "adalora",
    "adalora_init_r": 32,
    "adalora_target_r": 16,
    "adalora_tinit": 100,
    "adalora_tfinal": 800,
    "adalora_delta_t": 10
  }
}
```

### QA-LoRA

```json
{
  "adapter": {
    "method": "qalora",
    "use_qalora": true,
    "qalora_group_size": 16
  },
  "quantization": {
    "load_in_4bit": true
  }
}
```

### LoftQ

```json
{
  "adapter": {
    "method": "loftq",
    "init_lora_weights": "loftq"
  },
  "quantization": {
    "load_in_4bit": true
  }
}
```

## 八、扩展 Benchmark

当前评测后端使用 `lm-evaluation-harness`，任务入口在：

```text
src/lora_experiments/benchmarks.py
```

已预留常用任务别名：

- `mmlu`
- `mmlu_pro`
- `gsm8k`
- `ifeval`
- `wikitext`
- `humaneval`
- `mbpp`

例如同时跑 MMLU 和 GSM8K：

```bash
python scripts/eval_mmlu_base_vs_lora.py \
  --config configs/qwen3_4b_lora_mmlu.json \
  --tasks mmlu,gsm8k
```

中文 benchmark 如 C-Eval、CMMLU 更适合后续接入 OpenCompass。建议新增 `src/lora_experiments/opencompass_runner.py`，并在 `evaluate.py` 中按评测后端分流。

## 九、扩展 Qwen3-8B/14B

复制配置文件后修改：

```json
{
  "model": {
    "model_name_or_path": "Qwen/Qwen3-8B"
  },
  "train": {
    "output_dir": "outputs/qwen3-8b-lora"
  },
  "eval": {
    "output_dir": "results/mmlu_qwen3_8b_lora"
  }
}
```

14B 同理：

```json
{
  "model": {
    "model_name_or_path": "Qwen/Qwen3-14B"
  }
}
```

建议先用 4B 验证代码和评测流程，再扩展到 8B 和 14B。

## 十、实验记录建议

正式实验至少记录：

| 指标组 | 指标 |
| --- | --- |
| 效果 | Accuracy、EM、Perplexity、Eval loss |
| 训练成本 | Peak VRAM、训练总时长、tokens/s |
| 参数效率 | trainable params、adapter size、rank 分布 |
| 部署成本 | 合并后模型大小、量化后大小、推理 latency |

基础结果表：

| 模型 | 方法 | Benchmark | 分数 | Peak VRAM | 训练时长 | Adapter 大小 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-4B | Base | MMLU | - | - | - | - |
| Qwen3-4B | LoRA | MMLU | - | - | - | - |
| Qwen3-4B | QLoRA | MMLU | - | - | - | - |

