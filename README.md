# Qwen3 LoRA MMLU 基线实验

本项目提供一套最小可复现代码，用于比较 Qwen3 原始模型和 LoRA 微调模型在 MMLU benchmark 上的差异。

实验目标：

- `base`：直接评测原始 Qwen3 模型
- `lora`：加载同一个 Qwen3 基座模型，再叠加 LoRA adapter 评测
- 对比两者在 MMLU 上的 Accuracy 差异

## 目录结构

```text
.
├── README.md
├── requirements.txt
└── scripts
    ├── eval_mmlu_base_vs_lora.py
    └── train_lora_sft.py
```

## 环境安装

```bash
pip install -r requirements.txt
```

主要依赖：

- `transformers`
- `peft`
- `accelerate`
- `datasets`
- `bitsandbytes`
- `lm-eval`

建议使用支持 bf16 的 NVIDIA GPU。Qwen3-4B 适合作为课堂或本地复现实验的起点，8B 和 14B 需要更多显存。

## 一、训练 LoRA Adapter

训练脚本支持两类数据格式：

- 已经整理好的单字段文本数据，例如 `text`
- Alpaca 风格数据，例如 `instruction`、`input`、`output`

### 使用 Hugging Face 数据集

```bash
python scripts/train_lora_sft.py \
  --model_name_or_path Qwen/Qwen3-4B \
  --dataset_name tatsu-lab/alpaca \
  --instruction_column instruction \
  --input_column input \
  --output_column output \
  --output_dir outputs/qwen3-4b-lora \
  --max_seq_length 1024 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --num_train_epochs 1 \
  --learning_rate 2e-4
```

### 使用本地 JSONL 数据

如果本地数据已经有 `text` 字段：

```bash
python scripts/train_lora_sft.py \
  --model_name_or_path Qwen/Qwen3-4B \
  --train_file data/train.jsonl \
  --text_column text \
  --output_dir outputs/qwen3-4b-lora
```

如果本地数据是 prompt-response 格式：

```bash
python scripts/train_lora_sft.py \
  --model_name_or_path Qwen/Qwen3-4B \
  --train_file data/train.jsonl \
  --prompt_column prompt \
  --response_column response \
  --output_dir outputs/qwen3-4b-lora
```

训练完成后，LoRA adapter 会保存到：

```text
outputs/qwen3-4b-lora
```

## 二、评测 Base vs LoRA

使用 `lm-evaluation-harness` 对 MMLU 进行统一评测。

```bash
python scripts/eval_mmlu_base_vs_lora.py \
  --model_name_or_path Qwen/Qwen3-4B \
  --lora_adapter outputs/qwen3-4b-lora \
  --output_dir results/mmlu_qwen3_4b \
  --num_fewshot 5 \
  --batch_size auto
```

脚本会自动运行两组实验：

- `base`：只加载 `Qwen/Qwen3-4B`
- `lora`：加载 `Qwen/Qwen3-4B`，并叠加 `outputs/qwen3-4b-lora`

输出目录：

```text
results/mmlu_qwen3_4b
```

其中 `summary.json` 会汇总关键指标，便于比较 base 和 LoRA 的结果。

## 三、快速冒烟测试

完整 MMLU 评测耗时较长。调试环境时可以先限制样本数量：

```bash
python scripts/eval_mmlu_base_vs_lora.py \
  --model_name_or_path Qwen/Qwen3-4B \
  --lora_adapter outputs/qwen3-4b-lora \
  --output_dir results/mmlu_smoke \
  --num_fewshot 5 \
  --batch_size auto \
  --limit 20
```

确认流程跑通后，再去掉 `--limit` 跑完整评测。

## 四、只评测原始模型

如果还没有训练 LoRA，也可以只评测 base：

```bash
python scripts/eval_mmlu_base_vs_lora.py \
  --model_name_or_path Qwen/Qwen3-4B \
  --output_dir results/mmlu_qwen3_4b_base \
  --num_fewshot 5 \
  --batch_size auto
```

## 五、切换模型规模

将 `--model_name_or_path` 改成对应模型即可：

```text
Qwen/Qwen3-4B
Qwen/Qwen3-8B
Qwen/Qwen3-14B
```

建议先用 4B 完成代码和流程验证，再扩展到 8B 和 14B。

## 六、常用参数说明

训练脚本 `train_lora_sft.py`：

- `--r`：LoRA rank，默认 `16`
- `--lora_alpha`：LoRA alpha，默认 `32`
- `--lora_dropout`：LoRA dropout，默认 `0.05`
- `--target_modules`：LoRA 注入模块，默认 `all-linear`
- `--max_seq_length`：训练序列长度，默认 `1024`
- `--max_train_samples`：限制训练样本数，适合调试
- `--no-bf16`：关闭 bf16
- `--no-gradient_checkpointing`：关闭 gradient checkpointing

评测脚本 `eval_mmlu_base_vs_lora.py`：

- `--tasks`：评测任务，默认 `mmlu`
- `--num_fewshot`：few-shot 数量，默认 `5`
- `--batch_size`：评测 batch size，默认 `auto`
- `--dtype`：模型加载精度，默认 `bfloat16`
- `--limit`：限制评测样本数，适合冒烟测试
- `--log_samples`：保存逐样本日志

## 七、实验记录建议

正式实验时建议记录：

- MMLU Accuracy
- 训练总时长
- peak VRAM
- tokens/s
- LoRA trainable parameters
- adapter 文件大小

最基础的结论表可以这样组织：

| 模型 | 方法 | MMLU Accuracy | Peak VRAM | 训练时长 | Adapter 大小 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B | Base | - | - | - | - |
| Qwen3-4B | LoRA | - | - | - | - |

