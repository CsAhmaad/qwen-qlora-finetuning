# Qwen QLoRA Fine-Tuning on a 6 GB GPU

A learning project that shows how to fine-tune a large language model on an ordinary laptop GPU.
It takes [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) through the whole
process: prepare data, train, compare the model before and after, and export the result.

It is meant for learning and experimenting, not for production use.

## How it works

Training every weight of a model needs far more memory than a laptop GPU has. QLoRA avoids that:

- **Quantization:** the base model is loaded in 4-bit and frozen, which cuts its memory use.
- **LoRA:** small trainable layers are added on top, about 1.2% of all parameters. Only these are trained.
- **Result:** a small adapter that is loaded with the base model or merged into it.

## Two example configs

| Config | Data | Use it to |
|---|---|---|
| `configs/no_robots.yaml` | 1,000 rows of a public instruction dataset | Do a real training run |
| `configs/qwen_sft_qlora.yaml` | 2 sample customer-support rows | Start from your own data |

## Layout

```
configs/      Training settings (YAML)
data/         Sample training data (JSONL)
src/qwen_sft/ Data preparation, training, inference and merge scripts
tests/        Data validation tests
notebooks/    Early experiment, kept for reference; use the scripts instead
outputs/      Checkpoints and adapters (git-ignored)
```

## Setup

Run from the repository root in PowerShell. Needs an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```powershell
$env:UV_CACHE_DIR = "$PWD\.cache\uv"   # optional: keeps the multi-GB cache off C:
uv venv --python 3.12 .venv
.venv\Scripts\activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA build, install first
uv pip install -e ".[dev]"
pytest
```

## Quick start: learn on a public dataset

Uses 1,000 rows of [no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots)
(CC BY-NC 4.0, non-commercial). Takes roughly 15 minutes and 2 GB of VRAM on an RTX 3050 6 GB.

```powershell
python -m qwen_sft.prepare_no_robots
python -m qwen_sft.train --config configs/no_robots.yaml
python -m qwen_sft.inference --config configs/no_robots.yaml --base --prompt "Give me three tips for learning to cook."
python -m qwen_sft.inference --config configs/no_robots.yaml --prompt "Give me three tips for learning to cook."
```

The last two commands compare the model before and after training.

## Train

Every command defaults to the customer-support config; pass `--config` to use another.

```powershell
python -m qwen_sft.train --max-steps 2   # smoke test
python -m qwen_sft.train                 # full run
python -m qwen_sft.train --resume        # continue from the last checkpoint
```

The LoRA adapter is written to `outputs/qwen-lora-adapter`, replacing any previous one.
Settings live in `configs/qwen_sft_qlora.yaml`. If you run out of VRAM, lower `max_length` first.

With 20+ rows, 10% are held out for evaluation and the checkpoint with the lowest eval loss is kept.

## Inference

```powershell
python -m qwen_sft.inference --prompt "Can I get my COD refund via JazzCash?"
```

## Merge (optional)

Produces a standalone ~3 GB model in `outputs/qwen-merged`:

```powershell
python -m qwen_sft.merge
```

## Data format

One JSON object per line:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

The bundled `data/support_chat_sample.jsonl` has only 2 rows and is a smoke test; replace it with a real dataset.
Turns must alternate user/assistant and end with assistant; invalid rows are reported by line number.
Only assistant replies contribute to the loss.

## Notes

- Model weights and adapters are not committed. Publish the adapter to the Hugging Face Hub if you want to share it.
