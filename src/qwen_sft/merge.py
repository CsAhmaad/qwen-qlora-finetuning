"""Merge the LoRA adapter into the full-precision base model.

Usage:
    python -m qwen_sft.merge
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from .config import load_config
from .model import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qwen_sft_qlora.yaml")
    parser.add_argument("--adapter", default=None, help="Adapter dir (default: from config)")
    parser.add_argument("--output", default=None, help="Output dir (default: from config)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    m, t = cfg["model"], cfg["training"]
    adapter = args.adapter or t["adapter_dir"]
    output = args.output or t["merged_dir"]

    # Merge on the CPU in 16-bit: merging into 4-bit weights bakes in rounding error.
    base = AutoModelForCausalLM.from_pretrained(
        m["name"],
        dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=m["local_files_only"],
        use_kernels=False,
    )
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.save_pretrained(output)
    load_tokenizer(adapter).save_pretrained(output)
    print(f"Merged model saved to {output}")


if __name__ == "__main__":
    main()
