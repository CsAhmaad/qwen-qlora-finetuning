"""Chat with the base model + trained LoRA adapter.

Usage:
    python -m qwen_sft.inference --prompt "Can I get my COD refund via JazzCash?"
    python -m qwen_sft.inference --base --prompt "..."   # untrained model, for comparison
"""
import argparse
import sys

from peft import PeftModel

from .config import load_config
from .model import load_quantized_model, load_tokenizer

DEFAULT_SYSTEM = "You are a concise customer support assistant."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qwen_sft_qlora.yaml")
    parser.add_argument("--adapter", default=None, help="Adapter dir (default: from config)")
    parser.add_argument("--base", action="store_true", help="Skip the adapter")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    m = cfg["model"]
    adapter = args.adapter or cfg["training"]["adapter_dir"]

    tokenizer = load_tokenizer(m["name"], m["local_files_only"])
    model = load_quantized_model(m["name"], m["local_files_only"])
    if not args.base:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)

    outputs = model.generate(
        **inputs, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.2
    )
    print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
