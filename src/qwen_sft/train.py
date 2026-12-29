"""Fine-tune a LoRA adapter on a chat dataset.

Usage:
    python -m qwen_sft.train --config configs/qwen_sft_qlora.yaml
    python -m qwen_sft.train --resume        # continue from the last checkpoint
"""
import argparse
import subprocess
import sys

if __name__ == "__main__" and sys.platform == "win32" and not sys.flags.utf8_mode:
    # Some TRL versions read UTF-8 templates with the Windows locale encoding and
    # fail on import. UTF-8 mode can only be set at startup, so relaunch with it.
    command = [sys.executable, "-X", "utf8", "-m", "qwen_sft.train", *sys.argv[1:]]
    raise SystemExit(subprocess.call(command))

import torch
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from .config import load_config
from .data import load_splits, preview_row
from .model import compute_dtype, load_quantized_model, load_tokenizer, require_cuda


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qwen_sft_qlora.yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from the last checkpoint")
    parser.add_argument("--max-steps", type=int, default=-1, help="Stop early, for smoke tests")
    args = parser.parse_args()

    require_cuda()
    cfg = load_config(args.config)
    m, d, l, t = cfg["model"], cfg["data"], cfg["lora"], cfg["training"]

    tokenizer = load_tokenizer(m["name"], m["local_files_only"])
    train_data, eval_data = load_splits(
        d["train_file"], d["eval_file"], d["eval_fraction"], t["seed"]
    )
    print(f"train rows: {len(train_data)}, eval rows: {len(eval_data) if eval_data else 0}")
    print(preview_row(tokenizer, train_data))

    model = load_quantized_model(m["name"], m["local_files_only"])
    use_bf16 = compute_dtype() == torch.bfloat16

    peft_config = LoraConfig(
        r=l["r"],
        lora_alpha=l["alpha"],
        lora_dropout=l["dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=l["target_modules"],
    )

    sft_args = SFTConfig(
        output_dir=t["output_dir"],
        max_length=d["max_length"],
        assistant_only_loss=True,  # learn the replies, not the prompts
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        gradient_checkpointing=t["gradient_checkpointing"],
        learning_rate=t["learning_rate"],
        num_train_epochs=t["num_train_epochs"],
        max_steps=args.max_steps,
        logging_steps=t["logging_steps"],
        bf16=use_bf16,
        fp16=not use_bf16,
        optim=t["optim"],
        eval_strategy=t["save_strategy"] if eval_data else "no",
        save_strategy=t["save_strategy"],
        save_total_limit=t["save_total_limit"],
        load_best_model_at_end=eval_data is not None,
        seed=t["seed"],
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=eval_data,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=sft_args,
    )
    trainer.model.print_trainable_parameters()
    trainer.train(resume_from_checkpoint=args.resume or None)

    trainer.model.save_pretrained(t["adapter_dir"])
    tokenizer.save_pretrained(t["adapter_dir"])
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
    print(f"Training complete. Adapter saved to {t['adapter_dir']}")


if __name__ == "__main__":
    main()
