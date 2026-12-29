"""Write a small subset of HuggingFaceH4/no_robots as train/eval JSONL files.

Usage:
    python -m qwen_sft.prepare_no_robots --train-rows 1000 --eval-rows 100
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

from .config import load_config
from .data import validate_messages
from .model import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/no_robots.yaml")
    parser.add_argument("--train-rows", type=int, default=1000)
    parser.add_argument("--eval-rows", type=int, default=100)
    args = parser.parse_args()

    cfg = load_config(args.config)
    m, d, seed = cfg["model"], cfg["data"], cfg["training"]["seed"]
    tokenizer = load_tokenizer(m["name"], m["local_files_only"])

    def usable(row: dict) -> bool:
        # Skip rows that training would have to truncate.
        if validate_messages(row):
            return False
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        return len(tokenizer(text)["input_ids"]) <= d["max_length"]

    for split, path, wanted in (
        ("train", d["train_file"], args.train_rows),
        ("test", d["eval_file"], args.eval_rows),
    ):
        rows = []
        for row in load_dataset("HuggingFaceH4/no_robots", split=split).shuffle(seed=seed):
            if len(rows) == wanted:
                break
            if usable(row):
                rows.append({"messages": row["messages"]})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{path}: {len(rows)} rows")


if __name__ == "__main__":
    main()
