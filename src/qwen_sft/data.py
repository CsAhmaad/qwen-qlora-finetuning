import json
from pathlib import Path

from datasets import Dataset

VALID_ROLES = {"system", "user", "assistant"}


def validate_messages(row: object) -> str | None:
    """Return a description of what is wrong with a row, or None if it is usable."""
    messages = row.get("messages") if isinstance(row, dict) else None
    if not isinstance(messages, list) or not messages:
        return "needs a non-empty 'messages' list"
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") not in VALID_ROLES:
            return f"message {i} needs a role in {sorted(VALID_ROLES)}"
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            return f"message {i} has empty or non-text content"
        if msg["role"] == "system" and i != 0:
            return "a system message is only allowed first"
    turns = [m["role"] for m in messages if m["role"] != "system"]
    if len(turns) % 2 or any(
        role != ("user", "assistant")[i % 2] for i, role in enumerate(turns)
    ) or not turns:
        return "turns must alternate user/assistant and end with assistant"
    return None


def load_chat_dataset(path: str | Path) -> Dataset:
    """Load and validate a JSONL file with a ``messages`` list per row."""
    rows, errors = [], []
    with open(path, encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"line {number}: invalid JSON ({e})")
                continue
            if problem := validate_messages(row):
                errors.append(f"line {number}: {problem}")
            else:
                rows.append(
                    {"messages": [{"role": m["role"], "content": m["content"]} for m in row["messages"]]}
                )
    if errors:
        shown = "\n  ".join(errors[:10])
        raise ValueError(f"{path}: {len(errors)} invalid row(s)\n  {shown}")
    if not rows:
        raise ValueError(f"{path}: no training rows found")
    return Dataset.from_list(rows)


def load_splits(
    train_file: str, eval_file: str | None, eval_fraction: float, seed: int
) -> tuple[Dataset, Dataset | None]:
    """Return (train, eval). An explicit eval_file wins over eval_fraction."""
    train = load_chat_dataset(train_file)
    if eval_file:
        return train, load_chat_dataset(eval_file)
    # Too few rows to hold any out meaningfully.
    if not eval_fraction or len(train) < 20:
        return train, None
    split = train.train_test_split(test_size=eval_fraction, seed=seed)
    return split["train"], split["test"]


def preview_row(tokenizer, dataset: Dataset, index: int = 0) -> str:
    """Return how the tokenizer's chat template renders one row."""
    return tokenizer.apply_chat_template(dataset[index]["messages"], tokenize=False)
