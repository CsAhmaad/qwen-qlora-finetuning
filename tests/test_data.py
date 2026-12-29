import json

import pytest

from qwen_sft.data import load_chat_dataset, load_splits

GOOD = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}


def write(tmp_path, rows):
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_bundled_sample_is_valid():
    assert len(load_chat_dataset("data/support_chat_sample.jsonl")) == 2


@pytest.mark.parametrize("bad", [
    [],
    {"text": "hi"},
    {"messages": []},
    {"messages": GOOD["messages"][:1]},
    {"messages": GOOD["messages"][::-1]},
    {"messages": [{"role": "system", "content": "x"}]},
    {"messages": [{"role": "user", "content": " "}, GOOD["messages"][1]]},
    {"messages": [{"role": "bot", "content": "x"}, GOOD["messages"][1]]},
])
def test_bad_rows_report_line_number(tmp_path, bad):
    with pytest.raises(ValueError, match="line 2"):
        load_chat_dataset(write(tmp_path, [GOOD, bad]))


def test_split_sizes(tmp_path):
    train, held_out = load_splits(write(tmp_path, [GOOD] * 40), None, 0.1, 42)
    assert (len(train), len(held_out)) == (36, 4)
    train, held_out = load_splits(write(tmp_path, [GOOD] * 5), None, 0.1, 42)
    assert (len(train), held_out) == (5, None)
