"""Step 01 - build a clean instruction dataset.

Downloads a public text-to-SQL dataset, cleans it, and writes fixed-seed
train / eval / test JSONL splits. The test split is held out for the benchmark.

Each output row: {"system", "instruction", "context", "response"}.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .config import Config, DataConfig, config_from_cli

SPLITS = ("train", "eval", "test")
_WS = re.compile(r"\s+")
_SQL_START = re.compile(r"^(select|with)\b", re.IGNORECASE)


def normalize_text(text: object) -> str:
    """NFKC-normalize, drop control characters and collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    return _WS.sub(" ", text).strip()


def clean_rows(rows: list[dict], cfg: DataConfig) -> tuple[list[dict], Counter]:
    """Normalize, filter and deduplicate raw rows. Returns (clean rows, drop reasons)."""
    dropped: Counter = Counter()
    seen: set[tuple[str, str]] = set()
    clean: list[dict] = []
    for row in rows:
        question = normalize_text(row.get("question"))
        context = normalize_text(row.get("context"))
        answer = normalize_text(row.get("answer")).rstrip(";").strip()

        if not question or not context or not answer:
            dropped["empty_field"] += 1
        elif len(question) < cfg.min_question_chars:
            dropped["question_too_short"] += 1
        elif len(question) + len(context) + len(answer) > cfg.max_chars:
            dropped["too_long"] += 1
        elif not _SQL_START.match(answer):
            dropped["not_a_query"] += 1
        elif "create table" not in context.lower():
            dropped["no_schema"] += 1
        elif (key := (question.lower(), context.lower())) in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(key)
            clean.append(
                {
                    "system": cfg.system_prompt,
                    "instruction": question,
                    "context": context,
                    "response": answer,
                }
            )
    return clean, dropped


def split_rows(rows: list[dict], cfg: DataConfig) -> dict[str, list[dict]]:
    """Deterministic shuffle, optional cap, then train / eval / test split."""
    rows = list(rows)
    random.Random(cfg.seed).shuffle(rows)
    if cfg.max_samples is not None:
        rows = rows[: cfg.max_samples]
    held_out = cfg.eval_size + cfg.test_size
    if len(rows) <= held_out:
        raise ValueError(
            f"Only {len(rows)} clean rows; need more than eval_size + test_size = {held_out}."
        )
    return {
        "test": rows[: cfg.test_size],
        "eval": rows[cfg.test_size : held_out],
        "train": rows[held_out:],
    }


def to_messages(row: dict, include_response: bool = True) -> list[dict]:
    """Chat messages for one row. The schema goes in the user turn."""
    messages = [
        {"role": "system", "content": row["system"]},
        {
            "role": "user",
            "content": f"Schema:\n{row['context']}\n\nQuestion: {row['instruction']}",
        },
    ]
    if include_response:
        messages.append({"role": "assistant", "content": row["response"]})
    return messages


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_split(cfg: Config, split: str) -> list[dict]:
    path = Path(cfg.data.processed_dir) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `lora-data` first.")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build(cfg: Config) -> dict:
    from datasets import load_dataset

    raw = load_dataset(cfg.data.source, split="train")
    clean, dropped = clean_rows(list(raw), cfg.data)
    splits = split_rows(clean, cfg.data)

    out_dir = Path(cfg.data.processed_dir)
    for name in SPLITS:
        write_jsonl(splits[name], out_dir / f"{name}.jsonl")

    report = {
        "source": cfg.data.source,
        "raw_rows": len(raw),
        "clean_rows": len(clean),
        "dropped": dict(dropped),
        "splits": {name: len(splits[name]) for name in SPLITS},
        "seed": cfg.data.seed,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    cfg = config_from_cli(__doc__.splitlines()[0])
    print(json.dumps(build(cfg), indent=2))


if __name__ == "__main__":
    main()
