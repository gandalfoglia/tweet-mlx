#!/usr/bin/env python3
"""Prepare MLX chat JSONL files from poseljacob/tweet-human-vs-ai-v5."""
from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

DATASET_ID = "poseljacob/tweet-human-vs-ai-v5"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Exact WRITER_V5_SYSTEM prompt from train_writer_v5.py in poseljacob/Inkling-2-Mini-tweet-v5
WRITER_V5_SYSTEM = (
    "Turn a short rough spark into a tweet that sounds completely like a real person typing on X. "
    "Keep it sharp, direct, and natural — never like a marketer, AI assistant, or LinkedIn post. "
    "Stay faithful to the actual point and facts in the spark without inventing numbers, models, URLs, or @handles. "
    "Hard rules: no 'not X, it's Y' antithesis, no 'The #1 reason...', 'What if you...', 'Why? Because...', "
    "'Here's how...', 'Fix:', em-dashes, or hashtags. Output only the tweet."
)


def format_row(row: dict) -> dict:
    prompt = (row.get("prompt") or "").strip()
    if not prompt:
        spark = (row.get("spark") or "").strip()
        prompt = f"Spark: {spark}"
    target = (row.get("target_tweet") or "").strip()
    return {
        "messages": [
            {"role": "system", "content": WRITER_V5_SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": target},
        ]
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(
        DATASET_ID,
        data_files={
            "train": "writer_train_v5.jsonl",
            "valid": "writer_eval_v5.jsonl",
        },
    )

    sample_rows: list[dict] = []
    for split in ("train", "valid"):
        out_path = DATA_DIR / f"{split}.jsonl"
        rows: list[dict] = []
        for row in ds[split]:
            formatted = format_row(row)
            if formatted["messages"][1]["content"] and formatted["messages"][2]["content"]:
                rows.append(formatted)

        with out_path.open("w", encoding="utf-8") as f:
            for item in rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        print(f"Wrote {len(rows)} rows to {out_path}")
        if split == "train":
            sample_rows = rows[:2]

    print("\n--- Sample formatted rows (train) ---")
    for i, sample in enumerate(sample_rows, 1):
        print(f"\nSample {i}:")
        print(json.dumps(sample, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
