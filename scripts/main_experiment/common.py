"""Shared helpers for the unified HumanEval main experiment.

One model, one prompt format, one decoding setup, and one text-based
detection protocol for every arm. AI-assisted contribution; cite as such.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

from code_watermarking.watermark.green_red import green_tokens

MODEL_ID = "infly/OpenCoder-1.5B-Instruct"
REVISION = "6d857a7e2ea67aa49af9deb80bad1eb460246b9d"
HUMANEVAL_REVISION = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
KEY = b"iitd-trustworthy-llm-2026"  # experiment key; any fixed secret works
GAMMA = 0.5
CONTEXT_WIDTH = 1
SEED = 42
TEMPERATURE = 0.8
MAX_NEW_TOKENS = 384
VALIDATION_SIZE = 32
UNIGRAM_CONTEXT = (0,)  # fixed seed context for the context-free green list
MASK_CACHE = Path("results/main/vocab_masks.npz")


@lru_cache(maxsize=3000)
def green_mask(context: tuple[int, ...], vocab_size: int) -> np.ndarray:
    """Boolean green mask, exactly equal to ``green_tokens`` (cached)."""
    mask = np.zeros(vocab_size, dtype=bool)
    mask[list(green_tokens(context, vocab_size, key=KEY, fraction=GAMMA))] = True
    return mask


def split_tasks(task_ids: list[str]) -> tuple[list[str], list[str]]:
    """Fixed validation/test split by seed (validation chooses hyperparameters)."""
    shuffled = sorted(task_ids)
    random.Random(SEED).shuffle(shuffled)
    validation = sorted(shuffled[:VALIDATION_SIZE], key=lambda t: int(t.split("/")[1]))
    test = sorted(shuffled[VALIDATION_SIZE:], key=lambda t: int(t.split("/")[1]))
    return validation, test


def load_humaneval_rows():
    from datasets import load_dataset

    rows = load_dataset("openai/openai_humaneval", split="test", revision=HUMANEVAL_REVISION)
    return {row["task_id"]: dict(row) for row in rows}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
