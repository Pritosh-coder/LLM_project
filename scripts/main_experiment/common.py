"""Shared helpers for the unified main experiment.

One prompt format, one decoding setup, and one text-based detection protocol
for every arm. The model/benchmark pair is chosen with the CWM_SETTING
environment variable (default ``opencoder-humaneval``, the original run):

  opencoder-humaneval | opencoder-mbpp | qwen-humaneval | qwen-mbpp

AI-assisted contribution; cite as such.
"""

from __future__ import annotations

import ast
import json
import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

from code_watermarking.watermark.green_red import green_tokens

MODELS = {
    "opencoder": ("infly/OpenCoder-1.5B-Instruct", "6d857a7e2ea67aa49af9deb80bad1eb460246b9d"),
    "qwen": ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "2e1fd397ee46e1388853d2af2c993145b0f1098a"),
}
HUMANEVAL_REVISION = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
SETTING = os.environ.get("CWM_SETTING", "opencoder-humaneval")
MODEL_NAME, BENCHMARK = SETTING.split("-")
assert MODEL_NAME in MODELS and BENCHMARK in ("humaneval", "mbpp"), SETTING
MODEL_ID, REVISION = MODELS[MODEL_NAME]
RESULTS_DIR = Path("results/main") if SETTING == "opencoder-humaneval" else Path(
    f"results/main_{SETTING.replace('-', '_')}")
KEY = b"iitd-trustworthy-llm-2026"  # experiment key; any fixed secret works
GAMMA = 0.5
CONTEXT_WIDTH = 1
SEED = 42
TEMPERATURE = 0.8
MAX_NEW_TOKENS = 384
VALIDATION_SIZE = 32
UNIGRAM_CONTEXT = (0,)  # fixed seed context for the context-free green list
MASK_CACHE = Path(f"results/main/vocab_masks_{MODEL_NAME}.npz") if MODEL_NAME != "opencoder" \
    else Path("results/main/vocab_masks.npz")


_PACKED: dict[tuple[tuple[int, ...], int], np.ndarray] = {}


@lru_cache(maxsize=512)
def green_mask(context: tuple[int, ...], vocab_size: int) -> np.ndarray:
    """Boolean green mask, exactly equal to ``green_tokens`` (cached).

    Every mask ever built is kept bit-packed (vocab/8 bytes), so a context's
    green list is derived from the key only once per process.
    """
    packed = _PACKED.get((context, vocab_size))
    if packed is None:
        mask = np.zeros(vocab_size, dtype=bool)
        mask[list(green_tokens(context, vocab_size, key=KEY, fraction=GAMMA))] = True
        _PACKED[(context, vocab_size)] = np.packbits(mask)
        return mask
    return np.unpackbits(packed, count=vocab_size).astype(bool)


def split_tasks(task_ids: list[str]) -> tuple[list[str], list[str]]:
    """Fixed validation/test split by seed (validation chooses hyperparameters)."""
    shuffled = sorted(task_ids)
    random.Random(SEED).shuffle(shuffled)
    validation = sorted(shuffled[:VALIDATION_SIZE], key=task_number)
    test = sorted(shuffled[VALIDATION_SIZE:], key=task_number)
    return validation, test


def task_number(task_id: str) -> int:
    return int(task_id.split("/")[1])


def _ruff_format(code: str) -> str | None:
    """Normalise reference indentation (MBPP mixes 1-, 2- and 4-space bodies)."""
    import subprocess
    import sys as _sys

    result = subprocess.run([str(Path(_sys.executable).parent / "ruff"), "format", "-"],
                            input=code, capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None


def mbpp_row(row: dict) -> dict | None:
    """Convert an MBPP test row to a HumanEval-style completion task.

    The prompt is the reference function's own signature followed by a
    docstring holding the task text and the first test assert, so the model
    writes the body exactly as in HumanEval. Returns None when the reference
    has no top-level function matching the tested name.
    """
    tests = list(row["test_list"])
    code = _ruff_format(row["code"].replace("\r\n", "\n"))
    if code is None:
        return None
    try:
        module = ast.parse(code)
        called = {node.func.id for node in ast.walk(ast.parse(tests[0]))
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    except SyntaxError:
        return None
    defined = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    targets = [node for node in defined if node.name in called]
    if len(targets) != 1:
        return None
    entry = targets[0].name
    lines = code.splitlines(keepends=True)
    target = targets[0]
    if target.body[0].lineno == target.lineno:
        return None  # one-line defs have no separate body to complete
    header = "".join(lines[target.lineno - 1 : target.body[0].lineno - 1])
    body_start = target.body[0].lineno - 1
    if isinstance(target.body[0], ast.Expr) and isinstance(
            getattr(target.body[0], "value", None), ast.Constant):
        body_start = target.body[0].end_lineno  # drop an existing docstring
    body = "".join(lines[body_start : target.end_lineno])
    # Everything before the target (imports, helpers) stays in the prompt.
    preamble = "".join(lines[: (target.decorator_list[0].lineno if target.decorator_list
                                 else target.lineno) - 1])
    text = " ".join(row["text"].split())
    prompt = (f"{preamble}{header}    \"\"\"{text}\n    >>> {tests[0].strip()}\n    \"\"\"\n")
    setup = (row.get("test_setup_code") or "").strip()
    test_code = "\n".join([setup, *tests]).strip()
    return {
        "task_id": f"Mbpp/{row['task_id']}", "prompt": prompt, "canonical_solution": body,
        "entry_point": entry,
        "test": f"def check(candidate):\n    pass\n\n{test_code}\n",
    }


def load_rows() -> dict[str, dict]:
    """Benchmark rows keyed by task id, all in HumanEval format."""
    from datasets import load_dataset

    if BENCHMARK == "humaneval":
        rows = load_dataset("openai/openai_humaneval", split="test", revision=HUMANEVAL_REVISION)
        return {row["task_id"]: dict(row) for row in rows}
    rows = load_dataset("google-research-datasets/mbpp", "full", split="test",
                        revision=MBPP_REVISION)
    converted = (mbpp_row(dict(row)) for row in rows)
    return {row["task_id"]: row for row in converted if row is not None}


load_humaneval_rows = load_rows  # backwards-compatible name


def model_prompt(row: dict, tokenizer) -> str:
    """Text the model is conditioned on (also used to replay entropies).

    OpenCoder: raw HumanEval-style completion (the original run).
    Qwen: its chat template with the function header pre-filled in the
    assistant turn, since raw completion under-reports Qwen's ability
    (12/32 vs 19/32 on the validation tasks).
    """
    if MODEL_NAME == "opencoder":
        return row["prompt"]
    request = ("Complete the following Python function. Return only the code.\n"
               f"```python\n{row['prompt']}```")
    chat = tokenizer.apply_chat_template([{"role": "user", "content": request}],
                                         tokenize=False, add_generation_prompt=True)
    return f"{chat}```python\n{row['prompt']}"


def tail_offset(completion: str) -> int | None:
    """End of the function body: a closing code fence or module-level text."""
    from code_watermarking.watermark.stopping import humaneval_tail_offset

    fence = completion.find("```")
    head = completion if fence < 0 else completion[:fence]
    offset = humaneval_tail_offset(head)
    if offset is not None:
        return offset
    return None if fence < 0 else fence


def trim_tail(tokens: list[int], decode) -> list[int]:
    """Longest whole-token prefix that ends at or before ``tail_offset``."""
    decoded = decode(tokens)
    boundary = tail_offset(decoded)
    if boundary is None:
        return tokens
    body = decoded[:boundary]
    for length in range(len(tokens), -1, -1):
        prefix = tokens[:length]
        if body.startswith(decode(prefix)):
            return prefix
    return []


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
