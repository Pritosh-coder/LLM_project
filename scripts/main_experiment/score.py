"""Score every generation (and human solutions) from TEXT, before/after attacks.

For each sample and each attack (identity, ruff, comment_removal,
variable_renaming, composite):
  1. transform the completion text (fail -> status "failed"),
  2. retokenize the text exactly like a real detector would,
  3. replay entropies with the frozen model given the prompt,
  4. score with Green-Red, SWEET(tau) and EWD,
  5. grade functional correctness in the macOS sandbox.

Example:
  python scripts/main_experiment/score.py --files results/main/generations/*.jsonl --human
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    CONTEXT_WIDTH, GAMMA, KEY, MASK_CACHE, MODEL_ID, REVISION, UNIGRAM_CONTEXT, append_jsonl,
    green_mask,
    load_humaneval_rows, read_jsonl,
)
from evaluate_attack_batch import _transform_body  # noqa: E402
from vocab_masks import build_masks  # noqa: E402

import code_watermarking.detection.detector as detector_module  # noqa: E402
import code_watermarking.detection.ewd as ewd_module  # noqa: E402
from code_watermarking.detection.detector import detect  # noqa: E402
from code_watermarking.detection.ewd import detect_ewd  # noqa: E402
from code_watermarking.models.model_loader import load_model  # noqa: E402
from code_watermarking.robustness.base import TransformationError  # noqa: E402
from code_watermarking.utils.macos_sandbox import humaneval_program, run_python_check  # noqa: E402

ATTACKS = ("identity", "ruff", "comment_removal", "variable_renaming", "composite")
SWEET_THRESHOLDS = (0.3, 0.6, 0.9, 1.2)
MIN_TOKENS = (10, 20)


class _MaskSet:
    """Set-like view over a cached boolean mask (identical membership)."""

    def __init__(self, mask):
        self.mask = mask

    def __contains__(self, token):
        return bool(self.mask[token])

    def __rand__(self, other):
        return {token for token in other if self.mask[token]}


def _cached_green_tokens(context, vocab_size, *, key, fraction):
    assert key == KEY and fraction == GAMMA
    return _MaskSet(green_mask(tuple(context), vocab_size))


detector_module.green_tokens = _cached_green_tokens
ewd_module.green_tokens = _cached_green_tokens


def transform(code: str, attack: str, prompt: str, seed: int) -> str:
    if attack == "identity":
        return code
    if attack == "composite":
        for step in ("comment_removal", "variable_renaming", "ruff"):
            code = _transform_body(code, step, seed, prompt=prompt)
        return code
    return _transform_body(code, attack, seed, prompt=prompt)


def fast_trace(model, prompt_ids, ids, device):
    """Vectorized equivalent of recompute_entropy_trace (non-cached path)."""
    sequence = list(prompt_ids) + list(ids)
    inputs = torch.tensor([sequence[:-1]], device=device)
    logits = model(input_ids=inputs, use_cache=False, return_dict=True).logits[0].float()
    rows = logits[len(prompt_ids) - 1 :]  # row i predicts completion token i
    logp = torch.log_softmax(rows, dim=-1)
    entropy = (-(logp.exp() * logp).sum(-1)).clamp_min(0).tolist()
    return [None] * CONTEXT_WIDTH + entropy[CONTEXT_WIDTH:]


def general_score_n(ids, trace, vocab_size, *, unigram, eligible, gate):
    """Return (scored count, z) for the generalized (weighted) green-token score."""
    gamma = int(GAMMA * vocab_size) / vocab_size
    seen = set()
    green = total = squares = 0.0
    n = 0
    for index in range(CONTEXT_WIDTH, len(ids)):
        token = ids[index]
        if eligible is not None and not eligible[token]:
            continue
        entropy = trace[index]
        if isinstance(gate, float) and entropy <= gate:
            continue
        context = UNIGRAM_CONTEXT if unigram else tuple(ids[index - CONTEXT_WIDTH : index])
        key = token if unigram else (context, token)
        if key in seen:
            continue
        seen.add(key)
        w = entropy if gate == "ewd" else 1.0
        n += 1
        total += w
        squares += w * w
        if green_mask(context, vocab_size)[token]:
            green += w
    if squares == 0:
        return n, None
    return n, (green - gamma * total) / math.sqrt(gamma * (1 - gamma) * squares)


def general_score(ids, trace, vocab_size, *, unigram, eligible, gate, min_tokens):
    """Generalized (weighted) green-token z-score.

    gate: None (all positions), float tau (hard SWEET gate), or "ewd" (entropy weights).
    Dedup key is the token for unigram, (context, token) otherwise.
    """
    gamma = int(GAMMA * vocab_size) / vocab_size
    seen = set()
    green = total = squares = 0.0
    n = 0
    for index in range(CONTEXT_WIDTH, len(ids)):
        token = ids[index]
        if eligible is not None and not eligible[token]:
            continue
        entropy = trace[index]
        if isinstance(gate, float) and entropy <= gate:
            continue
        context = UNIGRAM_CONTEXT if unigram else tuple(ids[index - CONTEXT_WIDTH : index])
        key = token if unigram else (context, token)
        if key in seen:
            continue
        seen.add(key)
        w = entropy if gate == "ewd" else 1.0
        n += 1
        total += w
        squares += w * w
        if green_mask(context, vocab_size)[token]:
            green += w
    if n < min_tokens or squares == 0:
        return None
    return (green - gamma * total) / math.sqrt(gamma * (1 - gamma) * squares)


VARIANT_GATES = [None, *SWEET_THRESHOLDS, "ewd"]


def gate_name(gate):
    return "none" if gate is None else ("ewd" if gate == "ewd" else f"t{gate:g}")


_CALLS = {"n": 0}


def score_text(code, prompt_ids, model, tokenizer, device, vocab_size, masks):
    ids = tokenizer(code, add_special_tokens=False)["input_ids"]
    if len(ids) <= CONTEXT_WIDTH:
        return {"n_tokens": len(ids), "scores": None}
    trace = fast_trace(model, prompt_ids, ids, device)
    scores = {}
    # Generalized family: context {ctx, uni} x mask x gate, computed once.
    for unigram in (False, True):
        for mask_name in ("all", "nonsyntax", "invariant"):
            eligible = None if mask_name == "all" else masks[mask_name]
            for gate in VARIANT_GATES:
                n, z = general_score_n(ids, trace, vocab_size, unigram=unigram,
                                       eligible=eligible, gate=gate)
                for m in MIN_TOKENS:
                    name = f"{'uni' if unigram else 'ctx'}-{mask_name}-{gate_name(gate)}@{m}"
                    scores[name] = z if n >= m else None
    # Baseline names are aliases of the generalized scorer (verified below).
    for m in MIN_TOKENS:
        scores[f"green_red@{m}"] = scores[f"ctx-all-none@{m}"]
        for tau in SWEET_THRESHOLDS:
            scores[f"sweet{tau:g}@{m}"] = scores[f"ctx-all-t{tau:g}@{m}"]
        scores[f"ewd@{m}"] = scores[f"ctx-all-ewd@{m}"]
    # Every 20th record: cross-check against the repo's reference detectors.
    _CALLS["n"] += 1
    if _CALLS["n"] % 20 == 1:
        config = {"context_width": CONTEXT_WIDTH, "green_fraction": GAMMA}
        common = {"tokenize": lambda _: ids, "key": KEY, "vocab_size": vocab_size}
        for m in MIN_TOKENS:
            refs = {
                f"green_red@{m}": detect(code, config, min_scored_tokens=m, **common)["z_score"],
                f"sweet0.6@{m}": detect(code, {**config, "entropy_threshold": 0.6},
                                        entropies=trace, min_scored_tokens=m, **common)["z_score"],
                f"ewd@{m}": detect_ewd(ids, trace, context_width=CONTEXT_WIDTH,
                                       green_fraction=GAMMA, key=KEY, vocab_size=vocab_size,
                                       min_scored_tokens=m)["z_score"],
            }
            for name, ref in refs.items():
                got = scores[name]
                assert (ref is None) == (got is None) and (ref is None or abs(ref - got) < 1e-9), (
                    name, ref, got)
    return {"n_tokens": len(ids), "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="*", type=Path, default=[])
    parser.add_argument("--human", action="store_true", help="also score canonical solutions")
    parser.add_argument("--attacks", nargs="*", default=list(ATTACKS))
    parser.add_argument("--out", type=Path, default=Path("results/main/scores.jsonl"))
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    rows = load_humaneval_rows()
    samples = []
    for path in args.files:
        for record in read_jsonl(path):
            samples.append({"source": path.stem, **record})
    if args.human:
        for task_id, row in rows.items():
            samples.append({"source": "human", "task_id": task_id,
                            "code": row["canonical_solution"]})

    done = {(r["source"], r["task_id"], r["attack"]) for r in read_jsonl(args.out)}
    model, tokenizer = load_model(MODEL_ID, revision=REVISION, dtype="float16", device=args.device)
    vocab_size = model.get_output_embeddings().weight.shape[0]
    masks = build_masks(tokenizer, vocab_size, MASK_CACHE)
    pool = ThreadPoolExecutor(6)

    for sample in samples:
        row = rows[sample["task_id"]]
        prompt = row["prompt"]
        prompt_ids = tokenizer(prompt)["input_ids"]
        seed = int(sample["task_id"].split("/")[1])
        pending = []
        for attack in args.attacks:
            key = (sample["source"], sample["task_id"], attack)
            if key in done:
                continue
            record = {"source": sample["source"], "task_id": sample["task_id"], "attack": attack}
            try:
                code = transform(sample["code"], attack, prompt, seed)
            except (TransformationError, ValueError, SyntaxError) as error:
                append_jsonl(args.out, {**record, "status": "failed", "error": str(error)[:200]})
                continue
            with torch.inference_mode():
                scored = score_text(code, prompt_ids, model, tokenizer, args.device,
                                    vocab_size, masks)
            program = humaneval_program(prompt, code, row["test"], row["entry_point"])
            record.update(
                status="ok", changed=code != sample["code"], code=code,
                sha256=hashlib.sha256(code.encode()).hexdigest(), **scored,
            )
            pending.append((record, pool.submit(run_python_check, program)))
        for record, future in pending:
            verdict = future.result()
            record["passed"] = verdict["passed"]
            record["exec_status"] = verdict["status"]
            append_jsonl(args.out, record)
        print(sample["source"], sample["task_id"], flush=True)


if __name__ == "__main__":
    main()
