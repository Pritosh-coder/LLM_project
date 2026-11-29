"""Generate HumanEval completions for one arm (resumable JSONL).

Arms: unwatermarked | green_red | sweet (requires --threshold).
Example:
  python scripts/main_experiment/generate.py --arm green_red --delta 2 --split all
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RESULTS_DIR, model_prompt, tail_offset, trim_tail,
    CONTEXT_WIDTH, MAX_NEW_TOKENS, MODEL_ID, REVISION, SEED, TEMPERATURE,
    MASK_CACHE, UNIGRAM_CONTEXT, append_jsonl, green_mask, load_humaneval_rows, read_jsonl,
    split_tasks,
)
from vocab_masks import build_masks  # noqa: E402

from code_watermarking.models.model_loader import load_model  # noqa: E402
from code_watermarking.watermark.stopping import (  # noqa: E402
    HumanEvalStoppingCriteria, trim_humaneval_tail,
)


def fast_entropy(logits) -> float:
    """Float64 tensor version of ``logit_entropy`` (same value, ~50x faster)."""
    logp = torch.log_softmax(logits.detach().float().cpu().double(), dim=-1)
    return float(-(logp.exp() * logp).nansum())


class WatermarkProcessor:
    """Green-Red / SWEET logit bias, same semantics as EntropyGatedLogitsProcessor.

    Entropy is computed from the incoming (pre-bias, pre-temperature) scores.
    Positions inside the first CONTEXT_WIDTH completion tokens are unmodified.
    """

    def __init__(self, prompt_width: int, delta: float, threshold: float | None,
                 *, unigram: bool = False, eligible=None):
        self.prompt_width = prompt_width
        self.delta = delta
        self.threshold = threshold
        self.unigram = unigram
        self.eligible = eligible  # boolean vocab mask or None (all tokens)
        self.entropies: list[float | None] = []

    def __call__(self, input_ids, scores):
        warmup = input_ids.shape[1] < self.prompt_width + CONTEXT_WIDTH
        entropy = None if warmup else fast_entropy(scores[0])
        self.entropies.append(entropy)
        if warmup or self.delta == 0:
            return scores
        if self.threshold is not None and entropy <= self.threshold:
            return scores
        # Unigram (Zhao et al. 2023): one fixed, key-derived green list.
        context = UNIGRAM_CONTEXT if self.unigram else tuple(input_ids[0, -CONTEXT_WIDTH:].tolist())
        mask = green_mask(context, scores.shape[1])
        if self.eligible is not None:
            mask = mask & self.eligible[: scores.shape[1]]
        bias = torch.from_numpy(mask).to(scores.device, scores.dtype) * self.delta
        return scores + bias.unsqueeze(0)


class BatchWatermarkProcessor:
    """Row-wise WatermarkProcessor for left-padded batches (same per-row rule)."""

    def __init__(self, prompt_width: int, batch: int, delta: float, threshold: float | None,
                 *, unigram: bool = False, eligible=None):
        self.prompt_width = prompt_width
        self.delta = delta
        self.threshold = threshold
        self.unigram = unigram
        self.eligible = eligible
        self.entropies: list[list[float | None]] = [[] for _ in range(batch)]

    def __call__(self, input_ids, scores):
        warmup = input_ids.shape[1] < self.prompt_width + CONTEXT_WIDTH
        if warmup:
            for row in self.entropies:
                row.append(None)
            return scores
        logp = torch.log_softmax(scores.detach().float().cpu().double(), dim=-1)
        entropy = (-(logp.exp() * logp).nansum(-1)).tolist()
        if self.delta == 0:
            for row, value in zip(self.entropies, entropy):
                row.append(value)
            return scores
        masks = []
        for index, value in enumerate(entropy):
            self.entropies[index].append(value)
            if self.threshold is not None and value <= self.threshold:
                masks.append(np.zeros(scores.shape[1], dtype=bool))
                continue
            context = UNIGRAM_CONTEXT if self.unigram else tuple(
                input_ids[index, -CONTEXT_WIDTH:].tolist())
            mask = green_mask(context, scores.shape[1])
            if self.eligible is not None:
                mask = mask & self.eligible[: scores.shape[1]]
            masks.append(mask)
        bias = torch.from_numpy(np.stack(masks)).to(scores.device, scores.dtype) * self.delta
        return scores + bias


class BatchStop:
    """Per-row HumanEval tail stop (returns a bool tensor, one entry per row)."""

    def __init__(self, prompt_width: int, decode):
        self.prompt_width = prompt_width
        self.decode = decode

    def __call__(self, input_ids, scores, **kwargs):
        done = [tail_offset(self.decode(row[self.prompt_width:].tolist())) is not None
                for row in input_ids]
        return torch.tensor(done, device=input_ids.device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["unwatermarked", "green_red", "sweet"])
    parser.add_argument("--delta", type=float, default=2.0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--split", choices=["all", "validation", "test"], default="all")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "generations")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--unigram", action="store_true", help="context-free green list")
    parser.add_argument("--batch-size", type=int, default=1,
                        help=">1 samples several tasks at once (left padding); 1 = original run")
    parser.add_argument("--mask", choices=["all", "nonsyntax", "invariant"], default="all")
    args = parser.parse_args()
    if args.arm == "sweet" and args.threshold is None:
        parser.error("--threshold is required for sweet")
    delta = 0.0 if args.arm == "unwatermarked" else args.delta
    threshold = args.threshold if args.arm == "sweet" else None

    name = args.arm if args.arm == "unwatermarked" else f"{args.arm}_d{delta:g}"
    if threshold is not None:
        name += f"_t{threshold:g}"
    if args.unigram:
        name += "_uni"
    if args.mask != "all":
        name += f"_m{args.mask}"
    path = args.out / f"{name}.jsonl"
    done = {record["task_id"] for record in read_jsonl(path)}

    rows = load_humaneval_rows()
    validation, test = split_tasks(list(rows))
    task_ids = {"all": sorted(rows, key=lambda t: int(t.split("/")[1])),
                "validation": validation, "test": test}[args.split]

    model, tokenizer = load_model(MODEL_ID, revision=REVISION, dtype="float16", device=args.device)
    from transformers import LogitsProcessorList, StoppingCriteriaList, set_seed

    eligible = None
    if args.mask != "all":
        vocab_size = model.get_output_embeddings().weight.shape[0]
        eligible = build_masks(tokenizer, vocab_size, MASK_CACHE)[args.mask]

    def decode(tokens):
        return tokenizer.decode(tokens, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if args.batch_size > 1:
        tokenizer.padding_side = "left"
        todo = [task_id for task_id in task_ids if task_id not in done]
        for offset in range(0, len(todo), args.batch_size):
            batch = todo[offset : offset + args.batch_size]
            start = time.time()
            inputs = tokenizer([model_prompt(rows[t], tokenizer) for t in batch], return_tensors="pt",
                               padding=True).to(args.device)
            width = inputs["input_ids"].shape[1]
            processor = BatchWatermarkProcessor(width, len(batch), delta, threshold,
                                                unigram=args.unigram, eligible=eligible)
            set_seed(SEED + task_ids.index(batch[0]))
            with torch.inference_mode():
                sequences = model.generate(
                    **inputs, logits_processor=LogitsProcessorList([processor]),
                    stopping_criteria=StoppingCriteriaList([BatchStop(width, decode)]),
                    max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                    top_k=0, top_p=1.0, num_beams=1, pad_token_id=pad_id,
                )
            seconds = (time.time() - start) / len(batch)
            for index, task_id in enumerate(batch):
                tokens = sequences[index, width:].tolist()
                cut = [i for i, t in enumerate(tokens) if t in (tokenizer.eos_token_id, pad_id)]
                hit_eos = bool(cut) and tokens[cut[0]] == tokenizer.eos_token_id
                generated = len(tokens)
                tokens = tokens[: cut[0]] if cut else tokens
                kept = trim_tail(tokens, decode)
                append_jsonl(path, {
                    "task_id": task_id, "arm": args.arm, "delta": delta, "threshold": threshold,
                    "code": decode(kept), "token_ids": kept,
                    "entropies": processor.entropies[index][: len(kept)],
                    "raw_length": len(tokens), "hit_eos": hit_eos,
                    "hit_cap": not cut and generated >= MAX_NEW_TOKENS
                    and tail_offset(decode(tokens)) is None,
                    "seconds": round(seconds, 2), "batch_size": args.batch_size,
                })
            print(f"{name} {batch[0]}..{batch[-1]} {seconds:.1f}s/task", flush=True)
        return

    for task_id in task_ids:
        if task_id in done:
            continue
        start = time.time()
        prompt = model_prompt(rows[task_id], tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt").to(args.device)
        width = inputs["input_ids"].shape[1]
        processor = WatermarkProcessor(width, delta, threshold,
                                       unigram=args.unigram, eligible=eligible)
        set_seed(SEED)
        with torch.inference_mode():
            sequences = model.generate(
                **inputs,
                logits_processor=LogitsProcessorList([processor]),
                stopping_criteria=StoppingCriteriaList([HumanEvalStoppingCriteria(width, decode)]),
                max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                top_k=0, top_p=1.0, num_beams=1,
                pad_token_id=tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            )
        tokens = sequences[0, width:].tolist()
        eos = tokenizer.eos_token_id
        hit_eos = eos in tokens
        if hit_eos:
            tokens = tokens[: tokens.index(eos)]
        kept = trim_humaneval_tail(tokens, decode)
        append_jsonl(path, {
            "task_id": task_id, "arm": args.arm, "delta": delta, "threshold": threshold,
            "code": decode(kept), "token_ids": kept,
            "entropies": processor.entropies[: len(kept)],
            "raw_length": len(tokens), "hit_eos": hit_eos,
            "hit_cap": len(sequences[0]) - width >= MAX_NEW_TOKENS,
            "seconds": round(time.time() - start, 2),
        })
        print(f"{name} {task_id} {len(kept)} tok {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
