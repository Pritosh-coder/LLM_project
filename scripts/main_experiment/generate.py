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

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CONTEXT_WIDTH, MAX_NEW_TOKENS, MODEL_ID, REVISION, SEED, TEMPERATURE,
    MASK_CACHE, UNIGRAM_CONTEXT, append_jsonl, green_mask, load_humaneval_rows, read_jsonl,
    split_tasks,
)
from vocab_masks import build_masks  # noqa: E402

from code_watermarking.models.model_loader import load_model  # noqa: E402
from code_watermarking.watermark.generation import logit_entropy  # noqa: E402
from code_watermarking.watermark.stopping import (  # noqa: E402
    HumanEvalStoppingCriteria, trim_humaneval_tail,
)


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
        entropy = None if warmup else logit_entropy(scores[0].float().tolist())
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["unwatermarked", "green_red", "sweet"])
    parser.add_argument("--delta", type=float, default=2.0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--split", choices=["all", "validation", "test"], default="all")
    parser.add_argument("--out", type=Path, default=Path("results/main/generations"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--unigram", action="store_true", help="context-free green list")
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

    for task_id in task_ids:
        if task_id in done:
            continue
        start = time.time()
        prompt = rows[task_id]["prompt"]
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
