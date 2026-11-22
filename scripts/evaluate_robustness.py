"""Verify entropy replay and compare one HumanEval completion after Ruff."""

import argparse
import ast
import json
import os
from importlib.metadata import version
from math import isfinite
from pathlib import Path

from code_watermarking.detection.detector import detect
from code_watermarking.models.model_loader import load_model
from code_watermarking.robustness.formatting import format_function_body
from code_watermarking.utils.config import load_config
from code_watermarking.watermark.entropy_trace import recompute_entropy_trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True, help="Original SWEET JSONL record")
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--watermark-config", default="configs/watermark.yaml")
    parser.add_argument("--entropy-atol", type=float, default=0.05, help="Tolerance in nats")
    args = parser.parse_args()

    if not isfinite(args.entropy_atol) or args.entropy_atol < 0:
        parser.error("entropy-atol must be finite and nonnegative")
    key_variable = load_config(args.watermark_config)["key_environment_variable"]
    key = os.environ.get(key_variable, "").encode()
    if not key:
        parser.error(f"Set {key_variable} to the key used in the original run")

    sample = json.loads(args.record.read_text(encoding="utf-8"))
    prompt = args.prompt_file.read_text(encoding="utf-8")
    threshold = sample["entropy_threshold"]
    if sample["method"] != "sweet" or threshold is None:
        parser.error("The source record must be a SWEET completion with an entropy threshold")
    width = sample["context_width"]
    if type(width) is not int or width < 1:
        parser.error("The source record must specify a positive context width")
    original_ids = sample["token_ids"]
    saved = sample["entropies"]
    if len(original_ids) != len(saved) or len(original_ids) <= width:
        parser.error("The source record needs an aligned entropy trace beyond warm-up")
    if any(value is not None for value in saved[:width]) or any(
        value is None or not isfinite(value) or value < 0 for value in saved[width:]
    ):
        parser.error("The source record contains invalid entropy values")
    ast.parse(prompt + sample["code"], type_comments=True)

    model, tokenizer = load_model(
        sample["model_id"], revision=sample["model_revision"], dtype=args.dtype, device=args.device
    )
    prompt_ids = tokenizer(prompt)["input_ids"]
    replay, vocab_size = recompute_entropy_trace(
        model, prompt_ids, original_ids, context_width=width, device=args.device
    )
    if vocab_size != sample["vocab_size"]:
        raise ValueError("Replay vocabulary does not match the original generation")

    pairs = list(zip(saved[width:], replay[width:], strict=True))
    max_diff = max(abs(before - after) for before, after in pairs)
    gate_mismatches = sum((before > threshold) != (after > threshold) for before, after in pairs)
    report = {
        "model_id": sample["model_id"],
        "model_revision": sample["model_revision"],
        "entropy_threshold": threshold,
        "replay": {
            "tokens_compared": len(pairs),
            "max_abs_diff_nats": max_diff,
            "gate_mismatches": gate_mismatches,
            "tolerance_nats": args.entropy_atol,
            "passed": max_diff <= args.entropy_atol and gate_mismatches == 0,
        },
    }

    if report["replay"]["passed"]:
        formatted = format_function_body(sample["code"])
        original_ast = ast.parse(prompt + sample["code"], type_comments=True)
        formatted_ast = ast.parse(prompt + formatted, type_comments=True)
        if ast.dump(original_ast) != ast.dump(formatted_ast):
            raise ValueError("Ruff changed the parsed program")
        changed = formatted != sample["code"]
        formatted_ids = (
            tokenizer(formatted, add_special_tokens=False)["input_ids"] if changed else original_ids
        )
        formatted_trace, _ = recompute_entropy_trace(
            model, prompt_ids, formatted_ids, context_width=width, device=args.device
        )
        report["ruff"] = {"version": version("ruff"), "changed": changed}
        for name, code, ids, trace in (
            ("original", sample["code"], original_ids, replay),
            ("formatted", formatted, formatted_ids, formatted_trace),
        ):
            tokenization = dict(tokenize=lambda _, ids=ids: ids, key=key, vocab_size=vocab_size)
            report[name] = {
                "code": code,
                "token_ids": ids,
                "entropies": trace,
                "green_red": detect(code, {**sample, "entropy_threshold": None}, **tokenization),
                "sweet": detect(code, sample, entropies=trace, **tokenization),
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("replay", "ruff") if key in report}))
    for name in ("original", "formatted"):
        if name in report:
            print(name, json.dumps({mode: report[name][mode] for mode in ("green_red", "sweet")}))
    print("Saved to", args.output)
    if not report["replay"]["passed"]:
        parser.exit(1, "Entropy replay did not match. Formatter comparison skipped.\n")


if __name__ == "__main__":
    main()
