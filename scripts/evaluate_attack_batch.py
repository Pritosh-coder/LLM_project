"""Evaluate a source-preserving attack over a saved HumanEval generation manifest."""

from __future__ import annotations

import argparse
import ast
import json
import os
from collections import Counter
from math import isfinite
from pathlib import Path
from typing import Any

from code_watermarking.detection.detector import detect
from code_watermarking.evaluation.robustness_metrics import compare_scores
from code_watermarking.models.model_loader import load_model
from code_watermarking.robustness.base import TransformationError
from code_watermarking.robustness.comment_removal import strip_comments_and_docstrings
from code_watermarking.robustness.formatting import format_function_body
from code_watermarking.robustness.variable_renaming import rename_identifiers
from code_watermarking.utils.artifacts import archive_experiment, verify_experiment_archive
from code_watermarking.utils.config import load_config
from code_watermarking.watermark.entropy_trace import recompute_entropy_trace

_METHODS = ("unwatermarked", "green_red", "sweet")
_TRANSFORMATIONS = ("ruff", "comment_removal", "variable_renaming")
_WRAPPER = "def _completion():\n"


def _transform_body(code: str, transformation: str, seed: int, *, prompt: str) -> str:
    if transformation == "ruff":
        return format_function_body(code)
    wrapped = _WRAPPER + code
    if transformation == "comment_removal":
        transformed = strip_comments_and_docstrings(wrapped)
    elif transformation == "variable_renaming":
        transformed = rename_identifiers(prompt + code, seed=seed)
        if not transformed.startswith(prompt):
            raise TransformationError("Identifier renaming changed the HumanEval prompt")
        return transformed[len(prompt) :]
    else:
        raise ValueError(f"Unknown transformation: {transformation}")
    if not transformed.startswith(_WRAPPER):
        raise ValueError("Transformation changed the synthetic function wrapper")
    return transformed[len(_WRAPPER) :]


def _validate_record(record: dict[str, Any]) -> None:
    width = record.get("context_width")
    token_ids = record.get("token_ids")
    entropies = record.get("entropies")
    if type(width) is not int or width < 1:
        raise ValueError("Record has no positive context width")
    if not isinstance(token_ids, list) or not isinstance(entropies, list):
        raise ValueError("Record needs token IDs and entropies")
    if len(token_ids) != len(entropies) or len(token_ids) <= width:
        raise ValueError("Record has no aligned entropy trace beyond warm-up")
    if any(value is not None for value in entropies[:width]):
        raise ValueError("Warm-up entropy entries must be null")
    if any(
        value is None or not isfinite(value) or value < 0 for value in entropies[width:]
    ):
        raise ValueError("Record contains invalid entropy values")


def _compare(
    *,
    record: dict[str, Any],
    prompt: str,
    prompt_ids: list[int],
    model: Any,
    tokenizer: Any,
    device: str,
    key: bytes,
    thresholds: dict[str, float],
    entropy_atol: float,
    transformation: str,
    seed: int,
    replay_only: bool = False,
    cached_replay: bool = False,
) -> dict[str, Any]:
    _validate_record(record)
    code = record["code"]
    ast.parse(prompt + code, type_comments=True)
    width = record["context_width"]
    original_ids = record["token_ids"]
    saved_trace = record["entropies"]
    replay, vocab_size = recompute_entropy_trace(
        model, prompt_ids, original_ids, context_width=width, device=device, cached=cached_replay
    )
    if vocab_size != record["vocab_size"]:
        raise ValueError("Replay vocabulary differs from the generation record")
    pairs = list(zip(saved_trace[width:], replay[width:], strict=True))
    max_difference = max(abs(saved - fresh) for saved, fresh in pairs)
    gate_mismatches = sum(
        (saved > threshold) != (fresh > threshold)
        for saved, fresh in pairs
        for threshold in thresholds.values()
    )
    replay_report = {
        "tokens_compared": len(pairs),
        "max_abs_diff_nats": max_difference,
        "gate_mismatches": gate_mismatches,
        "tolerance_nats": entropy_atol,
    }
    if max_difference > entropy_atol or gate_mismatches:
        differences = []
        for index, (saved, fresh) in enumerate(pairs, start=width):
            flipped = [
                name for name, threshold in thresholds.items()
                if (saved > threshold) != (fresh > threshold)
            ]
            if flipped or abs(saved - fresh) > entropy_atol:
                differences.append({
                    "completion_token_index": index,
                    "token_id": original_ids[index],
                    "saved_entropy_nats": saved,
                    "replayed_entropy_nats": fresh,
                    "flipped_gates": flipped,
                })
        replay_report["mismatched_positions"] = differences
        return {"status": "replay_mismatch", "replay": replay_report}
    if replay_only:
        return {"status": "replay_ok", "replay": replay_report}

    transformed = _transform_body(code, transformation, seed, prompt=prompt)
    ast.parse(prompt + transformed, type_comments=True)
    changed = transformed != code
    transformed_ids = (
        tokenizer(transformed, add_special_tokens=False)["input_ids"]
        if changed
        else original_ids
    )
    transformed_trace, transformed_vocab = recompute_entropy_trace(
        model, prompt_ids, transformed_ids, context_width=width, device=device
    )
    if transformed_vocab != vocab_size:
        raise ValueError("Transformed vocabulary differs from the original")

    scores: dict[str, Any] = {}
    for label, text, ids, trace in (
        ("original", code, original_ids, replay),
        ("transformed", transformed, transformed_ids, transformed_trace),
    ):
        tokenization = {
            "tokenize": lambda _text, ids=ids: ids,
            "key": key,
            "vocab_size": vocab_size,
        }
        scores[label] = {
            "green_red": detect(
                text, {**record, "entropy_threshold": None}, **tokenization
            ),
            **{
                label: detect(
                    text,
                    {**record, "entropy_threshold": threshold},
                    entropies=trace,
                    **tokenization,
                )
                for label, threshold in thresholds.items()
            },
        }
    return {
        "status": "ok",
        "changed": changed,
        "replay": replay_report,
        "transformed_code": transformed,
        **scores,
    }


def _summarize(results: list[dict[str, Any]], seed: int, methods=_METHODS, detectors=("green_red", "sweet")) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for method in methods:
        group = [result for result in results if result["method"] == method]
        valid = [result for result in group if result["status"] == "ok"]
        item: dict[str, Any] = {
            "method": method,
            "attempted": len(group),
            "statuses": dict(Counter(result["status"] for result in group)),
            "changed": sum(result["changed"] for result in valid),
        }
        for detector in detectors:
            before = [
                result["original"][detector]["z_score"]
                if result["status"] == "ok" and result["changed"]
                else None
                for result in group
            ]
            after = [
                result["transformed"][detector]["z_score"]
                if result["status"] == "ok" and result["changed"]
                else None
                for result in group
            ]
            failed = [result["status"] != "ok" for result in group]
            item[detector] = compare_scores(
                before,
                after,
                transformation_failed=failed,
                seed=seed,
            )
        summary.append(item)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transformation", choices=_TRANSFORMATIONS, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--entropy-atol", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--watermark-config", default="configs/watermark.yaml")
    parser.add_argument("--replay-only", action="store_true", help="Skip transforms and scoring")
    parser.add_argument("--cached-replay", action="store_true", help="Use incremental KV replay")
    parser.add_argument("--task-id", action="append", help="Limit diagnostic to this task ID")
    args = parser.parse_args()
    if (args.cached_replay or args.task_id) and not args.replay_only:
        parser.error("--cached-replay and --task-id require --replay-only")

    if not isfinite(args.entropy_atol) or args.entropy_atol < 0:
        parser.error("entropy-atol must be finite and nonnegative")
    if args.output.exists():
        parser.error("output directory already exists")
    archive_path = args.output.with_suffix(".zip")
    if archive_path.exists():
        parser.error("output archive already exists")

    key_variable = load_config(args.watermark_config)["key_environment_variable"]
    key = os.environ.get(key_variable, "").encode()
    if not key:
        parser.error(f"Set {key_variable} to the key used during generation")

    manifest = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    task_ids = manifest["task_ids"]
    if args.task_id:
        if not set(args.task_id).issubset(task_ids):
            parser.error("requested task ID is missing from the source manifest")
        task_ids = [task for task in task_ids if task in args.task_id]
    thresholds = manifest.get("sweet_arms")
    if thresholds is None:
        thresholds = {"sweet": manifest["sweet_entropy_threshold"]}
    if not task_ids or not thresholds or any(
        not label.startswith("sweet") or not label.replace("_", "").isalnum()
        or not isfinite(value) or value < 0
        for label, value in thresholds.items()
    ):
        parser.error("manifest has no tasks or valid SWEET arms")
    methods = ("unwatermarked", "green_red", *thresholds)
    detectors = ("green_red", *thresholds)

    model_config = manifest["model"]
    model, tokenizer = load_model(
        model_config["model_id"],
        revision=model_config["revision"],
        dtype=args.dtype or model_config.get("dtype", "auto"),
        device=args.device,
    )
    args.output.mkdir(parents=True)
    results: list[dict[str, Any]] = []
    records_path = args.output / "results.jsonl"
    with records_path.open("w", encoding="utf-8") as stream:
        for task_index, task_id in enumerate(task_ids):
            tag = task_id.replace("/", "_")
            prompt = (args.source / f"{tag}.prompt.txt").read_text(encoding="utf-8")
            prompt_ids = tokenizer(prompt)["input_ids"]
            for method in methods:
                record = json.loads(
                    (args.source / f"{tag}_{method}.jsonl").read_text(encoding="utf-8")
                )
                try:
                    expected_method = "sweet" if method in thresholds else method
                    if record["method"] != expected_method or (
                        method in thresholds and record["entropy_threshold"] != thresholds[method]
                    ):
                        raise ValueError("Generation method or threshold differs from manifest")
                    payload = _compare(
                        record=record,
                        prompt=prompt,
                        prompt_ids=prompt_ids,
                        model=model,
                        tokenizer=tokenizer,
                        device=args.device,
                        key=key,
                        thresholds=thresholds,
                        entropy_atol=args.entropy_atol,
                        transformation=args.transformation,
                        seed=args.seed + task_index,
                        replay_only=args.replay_only,
                        cached_replay=args.cached_replay,
                    )
                except (SyntaxError, TransformationError, ValueError) as error:
                    payload = {"status": "comparison_error", "error": str(error)}
                entry = {"task_id": task_id, "method": method, **payload}
                results.append(entry)
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
                stream.flush()
            print(task_id, [item["status"] for item in results[-3:]], flush=True)

    summary = {
        "transformation": args.transformation,
        "source_manifest": manifest,
        "entropy_tolerance_nats": args.entropy_atol,
        "seed": args.seed,
        "replay_only": args.replay_only,
        "cached_replay": args.cached_replay,
        "evaluated_task_ids": task_ids,
        "methods": (
            [{"method": method, "statuses": dict(Counter(
                row["status"] for row in results if row["method"] == method
            ))} for method in methods]
            if args.replay_only else _summarize(results, args.seed, methods, detectors)
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    archive_experiment(args.output, archive_path)
    verify_experiment_archive(archive_path)
    print("SUMMARY", json.dumps(summary, allow_nan=False))
    print("Archive:", archive_path.resolve())


if __name__ == "__main__":
    main()
