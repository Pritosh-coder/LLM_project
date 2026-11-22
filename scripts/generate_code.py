"""Generate a completion and aligned entropy trace from a prompt file."""

import argparse
import os
from pathlib import Path

from code_watermarking.schema import write_jsonl
from code_watermarking.utils.config import load_config
from code_watermarking.watermark.generation import generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--method", choices=["unwatermarked", "green_red", "sweet"], required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--entropy-threshold", type=float)
    parser.add_argument(
        "--stop-at-humaneval-boundary",
        action="store_true",
        help="Stop at the first module-level line after the generated function body.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    watermark = load_config(config["watermark_config"])
    if args.entropy_threshold is not None:
        watermark["entropy_threshold"] = args.entropy_threshold
    key = (
        os.environ.get(watermark["key_environment_variable"], "").encode()
        if args.method != "unwatermarked"
        else b""
    )
    result = generate(
        args.prompt_file.read_text(encoding="utf-8"),
        config,
        model_config=load_config(config["model_config"]),
        watermark_config=watermark,
        method=args.method,
        key=key,
        device=args.device,
        stop_at_humaneval_boundary=args.stop_at_humaneval_boundary,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, [result])


if __name__ == "__main__":
    main()
