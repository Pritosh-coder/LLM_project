"""Download the configured HumanEval split and export normalized JSONL."""

import argparse
from pathlib import Path

from code_watermarking.datasets.humaneval import load_humaneval
from code_watermarking.schema import write_jsonl
from code_watermarking.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation.yaml", help="Benchmark configuration")
    parser.add_argument("--output", type=Path, default=Path("data/processed/humaneval.jsonl"),
                        help="Destination for normalized HumanEval tasks")
    args = parser.parse_args()

    settings = load_config(args.config)["datasets"]["humaneval"]
    tasks = load_humaneval(
        settings["id"],
        settings["split"],
        revision=settings["revision"],
        config=settings["config"],
        expected_count=settings["expected_count"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, tasks)
    print(f"Wrote {len(tasks)} HumanEval tasks to {args.output}")


if __name__ == "__main__":
    main()
