"""Validate the isolated grader on a PBS compute node with trusted reference data."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

from code_watermarking.evaluation.humaneval_grader import evaluate_humaneval
from code_watermarking.utils.humaneval_transport import CandidateTransportError

# Hash the grading fields of the pinned HumanEval revision in task-ID order.
REFERENCE_SHA256 = "3b7e92fa0c964b3141016785053929270423f163e02606f47bd07a2d8ce2127f"


def evaluate(source, tests, entry_point, image, *, trusted_prompt=""):
    try:
        passed = evaluate_humaneval(
            source, tests, entry_point, image_path=image, trusted_prompt=trusted_prompt,
        )
        return passed, ""
    except CandidateTransportError as error:
        return False, str(error)


def prepare(output):
    import pyarrow.parquet as parquet

    revision = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
    url = (
        "https://huggingface.co/datasets/openai/openai_humaneval/"
        f"resolve/{revision}/openai_humaneval/test-00000-of-00001.parquet"
    )
    with urlopen(url, timeout=90) as response:
        rows = parquet.read_table(io.BytesIO(response.read())).to_pylist()
    validate_reference(rows)
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    print(output)


def validate_reference(rows):
    expected = {f"HumanEval/{index}" for index in range(164)}
    if len(rows) != 164 or {row["task_id"] for row in rows} != expected:
        raise ValueError("Expected the 164 distinct official HumanEval tasks")

    fields = ("task_id", "entry_point", "prompt", "test", "canonical_solution")
    records = [[row[k] for k in fields] for row in sorted(rows, key=lambda r: r["task_id"])]
    payload = json.dumps(records, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(payload).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Reference contents differ from the pinned HumanEval revision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Fetch the pinned benchmark")
    prep.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run", help="Run through Apptainer on a PBS compute node")
    run.add_argument("--image", required=True)
    run.add_argument("--canonical-jsonl", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument(
        "--task", action="append", metavar="HumanEval/N",
        help="Run a specific canonical task after smoke checks. Repeat to select several.",
    )
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
        return
    canonical = [
        json.loads(line) for line in args.canonical_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    validate_reference(canonical)
    if args.task:
        selected = set(args.task)
        unknown = selected.difference(row["task_id"] for row in canonical)
        if unknown:
            parser.error("Unknown tasks: " + ", ".join(sorted(unknown)))
        canonical = [row for row in canonical if row["task_id"] in selected]

    tests = "def check(f):\n    assert f() == (1, 2)\n"
    smoke = (
        ("correct", "def f(): return (1, 2)", True),
        ("wrong_type", "def f(): return [1, 2]", False),
        ("worker_terminates", "raise RuntimeError('startup failure')", False),
        ("timeout", "def f():\n    import time\n    time.sleep(30)", False),
        ("unsupported_reply", "def f(): return object()", False),
    )
    with args.output.open("x", encoding="utf-8") as output:
        def record(task, passed, expected, error):
            row = dict(task_id=task, passed=passed, expected=expected, error=error)
            print(json.dumps(row), file=output, flush=True)
            print(task, passed, error, flush=True)
            return passed == expected

        smoke_matches = []
        for name, source, expected in smoke:
            passed, error = evaluate(source, tests, "f", args.image)
            smoke_matches.append(record(name, passed, expected, error))
        if not all(smoke_matches):
            raise SystemExit("Smoke checks failed; canonical run did not start")
        print("SMOKE 5/5", flush=True)

        count = 0
        for row in canonical:
            passed, error = evaluate(
                row["prompt"] + row["canonical_solution"],
                row["test"], row["entry_point"], args.image, trusted_prompt=row["prompt"],
            )
            count += record(row["task_id"], passed, True, error)
        print(f"CANONICAL {count}/{len(canonical)}", flush=True)
        if count != len(canonical):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
