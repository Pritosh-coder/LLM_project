"""Grade trusted MBPP experiment archives with the isolated HPC worker."""

import argparse
import json
import os
import zipfile
from collections import Counter
from pathlib import Path

from mbpp_reward_adapter_smoke import check_for_task


DATA_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"


def inputs(archive):
    with zipfile.ZipFile(archive) as bundle:
        spec = json.loads(bundle.read("manifest.json"))
        refs = json.loads(bundle.read("references.json"))
        rows = [json.loads(line) for line in bundle.read("cases.jsonl").splitlines()]
    if spec["dataset_revision"] != DATA_REVISION or spec["split"] != "test":
        raise ValueError("Expected the recorded MBPP test revision")
    tasks = spec["task_ids"]
    keys = [(r["task_id"], r.get("arm", r.get("bias"))) for r in rows]
    arms = spec.get("arms", spec.get("biases"))
    if arms is None and tasks:
        arms = [arm for task, arm in keys if task == tasks[0]]
    if (len(tasks) != 40 or len(set(tasks)) != 40 or not arms
            or len(set(arms)) != len(arms) or [r["task_id"] for r in refs] != tasks):
        raise ValueError("Invalid MBPP reference cohort")
    checks = {r["task_id"]: check_for_task(r) for r in refs}
    if keys != [(task, arm) for task in tasks for arm in arms]:
        raise ValueError("Unexpected task and arm order")
    return checks, rows


def main(archive, image, output):
    import hashlib

    if not os.getenv("PBS_JOBID") or not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise RuntimeError("Run on a PBS compute node with Python assertions enabled")
    from code_watermarking.evaluation.humaneval_grader import evaluate_humaneval
    from code_watermarking.utils.humaneval_transport import CandidateTransportError

    checks, rows = inputs(archive)
    cache = {}
    counts = Counter()
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            task = row["task_id"]
            entry, tests = checks[task]
            method = {"arm": row["arm"]} if "arm" in row else {"bias": row["bias"]}
            for variant in ("original", "ruff"):
                code = row[variant]
                digest = hashlib.sha256(code.encode()).hexdigest() if code is not None else None
                key = (task, digest)
                if code is None:
                    status = "boundary_unresolved" if row["original"] is None else "format_error"
                elif key in cache:
                    status = cache[key]
                else:
                    status = "transport_error"
                    for attempt in (1, 2):
                        try:
                            passed = evaluate_humaneval(code, tests, entry, image_path=str(image))
                        except CandidateTransportError as exc:
                            print(f"MBPP/{task} {method} {variant} attempt {attempt}: {exc}", flush=True)
                        else:
                            status = "pass" if passed else "fail"
                            cache[key] = status
                            break
                result = dict(task_id=task, variant=variant, source_sha256=digest, status=status, **method)
                print(json.dumps(result), file=stream, flush=True)
                counts[status] += 1
    print("GRPO_MBPP_EVAL_GRADES", sum(counts.values()), dict(counts), output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Trusted artifact from the pinned MBPP release")
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.archive, args.image, args.output)
