"""HPC functional scoring for either MBPP training batch."""

import hashlib
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

from mbpp_reward_adapter_smoke import check_for_task


MANIFEST_SHA = "b2b01a58755bb1e9c71d3ed15d593a731bb694b061c9b74cb5732319e982a457"
TASK_IDS = [613, 616, 617, 645, 648, 653, 658, 672, 712, 715]


def inputs(pilot, rollouts):
    with zipfile.ZipFile(pilot) as bundle:
        raw = bundle.read("manifest.json")
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Pinned MBPP manifest mismatch")
    tests = {t["task_id"]: check_for_task(t) for t in json.loads(raw)["tasks"] if t["task_id"] in TASK_IDS}
    with zipfile.ZipFile(rollouts) as bundle:
        manifest = bundle.read("manifest.json")
        spec = json.loads(manifest)
        group_size = spec["group_size"]
        if (spec["tasks"], spec["split"]) != (TASK_IDS, "train") or group_size not in (4, 8):
            raise ValueError("Unexpected rollout group configuration")
        rows = [json.loads(line) for line in bundle.read("cases.jsonl").splitlines()]
    if [(r["task_id"], r["rollout"]) for r in rows] != [
        (t, k) for t in TASK_IDS for k in range(group_size)
    ]:
        raise ValueError("Missing, reordered or repeated rollouts")
    return tests, rows, hashlib.sha256(manifest).hexdigest()


def main(pilot, rollouts, image, output):
    if not os.getenv("PBS_JOBID") or not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise RuntimeError("Use a PBS compute allocation with Python assertions enabled.")
    from code_watermarking.evaluation.humaneval_grader import evaluate_humaneval
    from code_watermarking.utils.humaneval_transport import CandidateTransportError

    tests, rows, run_id = inputs(pilot, rollouts)
    group_size = len(rows) // len(tests)
    counts = Counter()
    with Path(output).open("x", encoding="utf-8") as f:
        for row in rows:
            task, k = row["task_id"], row["rollout"]
            entry, checks = tests[task]
            prior = {}
            for variant in ("original", "ruff"):
                code = row[variant]
                digest = hashlib.sha256(code.encode()).hexdigest() if code is not None else None
                error = ""
                if code is None:
                    status = "boundary_unresolved" if row["original"] is None else "format_error"
                elif code in prior:
                    status = prior[code]
                else:
                    try:
                        passed = evaluate_humaneval(code, checks, entry, image_path=image)
                        status = "pass" if passed else "fail"
                    except CandidateTransportError as exc:
                        status, error = "transport_error", str(exc)
                    if status in ("pass", "fail"):
                        prior[code] = status
                result = dict(run_id=run_id, task_id=task, rollout=k, variant=variant,
                              source_sha256=digest, status=status, error=error)
                print(json.dumps(result), file=f, flush=True)
                counts[status] += 1
            if k == group_size - 1:
                print(f"MBPP/{task} graded", flush=True)
    print("GRPO_MBPP_GRADES", sum(counts.values()), dict(counts), output)


if __name__ == "__main__":
    main(*sys.argv[1:])
