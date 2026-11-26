"""Join source-verified HPC grades to MBPP detection scores and report paired metrics."""

import argparse
import hashlib
import json
import statistics
import zipfile
from pathlib import Path


VARIANTS = ("original", "ruff")
DECIDED = {"pass", "fail"}


def method(row):
    return str(row["arm"] if "arm" in row else row["bias"])


def average(values):
    return {"pairs": len(values), "mean": statistics.mean(values) if values else None}


def summarize(archive, grades):
    with zipfile.ZipFile(archive) as bundle:
        rows = [json.loads(line) for line in bundle.read("cases.jsonl").splitlines()]
    cohort = {(r["task_id"], method(r)): r for r in rows}
    if len(cohort) != len(rows):
        raise ValueError("Duplicate candidate record")
    verdicts, retries, sources = {}, {}, {}
    for line in grades.read_bytes().splitlines():
        value = json.loads(line)
        task, arm, variant = value["task_id"], method(value), value["variant"]
        key = task, arm, variant
        if variant not in VARIANTS or key in verdicts:
            raise ValueError(f"Unexpected verdict key: {key}")
        code = cohort[task, arm][variant]
        digest = hashlib.sha256(code.encode()).hexdigest() if code is not None else None
        if digest != value["source_sha256"]:
            raise ValueError(f"Verdict source mismatch: {key}")
        status = value["status"]
        valid = DECIDED | {"transport_error"} if code is not None else {
            "boundary_unresolved", "format_error",
        }
        if status not in valid:
            raise ValueError(f"Invalid verdict: {key}")
        verdicts[key] = status
        sources[key] = task, digest
        if status in DECIDED:
            known = retries.setdefault(sources[key], status)
            if known != status:
                raise ValueError(f"Conflicting verdict for identical task and source: {key}")
    if set(verdicts) != {(task, arm, variant) for task, arm in cohort for variant in VARIANTS}:
        raise ValueError("Missing verdicts")
    for key, status in verdicts.items():
        if status == "transport_error":
            if sources[key] not in retries:
                raise ValueError(f"Transport failure requires a retest: {key}")
            verdicts[key] = retries[sources[key]]

    arms = list(dict.fromkeys(method(row) for row in rows))
    tasks = {r["task_id"] for r in rows}
    if set(cohort) != {(task, arm) for arm in arms for task in tasks}:
        raise ValueError("Evaluation arms are unmatched")

    def score(task, arm, variant):
        return (cohort[task, arm][variant + "_detection"] or {}).get("z_score")

    def paired(ids, left, right):
        values = []
        for task in sorted(ids):
            before, after = score(task, *left), score(task, *right)
            if before is not None and after is not None:
                values.append(after - before)
        return average(values)

    passes = {arm: {v: {t for t in tasks if verdicts[t, arm, v] == "pass"} for v in VARIANTS}
              for arm in arms}
    retained = {arm: passes[arm]["original"] & passes[arm]["ruff"] for arm in arms}
    base = arms[0]
    return {
        "tasks": len(tasks),
        "reference_arm": base,
        "arms": {
            arm: {
                "original_pass": len(passes[arm]["original"]),
                "ruff_pass": len(passes[arm]["ruff"]),
                "passes_retained": len(retained[arm]),
                "coverage": {v: sum(score(t, arm, v) is not None for t in tasks) for v in VARIANTS},
                "z_change_after_ruff": paired(retained[arm], (arm, "original"), (arm, "ruff")),
                "post_ruff_z_vs_reference": paired(retained[arm] & retained[base],
                                                   (base, "ruff"), (arm, "ruff")),
            } for arm in arms
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("grades", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.archive, args.grades), indent=2, allow_nan=False))
