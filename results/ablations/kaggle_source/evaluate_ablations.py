import os
import sys
import time
import json
import shutil
import hashlib
import zipfile
import subprocess
from pathlib import Path

# ============================================================
# 1. Paths and experiment settings
# ============================================================

work = Path("/kaggle/working")
repo = work / "LLM_project-main"

main_run = work / "adaptive_grpo_rescue_training"
run_dir = work / "adaptive_grpo_reward_ablation"

config_path = work / "final_rescue_training.yaml"
pipeline_path = repo / "src/code_watermarking/final_run/pipeline.py"

archive = Path(
    "/kaggle/input/notebooks/uthithnaraayanan/"
    "notebookf71f7cba1b/watermark_run/"
    "watermark_checkpoints.zip"
)

feasibility_dir = Path(
    "/kaggle/input/datasets/uthithnaraayanan/phase3-results"
)

variants = ["correctness", "detection", "full"]

arms = [
    "unwatermarked",
    "ablation_correctness",
    "ablation_detection",
    "ablation_full"
]

N_TASKS = 40

for path in [
    repo, run_dir, config_path, pipeline_path,
    archive, feasibility_dir
]:
    assert path.exists(), f"Missing: {path}"

assert not list(
    (run_dir / "benchmark/records").glob("*.json")
), "Benchmark records already exist"

# ============================================================
# 2. Verify trained ablation policies
# ============================================================

status = json.loads(
    (run_dir / "ablations/status.json").read_text()
)

assert set(status) == set(variants)

assert all(
    status[v]["status"] == "complete"
    and status[v]["rollouts"] == 80
    for v in variants
)

assert len({
    status[v]["initial_policy_sha256"]
    for v in variants
}) == 1

assert len({
    status[v]["optimizer_updates"]
    for v in variants
}) == 1

expected_hashes = {
    "ablation_correctness":
        "81ec3b225090900d5b7836f09fa4f6bdf88f759ab551f6b3b9301770e60b4e16",

    "ablation_detection":
        "8cb5bf6e04f34ab59750d0055fd9bbb7a7bf3e69dd488215d86f3e698262613b",

    "ablation_full":
        "e300dc3a100ed5ab910ddff25a30d9c6dba7dd37f0f3d73f01d7dfd744ea721a"
}

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

checkpoint_hashes = {}

for variant in variants:

    path = (
        run_dir /
        f"checkpoints/ablation_{variant}/best/state.pt"
    )

    assert path.is_file(), f"Missing: {path}"

    manifest = json.loads(
        path.with_suffix(".sha.json").read_text()
    )

    assert sha256_file(path) == manifest["sha256"]

    selection = json.loads(
        (
            run_dir /
            f"training/ablation_{variant}_selection.json"
        ).read_text()
    )

    chosen = [x for x in selection if x["selected"]]

    assert len(chosen) == 1

    assert (
        chosen[0]["policy_sha256"]
        == expected_hashes[f"ablation_{variant}"]
    )

    checkpoint_hashes[path] = sha256_file(path)

    print("Verified:", variant)

# Protect original main experiment checkpoint.

original_selected = (
    main_run / "checkpoints/selected/state.pt"
)

checkpoint_hashes[original_selected] = sha256_file(
    original_selected
)

print("ALL TRAINED POLICIES VERIFIED")

# ============================================================
# 3. Exclude all previously benchmarked problems
# ============================================================

# Exact task IDs recovered from previous benchmark archive.

previous_100 = [
    499,440,283,115,397,181,204,465,412,242,
    226,187,52,27,418,337,99,228,344,26,
    64,257,335,399,466,430,504,220,263,420,
    56,12,453,491,200,208,28,86,329,372,
    264,265,404,13,494,445,87,159,48,254,
    322,381,29,274,459,273,44,457,205,435,
    162,60,300,380,429,223,334,82,252,485,
    306,269,62,400,213,193,481,72,387,390,
    362,483,473,150,360,61,144,63,314,324,
    346,21,433,426,409,221,490,262,487,477
]

previous_40 = json.loads(
    (main_run / "benchmark/cohort.json").read_text()
)["task_ids"]

assert len(set(previous_100)) == 100
assert len(set(previous_40)) == 40

excluded = sorted(set(previous_100 + previous_40))

assert len(excluded) == 140

print("Excluded previous test problems:", len(excluded))

# ============================================================
# 4. Configure evaluation-only execution
# ============================================================

original_source = pipeline_path.read_text()

anchor = "    minutes=dict(cfg['stage_minutes'])"

replacement = anchor + """
    if mode=='evaluation-only':
        minutes.update({
            'preflight': 8,
            'pilot': 0,
            'main': 0,
            'ablations': 0,
            'calibration': 0,
            'benchmark': 35,
            'report': 5
        })
"""

assert original_source.count(anchor) == 1

patched = original_source.replace(anchor, replacement)

# Select fresh held-out problems.

anchor = (
    "            heldout=data.heldout_rows(grader,cfg,"
    "[*splits['train'],*splits['validation'],"
    "*splits['calibration']])"
)

replacement = f"""
            cohort_cfg=copy.deepcopy(cfg)
            cohort_cfg['benchmark']['max_tasks']=200

            candidates=data.heldout_rows(
                grader,cohort_cfg,
                [*splits['train'],*splits['validation'],
                 *splits['calibration']]
            )

            excluded_ids=set({excluded!r})

            heldout=[
                row for row in candidates
                if row['task_id'] not in excluded_ids
            ][:40]

            assert len(heldout)==40

            assert not (
                set(row['task_id'] for row in heldout)
                & excluded_ids
            )

            print(
                'FRESH ABLATION COHORT:',
                [row['task_id'] for row in heldout],
                flush=True
            )
"""

assert patched.count(anchor) == 1

patched = patched.replace(anchor, replacement)

# Replace automatic arm selection with our four fixed arms.

start_anchor = "            arms=list(benchmark.ESSENTIAL)"
end_anchor = "            benchmark_cohort=out/'benchmark/cohort.json'"

assert patched.count(start_anchor) == 1
assert patched.count(end_anchor) == 1

start_index = patched.index(start_anchor)
end_index = patched.index(end_anchor, start_index)

replacement = f"""
            arms={arms!r}

            assert all(
                name in policies
                for name in arms
                if name!='unwatermarked'
            ), 'Missing trained ablation policy'

            print('BENCHMARK ARMS:', arms, flush=True)

"""

patched = (
    patched[:start_index]
    + replacement
    + patched[end_index:]
)

compile(patched, str(pipeline_path), "exec")

print("Pipeline syntax verified")
print("Scientific configuration unchanged")
print("Training disabled")

# ============================================================
# 5. Execute and monitor benchmark
# ============================================================

command = [
    sys.executable, "-u",
    str(repo / "scripts/run_final_experiments.py"),

    "--config", str(config_path),
    "--archive", str(archive),
    "--feasibility-dir", str(feasibility_dir),

    "--output", str(run_dir),
    "--mode", "evaluation-only",
    "--resume",
    "--hours", "0.8"
]

start = time.monotonic()

pipeline_path.write_text(patched)

proc = None

try:

    proc = subprocess.Popen(
        command,
        cwd=repo,
        env=os.environ.copy()
    )

    while proc.poll() is None:

        elapsed = (time.monotonic() - start) / 60

        records = list(
            (run_dir / "benchmark/records").glob("*.json")
        )

        print(
            f"\n[HEARTBEAT] Elapsed: {elapsed:.1f} min"
            f" | Completed records: {len(records)}/160",
            flush=True
        )

        subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,"
            "memory.used,memory.total",
            "--format=csv,noheader"
        ])

        status_path = run_dir / "stage_status.json"

        if status_path.exists():

            current = json.loads(status_path.read_text())

            print("Stages:", {
                key: value.get("status")
                for key, value in current["stages"].items()
            })

        try:
            proc.wait(timeout=30)

        except subprocess.TimeoutExpired:
            pass

    print("Launcher exit code:", proc.returncode)

finally:

    pipeline_path.write_text(original_source)

# ============================================================
# 6. Verify checkpoints remain unchanged
# ============================================================

for path, expected_sha in checkpoint_hashes.items():

    assert sha256_file(path) == expected_sha, (
        f"Checkpoint changed: {path}"
    )

print("ALL TRAINED CHECKPOINTS UNCHANGED")

# ============================================================
# 7. Export final ablation artifacts
# ============================================================

for name in [
    "final_results.zip",
    "final_checkpoints.zip"
]:

    src = run_dir / name

    if src.exists():

        dst = work / f"ablation_evaluation_{name}"

        shutil.copy2(src, dst)

        with zipfile.ZipFile(dst) as z:

            assert z.testzip() is None

            manifest = json.loads(
                z.read("export_manifest.json")
            )

            for member, meta in manifest.items():

                raw = z.read(member)

                assert len(raw) == meta["bytes"]

                assert (
                    hashlib.sha256(raw).hexdigest()
                    == meta["sha256"]
                )

        print("Verified export:", dst)

# ============================================================
# 8. Verify completed independent benchmark
# ============================================================

records = [
    json.loads(path.read_text())
    for path in
    (run_dir / "benchmark/records").glob("*.json")
]

print("\nTotal benchmark records:", len(records))

for arm in arms:

    rows = [
        r for r in records
        if r["method"] == arm
    ]

    print(arm, ":", len(rows), "programs")

    if arm in expected_hashes:

        assert all(
            r["evaluation_policy_sha256"]
            == expected_hashes[arm]
            for r in rows
        ), f"Unexpected policy: {arm}"

    assert len(rows) == N_TASKS

task_ids = {r["task_id"] for r in records}

assert len(task_ids) == N_TASKS

assert not (task_ids & set(excluded))

assert len(records) == 160

assert {
    (r["task_id"], r["method"]) for r in records
} == {
    (task, arm)
    for task in task_ids
    for arm in arms
}

for task in task_ids:

    assert len({
        r["seed"]
        for r in records
        if r["task_id"] == task
    }) == 1

assert proc.returncode == 0

final_status = json.loads(
    (run_dir / "stage_status.json").read_text()
)

assert final_status["stages"]["benchmark"]["status"] == "complete"

print("\nINDEPENDENT ABLATION BENCHMARK COMPLETE")

print(
    "Total minutes:",
    round((time.monotonic() - start) / 60, 2)
)
