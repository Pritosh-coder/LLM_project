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
# 1. Existing experiment paths
# ============================================================

work = Path("/kaggle/working")
repo = work / "LLM_project-main"

original_run = work / "adaptive_grpo_rescue_training"
ablation_run = work / "adaptive_grpo_reward_ablation"

config_path = work / "final_rescue_training.yaml"

pipeline_path = (
    repo / "src/code_watermarking/final_run/pipeline.py"
)

archive = Path(
    "/kaggle/input/notebooks/uthithnaraayanan/"
    "notebookf71f7cba1b/watermark_run/"
    "watermark_checkpoints.zip"
)

feasibility_dir = Path(
    "/kaggle/input/datasets/uthithnaraayanan/phase3-results"
)

selected = original_run / "checkpoints/selected/state.pt"
pilot = original_run / "checkpoints/pilot/latest/state.pt"

for path in [
    config_path, pipeline_path, selected,
    pilot, archive, feasibility_dir
]:
    assert path.exists(), f"Missing: {path}"

assert os.environ.get("WM_GRADER_BACKEND") == "wasi"
assert os.environ.get("WM_WASI_RUNTIME")

assert shutil.disk_usage(work).free > 6 * 1024**3, (
    "Insufficient disk space"
)

assert not ablation_run.exists(), (
    "Ablation directory already exists. "
    "Inspect previous results before rerunning."
)

# ============================================================
# 2. Verify completed experiment
# ============================================================

selection = json.loads(
    (original_run / "training/final_checkpoint_selection.json")
    .read_text()
)

assert selection["optimizer_updates"] == 12

original_status = json.loads(
    (original_run / "stage_status.json").read_text()
)

assert original_status["stages"]["pilot"]["continuation_allowed"]
assert original_status["stages"]["main"]["status"] == "complete"
assert original_status["stages"]["benchmark"]["status"] == "complete"

selected_sha = hashlib.sha256(
    selected.read_bytes()
).hexdigest()

pilot_sha = hashlib.sha256(
    pilot.read_bytes()
).hexdigest()

print("Original experiment verified")
print("Selected policy:", selection["source_policy_sha256"])
print("Pilot checkpoint SHA256:", pilot_sha)

# ============================================================
# 3. Isolate the ablation experiment
# ============================================================

ablation_run.mkdir()

shutil.copytree(
    original_run / "checkpoints",
    ablation_run / "checkpoints"
)

shutil.copytree(
    original_run / "training",
    ablation_run / "training"
)

shutil.copy2(
    original_run / "run_fingerprint.json",
    ablation_run / "run_fingerprint.json"
)

# Retain training status but do not import benchmark records.

status = json.loads(json.dumps(original_status))

for stage in [
    "preflight", "ablations", "calibration",
    "benchmark", "report"
]:
    status["stages"][stage] = {"status": "pending"}

status["throughput_seconds_per_unit"] = {}

(ablation_run / "stage_status.json").write_text(
    json.dumps(status, indent=2)
)

assert not list(
    (ablation_run / "benchmark/records").glob("*.json")
)

cohorts = json.loads(
    (ablation_run / "training/cohorts.json").read_text()
)

assert len(cohorts["ablation"]) == 10

assert not (
    set(cohorts["ablation"]) &
    set(cohorts["main"] + cohorts["pilot"] + cohorts["selection"])
)

print("Ablation tasks:", cohorts["ablation"])

# ============================================================
# 4. Operational budget override
# ============================================================

original_source = pipeline_path.read_text()

anchor = "    minutes=dict(cfg['stage_minutes'])"

replacement = anchor + """
    if stage=='ablations':
        minutes.update({
            'preflight': 10,
            'pilot': 0,
            'main': 0,
            'ablations': 65,
            'calibration': 0,
            'benchmark': 0,
            'report': 0
        })
"""

assert original_source.count(anchor) == 1

patched = original_source.replace(
    anchor, replacement
)

# Prevent silently dropping a reward variant or reducing tasks.

anchor = (
    "                if n<cfg['ablations']['tasks']:"
)

replacement = (
    "                if n<cfg['ablations']['tasks']:\n"
    "                    raise RuntimeError("
    "'Insufficient budget for all matched ablation variants')\n"
    "                if n<cfg['ablations']['tasks']:"
)

assert patched.count(anchor) == 1

patched = patched.replace(anchor, replacement)

compile(patched, str(pipeline_path), "exec")

print("Ablation pipeline syntax check passed")
print("Scientific configuration unchanged")

# ============================================================
# 5. Launch only the ablation stage
# ============================================================

command = [
    sys.executable, "-u",
    str(repo / "scripts/run_final_experiments.py"),

    "--config", str(config_path),
    "--archive", str(archive),
    "--feasibility-dir", str(feasibility_dir),

    "--output", str(ablation_run),

    "--stage", "ablations",
    "--resume",
    "--hours", "1.25"
]

print("\nSTARTING MATCHED-BUDGET ABLATION")
print(" ".join(command), flush=True)

start = time.monotonic()

pipeline_path.write_text(patched)

try:

    proc = subprocess.Popen(
        command,
        cwd=repo,
        env=os.environ.copy()
    )

    while proc.poll() is None:

        elapsed = (time.monotonic() - start) / 60

        print(
            f"\n[HEARTBEAT] Ablation elapsed: "
            f"{elapsed:.1f} minutes",
            flush=True
        )

        subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,"
            "memory.used,memory.total",
            "--format=csv,noheader"
        ])

        status_file = ablation_run / "stage_status.json"

        if status_file.exists():

            current = json.loads(
                status_file.read_text()
            )

            print(
                "Ablation progress:",
                current["stages"].get("ablations", {}),
                flush=True
            )

        for variant in [
            "correctness", "detection", "full"
        ]:

            rollout_dir = (
                ablation_run /
                f"training/rollouts/ablation_{variant}"
            )

            records = list(
                rollout_dir.rglob("*.npz")
            )

            checkpoint_dir = (
                ablation_run /
                f"checkpoints/ablation_{variant}"
            )

            print(
                variant,
                "| rollout files:", len(records),
                "| latest checkpoint:",
                (checkpoint_dir / "latest/state.pt").exists(),
                "| best checkpoint:",
                (checkpoint_dir / "best/state.pt").exists(),
                flush=True
            )

        try:
            proc.wait(timeout=30)

        except subprocess.TimeoutExpired:
            pass

    print("\nLauncher exit code:", proc.returncode)

finally:

    pipeline_path.write_text(original_source)

# ============================================================
# 6. Verify original experiment is untouched
# ============================================================

assert hashlib.sha256(
    selected.read_bytes()
).hexdigest() == selected_sha

assert hashlib.sha256(
    pilot.read_bytes()
).hexdigest() == pilot_sha

print("\nORIGINAL CHECKPOINTS UNCHANGED")

# ============================================================
# 7. Inspect and preserve ablation results
# ============================================================

ablation_status = ablation_run / "ablations/status.json"

if ablation_status.exists():

    results = json.loads(
        ablation_status.read_text()
    )

    print("\nABLATION RESULTS")
    print(json.dumps(results, indent=2))

else:

    results = {}
    print("Ablation summary missing")

for name in [
    "final_results.zip",
    "final_checkpoints.zip"
]:

    src = ablation_run / name

    if src.exists():

        dst = work / f"ablation_{name}"

        shutil.copy2(src, dst)

        with zipfile.ZipFile(dst) as z:

            assert z.testzip() is None

            manifest = json.loads(
                z.read("export_manifest.json")
            )

            for member, meta in manifest.items():

                raw = z.read(member)

                assert len(raw) == meta["bytes"]

                assert hashlib.sha256(
                    raw
                ).hexdigest() == meta["sha256"]

        print("Verified export:", dst)

print(
    "\nTotal ablation minutes:",
    round((time.monotonic() - start) / 60, 2)
)

assert proc.returncode == 0, (
    "Ablation launcher failed. Inspect preserved logs."
)

assert set(results) == {
    "correctness", "detection", "full"
}, "Incomplete reward variants"

assert all(
    item["status"] == "complete"
    for item in results.values()
), "Some variants did not complete"

assert all(
    item["rollouts"] == 80
    for item in results.values()
), "Unmatched rollout budgets"

assert len({
    item["initial_policy_sha256"]
    for item in results.values()
}) == 1, "Different initialization"

assert len({
    item["optimizer_updates"]
    for item in results.values()
}) == 1, "Unmatched optimizer updates"

print("\nMATCHED-BUDGET ABLATION TRAINING COMPLETE")
