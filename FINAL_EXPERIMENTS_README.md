# Final adaptive SWEET experiment pipeline

## Failed-run recovery (2026-11-29)

The Kaggle run stopped during parallel benchmark collection with
`WorkerFailure: Unexpected or duplicate worker result`. The previous queue
protocol matched only `job_id`; it did not carry a dispatch request ID or a
worker instance ID. Thus a late or duplicate response could be accepted as
current work or raise this exception. The traceback does not identify the
specific offending response. The failed-run `final_results.zip` and
`final_checkpoints.zip` are not available in the local project or Downloads,
so actual pilot/main update counts and the precise reason for the early
benchmark transition remain unverified.

The corrected protocol uses unique request and dispatch IDs, worker instance
IDs, typed control acknowledgements, and policy hashes. It records safely
identified stale messages, rejects unknown responses, and restarts with a
fresh single-GPU queue after a bounded failure. A CPU spawned-worker test
reproduces the prior cross-dispatch error. Worker model loading now belongs
to setup rather than consuming the 25-minute pilot allocation. Pilot status
records safeguard measurements. Runtime caps are per Kaggle session;
scientific checkpoint identity is independent of the chosen hour cap.
Legacy 7.5-hour checkpoints are accepted only after matching the original
configuration, model, feasibility archive, and exact legacy fingerprint.

Use the [three-cell recovery notebook](KAGGLE_RECOVERY.md). Restore the two
failed-run ZIPs together with `scripts/restore_final_run.py`; it verifies each
member hash and refuses conflicting files. Inspect `stage_status.json`
before deciding whether to resume. Once held-out benchmark records exist,
the same run cannot resume training; it can finish benchmarking its frozen
selected policy. If the pilot was rejected by a genuine safeguard, do not
override it. A fresh training run needs a new run directory and must not use
the failed run's held-out outcomes for tuning.

The manual real-GPU gate is:

```sh
python -u scripts/gpu_worker_preflight.py --config configs/final_8h.yaml \
  --archive "$CHECKPOINT_SOURCE" --feasibility-dir "$PHASE3_RESULTS" \
  --output /kaggle/working/gpu_worker_preflight --gpus dual
```

Use `--gpus single` for one GPU. This gate uses a development task, caps
generation at 96 tokens, checks a full eight-candidate group, policy
synchronization, repeated benchmark dispatches, fallback, WASI and exports.
It does not establish full 384-token Kaggle throughput or final research
results. Run it manually before the final command. For a current session
with 7.5, 7, or 6 internal hours available, pass `--hours 7.5`,
`--hours 7`, or `--hours 6`. Use `--single-gpu` on the final launcher
when reliability takes priority. Pass `--preelapsed-seconds` only for time
already spent in the **current** Kaggle session.

Local validation of this recovery source passed 163 CPU tests, Python syntax
compilation, the real archive dry run (540 Phase 3 records), and the
seven-stage synthetic smoke (18 records). The real two-GPU path still needs
the manual Kaggle preflight above.

The verified Phase 3 feasibility archive contains 540/540 records from 30 distinct MBPP validation tasks and two matched seeds. All four predefined feasibility checks passed. Twenty-nine of 30 repeated-task groups had watermark-related reward variation; mean within-task reward variance was 0.096799. On that development cohort, fixed SWEET bias 2 had adjusted AUROC 0.8585 and functional correctness 0.4333. These are exploratory results, not a claim that adaptive SWEET wins.

`scripts/run_final_experiments.py` runs one budgeted Kaggle session. It verifies the original checkpoints and Phase 3 results, loads the pinned frozen model, probes the isolated WASI grader, trains a 20-task/eight-rollout pilot, applies continuation safeguards, trains up to 100 tasks × two rounds × eight rollouts, runs matched ablations, calibrates from independent controls if supplied, benchmarks a seeded MBPP test prefix, then writes statistics, figures and two ZIP exports. It preserves CodeTracer checkpoints and never retrains SFT or the base model.

The eight-hour configuration has a 7.5-hour internal cap and a 30-minute hard safety margin. Setup, pilot, main training, matched ablations, benchmark, and export are initially allocated 15, 25, 210, 50, 120, and 30 minutes. Independent calibration receives up to 30 minutes only when valid disjoint manifests exist; the global scheduler then reduces earlier work to preserve evaluation and export. The notebook passes setup time into the budget. Training batches cannot consume the protected evaluation reserve. Measured throughput updates future estimates. Partial stages resume from saved batches or generation records.

Two persistent spawned workers each load one frozen OpenCoder replica on a separate T4. The CPU policy optimizer sends a hashed snapshot to both workers before each batch; eight candidates are split four per GPU and reassembled before GRPO normalization. The pilot includes a four-generation-per-arm one-versus-two-GPU probe after warmup. The run records per-GPU throughput and memory and keeps one GPU if the second fails or the measured speedup is below 1.10×. Real Kaggle speedup is unverified.

## Local CPU validation (PowerShell)

```powershell
$checkpointArchive = Join-Path $HOME 'Downloads\watermark_checkpoints.zip'
$phase3Results = Join-Path $HOME 'Downloads\phase3_results.zip'
python -m pytest -q
python -m compileall -q scripts src/code_watermarking/final_run src/code_watermarking/phase3 tests
python scripts/run_final_experiments.py --config configs/final_8h.yaml --archive $checkpointArchive --feasibility-dir $phase3Results --hours 7.5 --output outputs/final_dry_run_8h --dry-run
python scripts/run_final_experiments.py --config configs/final_8h.yaml --output outputs/final_synthetic_smoke_8h --smoke-test
python scripts/package_final_pipeline.py
```

## Kaggle notebook: three cells

Attach the **existing original training notebook output** `notebookf71f7cba1b`, the complete `LLM_project-main.zip` source archive (or the older base source plus Phase 2/3/final implementation overlays), and Phase 3 feasibility results. This reuses the original 2.641 GB checkpoint output; there is no need to upload that archive again. Optionally attach independent `calibration.jsonl` and `fpr_validation.jsonl` with at least 300 distinct non-test prompts each. Each JSONL row needs `source_id`, `source_dataset`, `source_revision`, `split`, `text`, and `entry`; no reference code or tests. The pipeline rejects overlap with MBPP train, validation, and test prompts. Without both manifests, calibration is skipped and 1% FPR is not claimed.

### Cell 1 — assemble source and inputs

```python
from pathlib import Path
from zipfile import ZipFile
import os, shutil, time
session_started = time.monotonic()
inputs, working = Path('/kaggle/input'), Path('/kaggle/working')
full_zip = next(inputs.rglob('LLM_project-main.zip'), None)
base_zip = next(inputs.rglob('LLM_project_Kaggle.zip'), None)
if full_zip:
    with ZipFile(full_zip) as z: z.extractall(working)
    repo = working/'LLM_project-main'
    full_source = True
elif base_zip:
    with ZipFile(base_zip) as z: z.extractall(working)
    repo = next(p.parents[1] for p in working.rglob('grpo_mbpp_rollouts.py') if p.parent.name == 'scripts')
    full_source = False
else:
    base = next(p for p in inputs.rglob('LLM_project-main') if (p/'src').is_dir())
    repo = working/'LLM_project-main'
    shutil.copytree(base, repo, dirs_exist_ok=True)
    full_source = (base/'configs/final_8h.yaml').is_file()
def overlay(zip_name, marker):
    archive = next(inputs.rglob(zip_name), None)
    if archive:
        with ZipFile(archive) as z: z.extractall(repo)
    else:
        root = next(p.parent for p in inputs.rglob(marker))
        shutil.copytree(root, repo, dirs_exist_ok=True)
if not full_source:
    for name, marker in [('phase2_implementation.zip','PHASE2_README.md'),
                         ('phase3_implementation.zip','PHASE3_README.md'),
                         ('final_implementation.zip','FINAL_EXPERIMENTS_README.md')]:
        overlay(name, marker)
checkpoint_zip = next(inputs.rglob('watermark_checkpoints.zip'), None)
checkpoint_source = checkpoint_zip or next(p.parent for p in inputs.rglob('checkpoint_manifest.json'))
feasibility_zip = next(inputs.rglob('phase3_results.zip'), None)
feasibility_source = feasibility_zip or next(p.parent for p in inputs.rglob('feasibility_summary.json'))
previous_dir = next((p.parent for p in inputs.rglob('run_fingerprint.json')
                     if (p.parent/'stage_status.json').exists()), None)
run_dir = working/'final_experiments'
if previous_dir:
    shutil.copytree(previous_dir, run_dir, dirs_exist_ok=True)
else:
    run_dir.mkdir(exist_ok=True)
    for name in ('final_results.zip','final_checkpoints.zip'):
        previous_zip = next(inputs.rglob(name), None)
        if previous_zip:
            with ZipFile(previous_zip) as z: z.extractall(run_dir)
os.environ['PYTHONPATH'] = f"{repo/'src'}:{repo/'scripts'}"
os.environ['WM_GRADER_BACKEND'] = 'wasi'
os.environ['WM_WASI_RUNTIME'] = str(working/'wm_wasi_runtime')
%cd {repo}
print('Original checkpoints:', checkpoint_source)
print('Verified feasibility input:', feasibility_source)
```

### Cell 2 — dependencies and preflight checks

```python
%pip install -q wasmtime==51.0.0 ruff==0.11.13 black==25.1.0 matplotlib pandas
import torch, subprocess, sys
assert torch.cuda.is_available(), 'Enable a Kaggle GPU accelerator'
print([(i, torch.cuda.get_device_name(i), torch.cuda.mem_get_info(i)[0])
       for i in range(torch.cuda.device_count())])
subprocess.run([sys.executable,'scripts/probe_wasi_grader.py'],check=True)
subprocess.run([sys.executable,'scripts/run_final_experiments.py',
    '--config','configs/final_8h.yaml','--archive',str(checkpoint_source),
    '--feasibility-dir',str(feasibility_source),'--hours','7.5',
    '--output',str(working/'final_preflight_dry'),'--dry-run'],check=True)
```

### Cell 3 — complete budgeted pipeline and export

```python
calibration_jsonl = next(inputs.rglob('calibration.jsonl'), None)
fpr_jsonl = next(inputs.rglob('fpr_validation.jsonl'), None)
command = [sys.executable,'scripts/run_final_experiments.py',
    '--config','configs/final_8h.yaml','--archive',str(checkpoint_source),
    '--feasibility-dir',str(feasibility_source),'--hours','7.5',
    '--output',str(run_dir),'--resume',
    '--preelapsed-seconds',str(time.monotonic()-session_started)]
if calibration_jsonl and fpr_jsonl:
    command += ['--calibration',str(calibration_jsonl),
                '--fpr-validation',str(fpr_jsonl)]
print('Independent calibration:', bool(calibration_jsonl and fpr_jsonl))
completed = subprocess.run(command)
print('Pipeline exit code:', completed.returncode)
print('Results ZIP:', run_dir/'final_results.zip')
print('Policy checkpoints ZIP:', run_dir/'final_checkpoints.zip')
if completed.returncode: raise RuntimeError('Pipeline stopped; saved partial artifacts are available for resume')
```

Use Kaggle **Save & Run All**. Save `final_results.zip` and `final_checkpoints.zip` as notebook outputs. If the run is partial, attach those outputs or the prior output directory to the next session and rerun with `--resume`. The results ZIP contains generated-code records, CSV tables, PNG/PDF figures, stage status and `FINAL_RESULTS.md`. The checkpoint ZIP contains only adaptive policy states and provenance; frozen OpenCoder and historical CodeTracer weights stay in the original input.

`stage_status.json` records completed, partial, failed and skipped stages. The report explicitly marks provisional calibration, missing transformation verdicts, incomplete stages and paired intervals that do not support a superiority claim. Real Kaggle compatibility and timing remain unverified until this notebook is executed.
