# Phase 3: adaptive SWEET feasibility and gated pilot

Phase 3 preserves CodeTracer and its original checkpoints. The feasibility run uses 30 distinct MBPP validation problems, two seeds, nine matched arms and the four existing transformations. It performs no training and never loads MBPP test. All detector scores are computed from extracted source only. `continuous_adjusted_evidence` is exploratory; its variance normalization does not establish a standard normal null distribution. Review `feasibility_summary.json`, `status.json`, `grader_provenance.json` and records before starting the pilot.

The pilot is an independent zero-initialized SWEET strength policy trained on 20 MBPP train problems with eight rollouts each. It uses a separate MBPP validation selection cohort, independent best/latest atomic checkpoints, and refuses to start unless the completed feasibility run passes its predefined exploratory screen. That screen is a minimum, not a substitute for reviewing confidence intervals, functional grading and reward variance. No pilot or full training is selected by this document.

## Local CPU checks (PowerShell)

```powershell
$checkpointArchive = Join-Path $HOME 'Downloads\watermark_checkpoints.zip'
$phase2Results = Join-Path $HOME 'Downloads\phase2_results.zip'
python scripts/audit_phase2_results.py --archive $phase2Results
python scripts/audit_codetracer_mechanism.py --archive $phase2Results
python scripts/run_phase3_feasibility.py --dry-run --archive $checkpointArchive
python -m pytest -q
python scripts/package_phase3.py
```

## Kaggle setup and feasibility

Attach private Kaggle datasets containing `LLM_project_Kaggle.zip`, the prior `phase2_implementation.zip`, `phase3_implementation.zip`, and the **original** `watermark_checkpoints.zip`. Enable a GPU. Existing cached model weights are reused; the pinned OpenCoder model is downloaded only if absent. Overlay Phase 2 before Phase 3 so the WASI patch and chat protocol are present.

```python
from pathlib import Path
from zipfile import ZipFile
source_zip = next(Path('/kaggle/input').rglob('LLM_project_Kaggle.zip'))
phase2_zip = next(Path('/kaggle/input').rglob('phase2_implementation.zip'))
phase3_zip = next(Path('/kaggle/input').rglob('phase3_implementation.zip'))
checkpoint_zip = next(Path('/kaggle/input').rglob('watermark_checkpoints.zip'))
with ZipFile(source_zip) as z: z.extractall('/kaggle/working')
repo = Path('/kaggle/working/LLM_project-main')
for patch in (phase2_zip, phase3_zip):
    with ZipFile(patch) as z: z.extractall(repo)
%cd /kaggle/working/LLM_project-main
```

```python
%pip install -q wasmtime==51.0.0 ruff==0.11.13 black==25.1.0
!python -m pytest -q
!python scripts/probe_wasi_grader.py
```

```python
!python scripts/run_phase3_feasibility.py --config configs/phase3_feasibility.yaml --archive "{checkpoint_zip}" --resume
!python scripts/export_phase3_results.py --output-dir /kaggle/working/phase3_feasibility
```

Use **Save & Run All**. Keep `/kaggle/working/phase3_feasibility/phase3_results.zip` as a notebook output. If `status.json` says `partial`, reattach the prior output and resume with its contents restored to the same working directory. The default runtime budget is 180 minutes. The runner writes each generation atomically.

## Pilot, only after feasibility review

Attach the saved feasibility results ZIP as a separate Kaggle input alongside the original checkpoint ZIP and implementation ZIPs. Recreate the source overlay above. The pilot launcher reads the saved feasibility summary and refuses an incomplete or failed screen.

```python
feasibility_zip = next(Path('/kaggle/input').rglob('phase3_results.zip'))
feasibility_dir = Path('/kaggle/working/phase3_feasibility_review')
feasibility_dir.mkdir(parents=True, exist_ok=True)
with ZipFile(feasibility_zip) as z: z.extractall(feasibility_dir)
!python scripts/train_sweet_pilot.py --config configs/phase3_pilot.yaml --archive "{checkpoint_zip}" --feasibility-dir "{feasibility_dir}" --resume
!python scripts/export_phase3_results.py --output-dir /kaggle/working/phase3_sweet_pilot
```

The pilot budget is 150 minutes. Export `phase3_results.zip` from `/kaggle/working/phase3_sweet_pilot/` and `phase3_pilot_checkpoints.zip` from its `checkpoints/` subdirectory; the latter contains independently hashed best/latest checkpoints. Reattach those artifacts and restore the full run directory before resuming a partial pilot. The original checkpoint ZIP is never modified.

## Independent calibration, after choosing a detector from development data

Supply two external JSONL files, each with at least 300 distinct **non-test** prompts. Every row needs `source_id`, `source_dataset`, `source_revision`, `split`, `text`, and `entry`; exclude reference code and tests. The two cohorts must not overlap each other or the MBPP train/validation manifest, which includes reward-tuning and policy-selection prompts. One generation per prompt is used for the 1% FPR estimate. This is a separate optional GPU run and should follow detector selection.

```python
calibration_jsonl = Path('/kaggle/input/independent-prompts/calibration.jsonl')
fpr_jsonl = Path('/kaggle/input/independent-prompts/fpr_validation.jsonl')
dataset_manifest = Path('/kaggle/working/phase3_feasibility/manifests/dataset.json')
!python scripts/prepare_phase3_cohorts.py --calibration "{calibration_jsonl}" --fpr-validation "{fpr_jsonl}" --exclude-dataset-manifest "{dataset_manifest}"
!python scripts/run_phase3_calibration.py --config configs/phase3_calibration.yaml --archive "{checkpoint_zip}" --calibration "{calibration_jsonl}" --fpr-validation "{fpr_jsonl}" --exclude-dataset-manifest "{dataset_manifest}" --resume
!python scripts/export_phase3_results.py --output-dir /kaggle/working/phase3_calibration
```

The calibration run reports empirical held-out FPR and TPR with Wilson 95% intervals for fixed SWEET biases 2 and 4. No final MBPP test prompts are used. A 300-prompt cohort can still yield a wide interval around a 1% FPR; report the interval with the point estimate. Functional pass@1 is unavailable for these external prompts because no trusted tests are supplied.
