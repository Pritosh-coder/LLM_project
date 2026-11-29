# Phase 2 execution

The original 40-task test and 30-control calibration results are preliminary. The historical best GRPO state is cursor 1; latest is cursor 38. The diagnostic launcher evaluates both explicitly on MBPP validation prompts. It does not train or read MBPP test. Legacy generation keeps the 256-token historical protocol; chat generation uses the pinned OpenCoder tokenizer's chat template and a 384-token cap. Their results remain separate.

The chat template must contain `<|im_start|>` and `<|im_end|>`, end the prompt with the assistant prefix, and declare `<|im_end|>` as EOS. The code checks these at runtime. A closed valid Python fence is the extra chat stopping boundary. Unclosed syntactically valid prefixes do not trigger it. The archived tokenizer implementation hash is checked before inference. Detection uses standalone retokenized extracted source and reports whether its token IDs occur contiguously in the generated stream; the prompt is not available to attribution.

## Local lightweight checks (PowerShell)

```powershell
$checkpointArchive = Join-Path $HOME 'Downloads\watermark_checkpoints.zip'
python scripts/audit_checkpoints.py --archive $checkpointArchive
python scripts/analyze_reward_density.py --archive $checkpointArchive
python scripts/run_phase2.py --config configs/phase2_diagnostics.yaml --archive $checkpointArchive --dry-run
python -m pytest -q
```

## Kaggle notebook cells

Attach private datasets containing `LLM_project_Kaggle.zip`, `phase2_implementation.zip`, and the original `watermark_checkpoints.zip`. Enable a GPU and Internet for the pinned OpenCoder and WASI runtime if they are absent from cache. The following cells extract the source and overlay only the implementation files:

```python
from pathlib import Path
from zipfile import ZipFile
source_zip = next(Path('/kaggle/input').rglob('LLM_project_Kaggle.zip'))
patch_zip = next(Path('/kaggle/input').rglob('phase2_implementation.zip'))
checkpoint_zip = next(Path('/kaggle/input').rglob('watermark_checkpoints.zip'))
with ZipFile(source_zip) as z:
    z.extractall('/kaggle/working')
repo = Path('/kaggle/working/LLM_project-main')
with ZipFile(patch_zip) as z:
    z.extractall(repo)
%cd /kaggle/working/LLM_project-main
```

```python
%pip install -q wasmtime==51.0.0 ruff==0.11.13 black==25.1.0
!python -m pytest -q
!python scripts/probe_wasi_grader.py
```

```python
!python scripts/run_phase2.py --config configs/phase2_diagnostics.yaml --archive "{checkpoint_zip}" --resume
!python scripts/export_phase2_results.py --output-dir /kaggle/working/phase2_diagnostics
```

Use Kaggle **Save & Run All** and keep `/kaggle/working/phase2_diagnostics/phase2_results.zip` as a notebook output. The launcher writes per-record JSON atomically and resumes by checking the checkpoint hash, token cap, and seed. The default budget is 165 minutes; `status.json` identifies partial runs. Inspect `aggregate.json`, `policy_action_probe.json`, `reward_candidate_diagnostics.json`, `detector_sensitivity.json`, and `grader_provenance.json`. Run `python scripts/diagnose_generation.py --output-dir /kaggle/working/phase2_diagnostics` for a compact stopping summary.

The default calibration is the 30 remaining MBPP validation prompts and remains underpowered for 1% FPR. For stronger calibration, supply a JSONL manifest of at least 300 distinct non-test prompts with `source_id`, `source_dataset`, `split`, `text`, and `entry` in every row. Run in a new output directory with `--calibration-manifest /kaggle/input/.../calibration.jsonl --output /kaggle/working/phase2_calibrated`. Repeated generations of one prompt do not increase the independent prompt count. Detector threshold sweeps rescore cached generated code; changing the generator's entropy threshold requires new generations.

## After inspecting diagnostics

Pick one reward mode from `configs/reward_ablation.yaml`. Each invocation creates its own zero-initialized strength policy and optimizer, reuses the verified SFT state, and preserves best and latest checkpoints separately. Do not launch this before selecting a mode from development evidence. For example:

```python
!python scripts/run_reward_ablations.py --ablation dense_detection --protocol legacy --archive "{checkpoint_zip}" --resume
```

Use Save & Run All with an 11.5-hour internal budget; export the selected run's `watermark_checkpoints.zip` and intermediate JSON/NPZ artifacts from `/kaggle/working/phase2_training/<protocol>/<ablation>/`. Choose `--protocol chat` only if diagnostics support it. The context and joint policy classes are experimental only. Joint gating is not wired into the GRPO optimizer, so it must not be selected for training yet.

Final evaluation requires a manually frozen JSON containing `protocol`, the selected `policy_fingerprint`, `selected_policy_state`, `selected_policy_sha256`, `thresholds` for CodeTracer/Green-Red/SWEET, `independent_calibration_prompts` at least 300, `test_split_used: false`, and the selected `detector_config` (`switch_threshold`, `min_positions`, `entropy_threshold`). The final runner rescans extracted source under that frozen CodeTracer configuration and supports full MBPP test with four attacks. Legacy-protocol HumanEval/HumanEvalPack transfer remains detector-only; disable those transfer tasks in `configs/final_benchmark.yaml` for a chat-protocol final run:

```python
!python scripts/run_final_benchmark.py --freeze /kaggle/input/frozen-phase2/frozen_selection.json --archive "{checkpoint_zip}" --resume
!python scripts/summarize_final_benchmark.py --output-dir /kaggle/working/phase2_final
```

Missing or unsupported grading verdicts remain missing. HumanEvalPack Java/JavaScript functional grading is not integrated. Do not report cross-language pass@1 until isolated graders are added.
