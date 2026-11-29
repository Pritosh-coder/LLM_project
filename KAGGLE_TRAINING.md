# Kaggle overnight training (historical CodeTracer pipeline)

This runbook preserves the original CodeTracer SFT and GRPO reproduction. It uses one GPU by design. For the current dual-GPU adaptive SWEET experiment, use [FINAL_EXPERIMENTS_README.md](FINAL_EXPERIMENTS_README.md) and `configs/final_8h.yaml`; do not rerun historical training unless required for reproduction.

## 1. Upload and launch

1. Create a private Kaggle dataset containing `LLM_project_Kaggle.zip` (the complete updated source repository, not model weights).
2. Create a notebook, attach that dataset, enable Internet and select a GPU accelerator. A single GPU is sufficient for the implementation; it does not distribute training over two T4s.
3. Import `Kaggle_Overnight.ipynb` or run the following cell. Review the pinned custom tokenizer source first; the config explicitly permits that code. The master launcher downloads weights and installs missing dependency versions, then runs the test suite before training.

```python
from pathlib import Path
import zipfile, subprocess, sys
archive = next(Path('/kaggle/input').rglob('LLM_project_Kaggle.zip'))
work = Path('/kaggle/working/llm_project_source')
work.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    z.extractall(work)
repo = work / 'LLM_project-main'
subprocess.run([sys.executable, 'run_kaggle.py', '--config', 'configs/kaggle_overnight.yaml', '--hours', '8', '--resume'], cwd=repo, check=True)
```

The equivalent shell command, from the repository root, is:

```bash
python run_kaggle.py --config configs/kaggle_overnight.yaml --hours 8 --resume
```

The budget includes dependency installation and tests. It is checked between generation, grading, training and evaluation work units; a long blocking operation can overrun its reservation. A hard Kaggle termination can prevent the final ZIP from being generated. Save a notebook version with outputs and retain the checkpoint directory independently. No GPU execution on Kaggle was possible during development of this delivery.

## 2. Functional grading gate — read before launching

The prior HPC worker depends on PBS and Apptainer. Kaggle's surrounding notebook container does not itself isolate generated code from the trainer. The new launcher probes a Bubblewrap (`bwrap`) namespace worker if the executable and system Python are present. It requires user, PID, network and mount isolation, a nonroot worker, read-only system-runtime mounts, no notebook/home/cache mounts, and the existing bounded data-only protocol. It runs trusted namespace, canonical, wrong-result, early-exit, exception, timeout and memory-limit probes. It does not auto-install an OS sandbox or relax namespace flags when the kernel rejects them. An explicit vetted SIF image can instead be configured for the original PBS environment. Neither route is independently security-audited here. An authorized operator should review isolation and mounted system libraries on the target host before evaluating untrusted candidates.

If no supported isolation exists, GRPO using functional rewards is **blocked**, not replaced with syntax-based rewards. SFT, source-text detection, deterministic transformation evaluation without functional verdicts and a small ungraded rollout export remain available. Status is written in `run_summary.json` and `FINAL_RESULTS.md`. An ungraded record is never counted as a pass or failure. This is a real limitation on a Kaggle-only run; no guarantee is made that Kaggle permits nested namespaces or has Bubblewrap available.

## 3. Defaults

| Stage | Configuration |
|---|---|
| Teacher | OpenCoder 1.5B frozen; pinned revision |
| SFT | 374 MBPP tasks, 60 validation tasks, maximum 5 epochs, patience 2 |
| Calibration | 30 disjoint validation prompts, one independent control per prompt; underpowered at 1% FPR |
| GRPO | Smoke 5x4, pilot up to 20x8, up to 150 canonical-compatible tasks per round, 3 rounds, groups of 8 |
| Reward | Correctness + clean detection + 70% mean / 30% worst attack robustness |
| Attacks | Ruff, Black, comments only, conservative local-variable renaming |
| Evaluation | 10 validation tasks for initial baselines and comparison; 40 test tasks by default, explicitly partial relative to 500 |
| Optional | LLM refactoring, HumanEval and HumanEvalPack transfer disabled by default |

The SFT stage uses a maximum stage allocation of 180 minutes. If it cannot complete, the launcher exits with partial status and an available epoch checkpoint; resume rather than starting RL with an unfinished SFT stage. These are proposed budgets, not measured Kaggle throughput. Start with the full default overnight configuration only after reviewing the dry run; a shorter SFT smoke configuration can be created by copying the YAML and reducing sample counts and epochs, using a new output directory.

## 4. Resume

Same session or persistent working directory:

```bash
python run_kaggle.py --config configs/kaggle_overnight.yaml --hours 8 --resume
```

For a new session, attach a saved `watermark_checkpoints.zip` as a private dataset. Extract it to a directory, then use:

```bash
python run_kaggle.py --config configs/kaggle_overnight.yaml --hours 8 --resume --resume-from /kaggle/working/extracted_checkpoint
```

The output directory must be empty when using `--resume-from`. Exact configuration fingerprint and checkpoint hashes must match. The checkpoint ZIP excludes large NPZ rollout files; incomplete batches can regenerate them with recorded seed rules. Keep original notebook outputs when rollout archives are needed. Completed SFT epochs and GRPO update batches are checkpointed; incomplete epochs may repeat. Do not load unknown checkpoint archives. Checkpoint and hash sidecars are individually atomically replaced and a mismatch is rejected. Do not interrupt the final checkpoint export if possible.

## 5. Commands

```bash
python run_kaggle.py --dry-run
python run_kaggle.py --sft-only --hours 8 --resume
python run_kaggle.py --smoke-test --hours 8 --resume
python run_kaggle.py --grpo-only --hours 8 --resume
python run_kaggle.py --evaluate-only --hours 8 --resume
```

`--smoke-test` still requires a trained SFT head and runs SFT first if necessary. `--grpo-only` and `--evaluate-only` require the matching trained SFT checkpoint. `--skip-install` also bypasses launcher preflight tests; use only after independently verifying the runtime. `--output` selects a fresh output directory for changed configurations. On Kaggle, the default output is `/kaggle/working/watermark_run`.

For full MBPP evaluation, choose `evaluation.test_tasks: 500` before creating the run; an existing run cannot silently change its fingerprint. For a separate ablation:

```bash
python scripts/run_ablations.py --mode average --hours 8 --output /kaggle/working/ablation_average
```

Ablations use separate configurations and retrain SFT from scratch in this version; they are not automatically run in the default overnight session. `evaluation.llm_refactoring_tasks` enables greedy OpenCoder-as-refactorer evaluation on a test subset. `evaluation.humaneval_tasks` and `evaluation.humanevalpack_tasks` enable detector-only continuation scoring; they do not claim cross-language functionality or directly comparable MBPP TPR. The optional paths require GPU and dataset smoke validation on Kaggle.

## 6. Outputs

- `run_summary.json`, `FINAL_RESULTS.md`: completed, partial, pending, deferred and blocked stages.
- `checkpoints/sft/{best,latest}/state.pt`, `checkpoints/grpo/{best,latest}/state.pt` (only if actually reached), with hash sidecars and optimizer/RNG state.
- `manifests/`: dataset eligibility, pinned model provenance, cached SFT targets, canonical checks.
- `rollouts/`: archived NPZ with source, actions, latent log probabilities, features and detector/grading results.
- `validation/`, `comparison/`, `test/`, `calibration/`: paired evaluation records and metrics.
- `benchmark_metrics.csv`, `reward_components.csv` (when data exists), `checkpoint_manifest.json`, `watermark_checkpoints.zip`, basic training plots.

Only actual recorded data is exported. The calibration threshold is selected on disjoint controls and applied to the test subset, with an explicit underpowered flag. A 30-prompt calibration cannot substantiate a precise 1% FPR operating point. Missing functional verdicts remain null; scorable-only AUROC and detector coverage are reported separately.
