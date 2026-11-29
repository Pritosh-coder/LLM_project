# Independent matched-budget reward ablation

Three variants start from the same pilot-latest checkpoint, with ten training tasks, eight candidates per task and two additional optimizer updates per variant (six cumulative updates including the pilot). All use the same seeds and learning rate (1e-4). The independent benchmark uses 40 matched MBPP test problems and four arms (160 programs), with four transformations per program. The control Pass@1 is 42.5%.

| Reward variant | Pass@1 | Clean adjusted AUROC | Mean attack AUROC | Worst attack AUROC | Informative groups | Reward variance |
|---|---:|---:|---:|---:|---:|---:|
| Correctness only | 37.5% | 0.6916 | 0.6720 | 0.6591 | 2/10 | 0.0469 |
| Correctness + detection | 37.5% | 0.6906 | 0.6673 | 0.6519 | 3/10 | 0.0603 |
| Full robustness-aware | 37.5% | 0.6906 | 0.6673 | 0.6519 | 3/10 | 0.0918 |

All variants obtained identical validation performance (common reward 0.60598, correctness 50%). The full reward increases observed within-group reward variance but does not improve held-out correctness or adjusted AUROC relative to correctness-only training. Detection and full variants give identical reported benchmark metrics. Reward magnitudes across different objectives are not directly comparable. This is an exploratory comparison with only two new optimizer updates and no independently calibrated FPR threshold. The main six-method benchmark remains separate; do not directly compare Pass@1 across different cohorts.

## Evidence and reproduction

- `benchmark/cohort.json` and `training/cohorts.json`: exact test and development tasks.
- `benchmark/records/`: all 160 benchmark records, including source code and transformation assessments.
- `training/rollouts/ablation_*/`: all 240 ablation training trajectories.
- `training/selection_records/ablation_*/`: all 30 ablation selection trajectories.
- `config_resolved.yaml`, `run_fingerprint.json`, `manifests/dataset.json`: original configuration and dataset provenance. The runtime caps were overridden operationally, not by changing the scientific config.
- `ablations/status.json`, `training/ablation_*_metrics.json`, `figures/`: training and evaluation evidence.
- [Checkpoint archive](https://huggingface.co/uthith/adaptive-sweet-grpo/blob/main/ablations/ablation_evaluation_final_checkpoints.zip) (SHA-256 `a04d97bda448c88857531330068e0a9221123139b9bb6f8d412054cdf54d8a39`).
- The source archive's original manifest is preserved in `original_export_manifest.json`; `imported_manifest.json` verifies the imported subset. The omitted pilot/main trajectories duplicate the earlier main-run evidence; the omitted export status refers to the original ZIP paths. No checkpoint binaries are included in Git.

The exact two executed Kaggle cells are in `kaggle_source/`. They require the already prepared Kaggle environment, original configuration, baseline archive, feasibility artifacts and completed main run; they are not standalone training scripts.

Dataset: MBPP full, revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`. Follow the repository's dataset license and attribution requirements. Generated source and test material are data, not trusted executable code. Use the isolated WASI grader only.
