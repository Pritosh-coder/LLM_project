# Adaptive SWEET training recovery

Use [Kaggle_Adaptive_Training.ipynb](Kaggle_Adaptive_Training.ipynb). Attach the original source, Phase 2, Phase 3, `adaptive_grpo_training_fix.zip`, original checkpoint archive, Phase 3 feasibility archive, and the downloaded failed-run `final_results.zip` plus `final_checkpoints.zip`. The five executable cells assemble verified overlays and WASI, replay the task 698 failure, run three real GRPO batches, start training only, and verify exports. Set an exact `SOURCE_OVERRIDES['recovery']` in Cell 1 if Kaggle discovery is ambiguous. The notebook uses the existing verified WASI runtime when available and runs the isolation probe.

The failed run's results archive passed all 864 member hashes; its checkpoint archive passed all 12. It contains 40 completed pilot rollouts, two optimizer updates, cursor 1, three informative groups of five, and 784 baseline benchmark records. The pilot stopped at `pilot:1:698:5`, seed `41069805`. The trained pilot checkpoint hash is `75877eeb29dbf539f6d13e4f8e2687b978f57c2232b684814d14fb3727038fb6`; the selected final checkpoint is the initial untrained policy. The failure message's `policy_sha256=None` came from the worker error response omitting that field. The saved checkpoint and source show that the next batch should synchronize the updated policy; the actual failed token's snapshot and green mass were not preserved, so exact replay remains necessary.

The sole original `Invalid policy context` throw was `phase3/policy.py::context_features`: nonpositive maximum positions, vocabulary size at most one, or green probability mass outside `[0,1]` including NaN. The first two conditions are excluded by the resolved 384-token configuration and pinned model vocabulary; the actual failing mass is unavailable. Generation already used FP32 softmax, but summed a green subset in FP32. It also sampled actions on FP32 features then saved those features as FP16, changing the inputs used for GRPO log probabilities. The correction validates the full probability distribution, sums green mass in FP64, corrects only `1e-6` boundary drift, validates context shape/range/finiteness, stores features as FP32, and checks behavior log probabilities before updating. OpenCoder stays frozen in FP16. Deterministic numerical failures write token and worker metadata under `training/numerical_failures`, retain the traceback, stop without GPU restart, and export partial artifacts.

Run the targeted replay with the saved two-update policy before the long run:

```bash
python -u scripts/reproduce_policy_context_failure.py --config configs/final_8h.yaml --archive "$ARCHIVE" --feasibility-dir "$FEASIBILITY" --checkpoint-zip "$FAILED_CHECKPOINTS" --policy pilot/latest --task-id 698 --candidate 5 --numerics both --output /kaggle/working/context_reproduction
```

The seed is reconstructed as `41000000 + 698*100 + 5`. The script checks pinned OpenCoder revision `6d857a7e2ea67aa49af9deb80bad1eb460246b9d` and MBPP revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`. It writes per-token legacy and corrected diagnostics. Exact replay can differ if the original runtime's nondeterministic GPU state is unavailable. A passing corrected replay alone is not proof that every GRPO rollout is stable.

Run the multi-batch preflight next:

```bash
python -u scripts/training_gpu_preflight.py --config configs/final_8h.yaml --archive "$ARCHIVE" --feasibility-dir "$FEASIBILITY" --gpus dual --hours 1.0 --output /kaggle/working/training_gpu_preflight
```

It uses task 698 and two other canonical training tasks, three eight-candidate groups, at least three updates, synchronized snapshots, a checkpoint reload, and another generation. Set `--gpus single` if necessary. Only after it passes, run a fresh training identity:

```bash
python -u scripts/run_final_experiments.py --config configs/final_8h.yaml --archive "$ARCHIVE" --feasibility-dir "$FEASIBILITY" --mode training-only --hours 6.0 --pilot-minutes 90 --main-minutes 210 --preelapsed-seconds "$SESSION_ELAPSED" --output /kaggle/working/adaptive_grpo_training_fp32_v2
```

Use `--resume` only to continue this new output directory. The previous two-update checkpoint is retained for reproduction, but its FP16 trajectory features and held-out lock make restarting the small pilot scientifically cleaner. Training-only mode runs pilot, safeguards, main GRPO and development-only checkpoint selection; it never starts held-out benchmarking. The six-hour session budget includes setup and preflight via `--preelapsed-seconds`. It is scheduler accounting, not a guaranteed hard process timeout. The pipeline exports partial results and checkpoints on failure. Save a Kaggle notebook version with outputs to retain downloadable ZIPs.

The prior real dual-T4 GPU preflight passed one optimizer update and intentional single-GPU fallback. It did not test repeated post-update batches. Neither trained-policy superiority nor final held-out performance has been established. Keep a previously untouched test cohort for later evaluation; do not use the inspected old held-out records for selection or tuning.
