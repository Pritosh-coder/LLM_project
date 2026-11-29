# Final adaptive SWEET experiment pipeline

**Historical launch plan:** the successful run used the distinct, archived [trained configuration](configs/final_trained.yaml), with 10 pilot and 20 main training problems. Final records are in `results/final/`; use the evaluation-only instructions in the main README to reproduce them. The larger `final_8h.yaml` below remains a development template and must not be substituted when loading the trained checkpoint.

## Kaggle compatibility and real-GPU validation

Kaggle extracted the recovery ZIP into its dataset tree, so the earlier
notebook's ZIP-only lookup failed. A global Phase 3 directory search also
found both the intended Phase 3 dataset and the final recovery overlay.
The current [three-cell notebook](Kaggle_Final_Recovery.ipynb) discovers
each dataset by role, excludes final recovery from Phase 2/3 discovery,
applies overlays in order, and verifies the final implementation manifest.

The earlier notebook set `WM_WASI_RUNTIME` to a manually created empty
directory. `wasi_backend.prepare()` then saw an existing directory and
correctly rejected its missing verification marker. Cell 2 now discovers
the original notebook's verified runtime, validates the pinned marker,
unique `python.wasm`, and `lib`, or prepares a fresh runtime in a
nonexistent directory. It runs `scripts/probe_wasi_grader.py` before
GPU preflight. The WASI fuel, memory, filesystem, network, and trusted-host
verdict constraints remain in force.

The user-provided [Kaggle preflight report](docs/validation/kaggle_dual_gpu_preflight_2026-11-29.json)
records two Tesla T4 workers, PyTorch 2.11.0+cu130, CUDA 13.0, a passing
WASI isolation probe, and one successful policy optimizer update on
development task 602. The recorded two-to-one-GPU transition was an
intentional fallback check. This is validation of the smoke path, not
completed full training or held-out evidence. The current notebook uses
`FRESH_RUN=True`, `GPU_MODE='dual'`, and `HOURS=6.0`.
The compatibility release passed 179 CPU tests and syntax compilation
locally; no additional GPU work was run.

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

Use the [executable recovery notebook](Kaggle_Final_Recovery.ipynb) and [source guide](KAGGLE_RECOVERY.md). Restore the two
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

Previous local validation of the recovery source passed 163 CPU tests, Python syntax
compilation, the real archive dry run (540 Phase 3 records), and the
seven-stage synthetic smoke (18 records). The subsequent real two-GPU
Kaggle smoke passed as recorded above.

The verified Phase 3 feasibility archive contains 540/540 records from 30 distinct MBPP validation tasks and two matched seeds. All four predefined feasibility checks passed. Twenty-nine of 30 repeated-task groups had watermark-related reward variation; mean within-task reward variance was 0.096799. On that development cohort, fixed SWEET bias 2 had adjusted AUROC 0.8585 and functional correctness 0.4333. These are exploratory results, not a claim that adaptive SWEET wins.

`scripts/run_final_experiments.py` runs one budgeted Kaggle session. It verifies the original checkpoints and Phase 3 results, loads the pinned frozen model, probes the isolated WASI grader, trains a 20-task/eight-rollout pilot, applies continuation safeguards, trains up to 100 tasks × two rounds × eight rollouts, runs matched ablations, calibrates from independent controls if supplied, benchmarks a seeded MBPP test prefix, then writes statistics, figures and two ZIP exports. It preserves CodeTracer checkpoints and never retrains SFT or the base model.

The eight-hour configuration has a 7.5-hour internal cap and a 30-minute external margin; scheduler deadlines are not guaranteed hard process timeouts. Setup, pilot, main training, matched ablations, benchmark, and export are initially allocated 15, 25, 210, 50, 120, and 30 minutes. Independent calibration receives up to 30 minutes only when valid disjoint manifests exist; the global scheduler then reduces earlier work to preserve evaluation and export. The notebook passes setup time into the budget. Training batches cannot consume the protected evaluation reserve. Measured throughput updates future estimates. Partial stages resume from saved batches or generation records.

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

## Current Kaggle notebook

Use [Kaggle_Final_Recovery.ipynb](Kaggle_Final_Recovery.ipynb) or its exact
three-cell source in [KAGGLE_RECOVERY.md](KAGGLE_RECOVERY.md). The earlier
inline cells were superseded after Kaggle extracted the final recovery ZIP
and exposed two Phase 3 source directories. The new assembly selects each
dataset by role, excludes final recovery from Phase 2/3 discovery, verifies
the implementation manifest, and applies overlays in source, Phase 2,
Phase 3, recovery order.

Do not create an empty WASI runtime directory. Cell 2 validates and reuses
the original notebook's pinned runtime when available, or calls
`wasi_backend.prepare()` for a new one. It verifies the marker, unique
`python.wasm`, and `lib`, then runs `scripts/probe_wasi_grader.py`
before the real-GPU worker smoke test. The smoke test on two Tesla T4s
passed with one optimizer update. Its final single-GPU state was an
intentional fallback check, not a failure.

Cell 3 defaults to `FRESH_RUN=True`, `GPU_MODE='dual'`, and
`HOURS=6.0`. The current session's assembly and preflight time is passed
through `--preelapsed-seconds`. The scheduler reserves final evaluation
and export time; its deadline is not a guaranteed hard process timeout.
Save a Kaggle notebook version with outputs to retain both result and
checkpoint ZIPs. A nonzero launcher exit remains a failure even when
partial artifacts were exported. Full GRPO training, held-out evaluation,
and adaptive SWEET superiority remain unverified.
# Adaptive SWEET pilot training correction

The 2026-11-29 failed pilot had 40 rollouts and two optimizer updates, then task 698 candidate 5 raised `Invalid policy context`. Its raw failing feature was not saved. The original throw checks maximum positions, vocabulary size, and green mass; configuration excludes the first two, leaving an out-of-range or nonfinite mass. FP32 softmax was already used; the corrected path validates the distribution, reduces the green subset in FP64, permits only `1e-6` boundary drift, and stores behavior-policy features in FP32. Deterministic numerical failures now persist diagnostics and stop before baseline benchmarking. See [training recovery](KAGGLE_ADAPTIVE_TRAINING.md) and [the five-cell notebook](Kaggle_Adaptive_Training.ipynb). Full GPU training and held-out evaluation remain pending.
