# Research progress — Phase 2

## Completed adaptive SWEET training and independent evaluation

- Verified `evaluation_final_results.zip` (563 manifest members) and `evaluation_final_checkpoints.zip` (20 members) against internal SHA-256 manifests. The selected policy tensors match `main_best`; selected policy SHA-256 is `5cd29c33c291ede2e0929b9bee0934e9c0886ce4b696e854b54929cdcae8ffd5`. The selected serialized state has a distinct file hash because it includes selection provenance.
- Training completed 80 pilot plus 160 main rollouts on 30 train tasks, six batches and 12 optimizer updates. A separate 10-task validation cohort selected `main_best`. The independent benchmark completed 240 records and 960 attack evaluations on 40 MBPP test tasks disjoint from the prior 100-task benchmark cohort. All 12 figures are in `results/final/`.
- Final clean adjusted AUROC: Green-Red 0.8034, fixed SWEET bias 2 0.6978, initial adaptive 0.7141, trained adaptive 0.6613. Trained adaptive had 47.5% observed correctness versus fixed SWEET's 37.5%; exact paired McNemar p=0.125. No overall superiority claim is justified. Independent 1% FPR calibration and matched-budget reward ablations remain pending. Ruff and Black transformed sources were identical in all final records.
- `configs/final_trained.yaml` reproduces the final scientific config hash; evaluation-only runtime overrides, exact cohort freezing, and prior-cohort exclusion remain operational settings outside the scientific fingerprint. Final results and generated records are committed individually; checkpoint binaries remain on Hugging Face.

## Kaggle compatibility validation (2026-11-29)

- Kaggle auto-extracted the final recovery ZIP. The former notebook required
  the ZIP filename and searched Phase 3 directories globally, colliding
  with the final overlay's Phase 3 code. The new assembly module accepts
  extracted datasets and ZIPs, selects base/Phase 2/Phase 3/recovery by role,
  excludes final recovery from Phase 2/3 discovery, and verifies every
  recovery manifest file before and after overlay.
- The prior notebook created an empty WASI runtime directory before
  `prepare()`, causing the verified-runtime gate to fail. The new notebook
  reuses the original Kaggle notebook's verified CPython 3.13.15 WASI
  runtime when present, checks the pinned SHA-256 marker, unique
  `python.wasm`, and `lib`, and runs the grader probe before GPU smoke.
  A fresh runtime is prepared only into a nonexistent or safely removed
  empty directory. Sandbox constraints are unchanged.
- User-provided real Kaggle validation: PyTorch 2.11.0+cu130, CUDA 13.0,
  two Tesla T4s, WASI Ready, canonical/isolation/negative probes passed,
  and the dual-GPU development-task smoke passed with one optimizer update.
  The final one-GPU report state resulted from an intentional fallback
  validation. See [saved report](docs/validation/kaggle_dual_gpu_preflight_2026-11-29.json).
  Full main training, held-out benchmark, and superiority remain unverified.
- The current reproducible notebook uses a fresh six-hour internal budget
  with elapsed setup and preflight time charged once. Its scheduler deadline
  is not a guaranteed hard process timeout.
- Current compatibility validation: 179 CPU tests passed, including extracted
  dataset, overlay precedence, runtime verification, notebook gating, and
  six-hour accounting regressions. Python syntax compilation passed. No
  additional GPU experiment was run locally.

## Failed final run and recovery implementation (2026-11-29)

- The real final notebook stopped during benchmark worker collection after
  approximately 1,471 seconds. It reported 10.02 MB results and 0.07 MB
  checkpoint ZIPs, but those failed-run archives are not present locally.
  Pilot completion, main training updates, selected policy, and the exact
  early-transition condition cannot be certified until those ZIPs are restored.
- The old worker protocol used `job_id` without a request or worker-instance
  identity. The observed exception is raised for an unexpected or duplicate
  result, but the old error did not record which response caused it. The
  corrected protocol tracks request, dispatch, worker, and policy identities,
  accepts out-of-order results, diagnoses stale messages, and restarts with
  a fresh queue for bounded single-GPU recovery. Spawned CPU regression
  tests cover the cross-dispatch failure.
- Model startup was charged to the pilot allowance; it is now charged to
  preflight setup. Prior-session elapsed time is not charged again on resume.
  Runtime hours can change without changing scientific checkpoint identity;
  exact legacy 7.5-hour fingerprints remain compatible. Pilot safeguard
  values are now exported for diagnosis. The actual Kaggle cause of reaching
  the benchmark early is not verified without the failed-run status and metrics.
- `KAGGLE_RECOVERY.md` supplies exact source assembly, archive restoration,
  real-GPU worker preflight, and final resume cells. No full GPU recovery
  training run or trained adaptive superiority has been verified.
- Local recovery validation: 163 CPU tests passed, syntax compilation passed,
  the actual checkpoint/Phase 3 archive dry run passed with 540 feasibility
  records, and the seven-stage synthetic smoke passed with 18 benchmark
  records. No local GPU training or inference was performed.

- Audited `watermark_checkpoints.zip` without extracting it. All four checkpoint SHA-256 values and sidecars match. SFT best and latest are identical, epoch 5, complete. GRPO best is cursor 1 / 2 updates; latest is cursor 38 / 76 updates. Best/latest policy cosine similarity is 0.2823 and maximum parameter difference is 0.00431.
- Historical selector used five validation tasks and strict reward improvement. All nine rewards were 0.6998558006, so best remained at the smoke checkpoint. Historical `trained` evaluation loaded best, leaving latest unevaluated.
- Confirmed archive metrics: 3,060 rollouts; 1,299 correct; 2,541 zero detection reward; 1,116 correct with zero detection reward; 1,110 correct with zero detection and robustness reward. Original 40-task test metrics match the supplied preliminary table; 39 grading verdicts and 30 independent calibration controls limit inference.
- Restored Kaggle overnight source, applied WASI patch, and set fuel to 5,000,000,000. The memory, wall-time, filesystem, network, and trusted-host structure remain in the restored patch. WASI was not run locally.
- Added separate legacy/chat generation, explicit stop reasons, source alignment and action traces, matched initial/best/latest diagnostics, cached detector threshold sweeps, reward candidates, deterministic checkpoint selection, and manual training/final launchers. Training protocol is explicit; final MBPP scoring accepts the frozen detector configuration.
- CPU validation: 117 tests passed; checkpoint audit and Phase 2 dry-run passed. No local model inference or training performed.
- Next: run Kaggle diagnostics and inspect policy mean/action differences, stopping, detector coverage and score bias. Then obtain at least 300 independent non-test calibration prompts, freeze a detector and policy from development data, and only then run final benchmarks. HumanEval and HumanEvalPack transfer currently provide detector-only scores; language-specific isolated functional grading is still required for pass@1 claims.

## Phase 3: adaptive SWEET preparation (2026-11-29)

- Verified all 296 files in `phase2_results.zip` against its export manifest. The archive contains 224 matched development generations, 60 calibration generations, and 8,960 detector-sensitivity rows. Chat stopping reduced 256-token truncation from 100% to 0%; mean chat length was 89.76. The development cohort remains small and calibration remains underpowered.
- Confirmed that latest CodeTracer has 76 optimizer updates and changed policy actions, but initial/latest extracted code is identical on the eight matched problems under both protocols. Relaxed coverage alone did not improve discrimination: unwatermarked source green fraction was about 0.918 versus 0.907 for latest GRPO, and overall AUROC about 0.477. The SFT head selects 48,320 of 96,640 tokens, yet measured pre-bias probability mass for its chosen half was about 0.84 on generated CodeTracer trajectories. Thus vocabulary cardinality 0.5 is not a valid conditional null probability without further evidence.
- The pinned upstream CodeTracer wrapper uses Gumbel-perturbed top-k in its forward path; this reproduction uses deterministic top-half SFT logits. The current results cannot distinguish that reproduction difference, prompt/source retokenization and entropy context mismatch, and architectural limits. The original paper is not adjudicated. Upstream pinned source: https://github.com/TimeLovercc/CodeTracer/blob/b36003c1bfd4250127561a1f6f94e7240827a7c0/src/watermark/models.py
- Added source-only adjusted evidence using `sum(I-q)/sqrt(sum(q(1-q)))`, with q from the frozen OpenCoder distribution on each extracted-source prefix. It reports green-set cardinality, probability mass, raw Z, and adjusted evidence separately. Dependence and model misspecification make the adjusted statistic empirical; independent controls are required before operating thresholds are used.
- Implemented separate keyed adaptive SWEET generation, context-aware bounded strength policy, sampled-action GRPO ratios and KL, correctness-gated reward modes, matched nine-arm development launcher, conservative pilot gate, resumable 20-task pilot, independent 300+ prompt cohort validation and calibration launcher. SWEET green-set key, width, fraction, chat protocol, and WASI grader are retained. No Phase 3 GPU experiment or training has been run locally.
- Feasibility must establish that fixed SWEET bias changes code, improves discrimination, and produces informative within-task reward variation. The pilot refuses to run until a complete feasibility export passes its predefined screen; manually inspect uncertainty and grader coverage as well. Final MBPP test remains untouched. HumanEvalPack grading and reliable 1% FPR claims remain open.

## Final 10-hour pipeline preparation (2026-11-29)

- Verified `Downloads/phase3_results.zip` against all 547 export-manifest entries. It contains 540/540 generations from 30 distinct non-test development tasks and two seeds. All four predefined feasibility checks passed; 29/30 groups were watermark informative; mean within-task reward variance was 0.09679896. Fixed SWEET bias 2: 43.33% functional correctness, raw AUROC 0.6735, adjusted AUROC 0.8585. Initial adaptive SWEET: 41.67%, 0.6067, 0.8211. No adaptive superiority claim is justified.
- Added a unified Kaggle controller with a 9.5-hour internal budget, protected calibration/final-evaluation/report reserve, measured throughput estimates, resumable per-batch and per-record artifacts, and explicit failed/skipped/partial stages. It reuses the frozen OpenCoder, keyed SWEET generation, Phase 3 reward, safe WASI grader and historical CodeTracer checkpoint.
- Pilot continuation checks require finite optimization, informative groups, changed parameters and sampled actions, controlled KL, retained correctness, reliable grading and sufficient throughput. Main training continues from the pilot latest policy only if these checks pass; otherwise the controller proceeds to baseline and detector evaluation.
- Independent calibration requires disjoint external cohorts of at least 300 prompts each for a verified 1% FPR claim. Without them, the run reports provisional or unavailable thresholds and still performs held-out AUROC analysis. Final test selection is a seeded prefix determined before outcomes are observed.
- Implemented prompt-clustered bootstrap comparisons, paired correctness/detection analysis, four-attack robustness tables, publication figure exports and separate hashed results/policy-checkpoint ZIPs. Local CPU tests and synthetic smoke cover the code paths; no real Phase 3 training or final GPU benchmark has been run by Codex. Full final Kaggle runtime behavior remained unverified at that stage; a later real-GPU smoke passed as recorded above.
- Final local validation: 144 CPU tests passed, no failures; compileall passed; the master dry run verified the original checkpoint and Phase 3 archives without model loading; the end-to-end mocked seven-stage smoke passed with 18 synthetic held-out records, selected policy checkpoint, 13 figures and both ZIP exports. Exact Kaggle setup and run cells are in `FINAL_EXPERIMENTS_README.md`.

## Eight-hour dual-GPU preparation (2026-11-29)

- Audited the final pipeline: original loading, GRPO rollout generation, detector rescoring, and benchmark generation all used one selected CUDA device. Generation already used KV cache and inference mode. The new worker path keeps one frozen OpenCoder replica per T4 using CUDA-safe spawn, distributes four of eight candidates to each worker, reassembles complete groups, and centrally updates the lightweight policy. Hashed policy snapshots and trajectory hashes reject stale actions; deterministic IDs and seeds persist across fallback and resume.
- Added a pilot throughput comparison of four development generations on one GPU versus four on two GPUs after warmup. Startup or runtime failure and speedup below 1.10× trigger a single-GPU fallback. Per-GPU throughput, memory and worker failures are exported. Detector model forwards and robustness transformations are cached within each persistent worker.
- Added `final_8h.yaml` with 7.5-hour internal and eight-hour hard limits. The final benchmark and export remain protected, and unsupported independent calibration is skipped. Real T4 speedup and full-run compatibility remain unverified; a later dual-GPU smoke passed as recorded above.
- Local validation of the eight-hour source: 149 CPU tests passed, compileall passed, checkpoint/feasibility dry run passed without model loading, and the mocked seven-stage smoke completed with 18 held-out records. The implementation ZIP was rebuilt with the worker, scheduler, cache, configuration, tests, and notebook changes.

## Consolidated source release (2026-11-29)

- Compared the original 183-entry GitHub archive against the current tree: all 142 original files remain. The complete release includes historical baselines, Phase 2/3 additions, the final dual-GPU controller, tests, documentation, and four byte-for-byte lightweight result summaries. Large archives, weights, rollouts, caches, and credentials are excluded.
- Public documentation and dependencies now describe the pending eight-hour Kaggle run without claiming final adaptive superiority or verified 1% FPR. The complete source ZIP and release manifest are generated under `outputs/release/`; no Git commit or push was performed. The final GPU experiment remains pending or externally running.
# 2026-11-29: adaptive SWEET pilot numerical recovery

The latest failed Kaggle run produced 40 pilot rollouts and two optimizer updates before task 698 candidate 5 raised `Invalid policy context`. Its exported results and checkpoints passed member hash verification. The trained pilot policy remained finite and changed measurably, but main training did not start; the controller then wrote 784 baseline benchmark records. The selected final policy was initial and untrained. The exact invalid green mass was not preserved. The corrected source uses validated FP32 probability inputs, FP64 green mass reduction, FP32 trajectory features and behavior-density checks; deterministic failures now stop training and export diagnostics. The old run is held-out locked. A new training-only identity and [five-cell Kaggle notebook](Kaggle_Adaptive_Training.ipynb) are prepared; real-GPU reproduction and three-batch GRPO preflight remain pending. No final comparative research result is claimed.
