# Who Wrote This Code? Robustness-Aware Adaptive Code Watermarking

IIT Delhi · Trustworthy LLMs (ELL8299/COL8383/COL873)

This project studies whether a language model can leave a detectable, keyed signature in generated code while preserving functional correctness after routine edits. It includes Green-Red, entropy-gated SWEET, and CodeTracer baselines; CodeTracer SFT and GRPO reproductions; and an experimental adaptive SWEET strength policy trained with multi-objective GRPO. The frozen generator is OpenCoder-1.5B-Instruct. Generated Python is graded through isolated WASI workers with trusted host verdicts.

## Team

| GitHub | Responsibility |
| --- | --- |
| Pritosh-coder | Repository administration, datasets, baseline reproduction, detection and metrics |
| Uthith1233 | Watermark generation, robustness transformations, and policy training |

Mentor (guidance and review, not a course member): Adarshpandey31

## Methods and current evidence

- **Historical baselines:** unwatermarked generation, keyed Green-Red, fixed-strength SWEET, and the CodeTracer SFT head. The original CodeTracer GRPO run completed 76 optimizer updates. Its historical “best” checkpoint was selected at cursor 1 because a five-task validation reward tied at every comparison; the latest checkpoint is preserved separately. The [historical report](docs/experiments/codetracer-experiment-report.md) and [runbook](docs/experiments/grpo-mbpp-runbook.md) retain the original protocol.
- **Historical held-out comparison:** the 40-task MBPP test comparison found identical correctness for the current GRPO checkpoint, larger GRPO update, and fixed bias 3.0: all passed the same 23 tasks before and after Ruff. The released historical checkpoints and their checksums remain in the [public checkpoint record](checkpoints/README.md#public-hugging-face-downloads).
- **CodeTracer diagnosis:** the Phase 2 chat protocol removed 256-token truncation in a small development cohort. The CodeTracer green set contains half the vocabulary, but the frozen model assigns that set substantially more than half of its probability mass on many contexts. Relaxing coverage thresholds did not produce useful discrimination in the measured cohort. The reproduction also differs from the pinned upstream wrapper in green-set selection. These observations do not establish a flaw in the original CodeTracer paper.
- **Adjusted evidence:** for an eligible source token, let `I_t` indicate keyed green-set membership and `q_t` be the frozen unwatermarked model probability mass on that same set. The experimental score is `sum(I_t - q_t) / sqrt(sum(q_t(1-q_t)) + epsilon)`. Detection retokenizes extracted source and uses only information available at attribution time. This score requires empirical calibration; it is not assumed to have a standard-normal null distribution.
- **Adaptive SWEET:** a lightweight policy chooses bounded watermark strength from the frozen hidden state, entropy, original green mass, and generation position. Keyed green sets and entropy gating stay fixed. Sampled-action log probabilities, clipped GRPO ratios, and reference KL are recorded. The proposed correctness-gated reward combines bounded adjusted detection evidence with the mean and worst-case evidence after Ruff, Black, comment removal, and variable renaming. Functional and grading-infrastructure failures are separated.
- **Completed feasibility:** 540 programs from 30 distinct non-test development tasks and two matched seeds passed the four predefined feasibility checks. Twenty-nine of 30 groups had watermark-informative reward variation. Fixed SWEET bias 2 achieved adjusted AUROC about 0.859 and functional correctness about 43.3% on that exploratory cohort; initial adaptive SWEET achieved about 0.821 and 41.7%. These results do **not** show trained adaptive SWEET outperforming fixed SWEET. See [research progress](RESEARCH_PROGRESS.md) and the lightweight summaries under `results/metrics/`.
- **Pending:** the final adaptive SWEET pilot, main GRPO run, matched ablations, independent calibration, and held-out benchmark are prepared but have not been verified on Kaggle. No verified 1% false-positive-rate claim is made from the earlier 30 controls. HumanEvalPack multilingual functional grading remains incomplete.
- **Kaggle preflight:** the WASI isolation probe and two-Tesla-T4 worker smoke test passed. The smoke completed one policy optimizer update and an intentional two-to-one-GPU fallback. Full training and held-out results remain pending. See the [saved preflight report](docs/validation/kaggle_dual_gpu_preflight_2026-11-29.json).

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/code_watermarking/` | Baselines, CodeTracer reproduction, WASI grader, adjusted detector, adaptive SWEET, and final controller |
| `scripts/`, `configs/` | Phase 2/3 launchers, eight-hour final launcher, configuration, audit, and packaging tools |
| `tests/` | Lightweight CPU tests, synthetic tensors, and mocked pipeline smoke tests |
| `data/`, `checkpoints/` | Readmes and small fixtures; large datasets and trained states are external |
| `results/metrics/`, `docs/` | Verified lightweight summaries, experiment reports, protocols, and references |
| `experiments/`, `notebooks/`, `third_party/` | Historical experiment assets and upstream notices |

## Setup and local checks

Use Python 3.10 or 3.11. Install the PyTorch build appropriate for the host, then install the project and lightweight test dependencies:

```sh
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -r requirements.txt
python -m pytest -q
python -m compileall -q scripts src tests
```

For Kaggle inference and WASI grading, install `requirements-kaggle.txt` in the notebook environment. The repository uses a `src` layout; set `PYTHONPATH` to `<repository>/src:<repository>/scripts` when launching scripts directly. The isolated grader requires `WM_GRADER_BACKEND=wasi` and the corrected five-billion fuel limit. Its filesystem, network, memory, and wall-time restrictions must remain active.

## Kaggle final experiment

Use the [three-cell recovery notebook](Kaggle_Final_Recovery.ipynb) and [recovery guide](KAGGLE_RECOVERY.md). They support extracted datasets or ZIPs, select Phase 2/3 overlays by role, verify the recovery manifest, and reuse a verified WASI runtime. The current recovery setting is a six-hour internal session budget on two Tesla T4s; the launcher is:

```sh
python scripts/run_final_experiments.py --config configs/final_8h.yaml \
  --archive "$CHECKPOINT_SOURCE" --feasibility-dir "$PHASE3_RESULTS" \
  --hours 6 --preelapsed-seconds "$SESSION_SETUP_SECONDS" \
  --output /kaggle/working/final_experiments_fresh
```

The hour limit is configurable (6, 7, or 7.5 hours). The notebook passes elapsed setup and preflight time from the current Kaggle session. Persistent workers normally hold one frozen OpenCoder replica per GPU. The CPU optimizer synchronizes the policy snapshot, and the throughput probe can fall back to one GPU. The scheduler protects evaluation and export time, but is not a guaranteed hard process timeout. Independent calibration runs only with disjoint non-test calibration and false-positive validation manifests.

The original 2.641 GB checkpoint archive, frozen model weights, large rollouts, and final outputs are deliberately excluded from Git. Read [checkpoints/README.md](checkpoints/README.md) and [data/README.md](data/README.md) for restoration and provenance. Keep immutable model/tokenizer revisions, dataset splits, seeds, watermark key identifier, grader version, configuration hash, and artifact hashes with each experiment. See [reproducibility](docs/reproducibility.md), [Phase 2](PHASE2_README.md), [Phase 3](PHASE3_README.md), and [research progress](RESEARCH_PROGRESS.md).

## Collaboration

Start from current `main` and work on a feature branch. Push the branch, open a pull request against `main`, and request review before merging. The [team guide](docs/team_guide.md), [project plan](docs/project_plan.md), [pipeline flow](docs/pipeline.md), and [metrics](docs/metrics.md) retain the shared workflow and definitions.

## References and acknowledgments

We thank Zhimeng Guo and the CodeTracer authors for releasing the upstream implementation. Cite their ICML paper for CodeTracer and preserve all applicable notices when incorporating upstream code. See [CodeTracer upstream](https://github.com/TimeLovercc/CodeTracer), [CodeTracer paper](https://proceedings.mlr.press/v306/guo26am.html), and the [full reference list](docs/references.md).
# Adaptive SWEET training recovery

For the current task 698 numerical pilot failure, use [the Kaggle training notebook](Kaggle_Adaptive_Training.ipynb) and [training recovery instructions](KAGGLE_ADAPTIVE_TRAINING.md). The corrected code has CPU regression coverage; targeted real-GPU reproduction and multi-batch training preflight are still required before a long run.
