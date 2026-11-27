# Who Wrote This Code? Pushing the Limits of Code Watermarking

IIT Delhi · Trustworthy LLMs (ELL8299/COL8383/COL873)

We study whether LLMs can embed statistically detectable signatures into source code while preserving functional correctness after routine code modifications. Our experiments cover an OpenCoder CodeTracer SFT baseline, Qwen Green-Red watermarking and an MBPP GRPO pilot.

The final 40-task MBPP comparison found identical correctness across the current GRPO checkpoint, larger GRPO update and fixed bias 3.0. All three passed the same 23 tasks before and after Ruff. [Experiment report](docs/experiments/codetracer-experiment-report.md) · [GRPO runbook](docs/experiments/grpo-mbpp-runbook.md) · [Public checkpoint downloads](checkpoints/README.md#public-hugging-face-downloads)

## Team

| GitHub | Responsibility |
| --- | --- |
| Pritosh-coder | Repository administration, datasets, baseline reproduction, detection and metrics |
| Uthith1233 | Watermark generation, robustness transformations, and policy training |

Mentor (guidance and review, not a course member): Adarshpandey31

## Implementation status

**Available:** Green-Red and entropy-gated generation, statistical detection and metrics, pinned HumanEval export, robustness transformations and isolated Apptainer grading. The MBPP pilot scripts cover matched generation, correctness-gated rewards, clipped policy updates and held-out analysis.

**Research status:** The CodeTracer SFT reproduction, Qwen comparisons and two-batch MBPP GRPO pilot have reported outcomes. HumanEvalPack results cover a three-task smoke pilot in each of Python, Java and JavaScript. Larger multilingual evaluation, training beyond the pilot and additional final-policy robustness ablations remain future work.

**Start here:** [team guide](docs/team_guide.md) for lanes and workflow, [project plan](docs/project_plan.md) for research questions and milestones, [pipeline flow](docs/pipeline.md) for how data moves between stages, and [metrics](docs/metrics.md) for exact metric definitions and report tables.

## Repository layout

- `src/code_watermarking/` contains research interfaces and starter utilities.
- `configs/` contains model and experiment templates.
- `scripts/` contains setup, generation, grading and pilot analysis commands.
- `data/`, `checkpoints/`, and `results/` hold local artifacts.
- `experiments/`, `notebooks/`, `docs/`, and `tests/` hold experiment organization, analysis templates, protocols, and smoke tests.

## Installation and environment

Use Python 3.10 or 3.11 in a virtual environment.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
ruff check .
```

Install optional model tooling when needed with `python -m pip install -e ".[research]"`. The declared ranges target Transformers 4.x, Datasets 3.x, and PyTorch 2.x. Resolve the PyTorch build for the experiment host and record the resolved environment.

Use `.env.example` as a reference for process environment variables. Set `HF_TOKEN` only when authenticated Hugging Face access is needed. Set `HF_HOME` to an optional local cache and `CODE_WATERMARK_KEY` to a separately stored experiment secret. An empty or copied `.env` file is not loaded automatically.

## Dataset preparation

Use pinned revisions and verify task IDs and split counts. The GRPO pilot draws its cohorts from the full MBPP train (374 tasks) and test (500 tasks) splits. Benchmark evaluation also includes HumanEval test (164 tasks) and HumanEvalPack Python, Java and JavaScript. See [data preparation](data/README.md).

## Research workflow

1. **Baseline reproduction.** Pin the upstream commit, dataset revisions, model and tokenizer before comparing unwatermarked generation, Green-Red, SWEET, and CodeTracer. See [the reproduction protocol](docs/baseline_reproduction.md). Planned entry point: `python scripts/run_baseline.py --config configs/baseline.yaml`.
2. **Policy training.** Follow the [MBPP GRPO runbook](docs/experiments/grpo-mbpp-runbook.md) to generate on-policy batches, grade candidates on HPC and update the pilot policy on CPU. The released SFT60 and GRPO checkpoints are pinned in the [checkpoint record](checkpoints/README.md). Record the immutable revision for new releases.
3. **Evaluation.** Pair sources by task and seed, then measure correctness and detection before and after each transformation. The runbook lists the matched experiment commands and the Apptainer-backed functional grading workflow.

Record config snapshots, dataset and model revisions, seeds, hardware, dependency versions, and outcome definitions with each run. See [reproducibility](docs/reproducibility.md).

## Collaboration

Branch from current `main` with `git switch main`, `git pull --ff-only`, then `git switch -c feature/<topic>`. Suggested branches are `feature/baseline-reproduction`, `feature/watermark-training`, `feature/robustness-evaluation`, and `feature/proposed-method`. Create a branch when you begin work.

Push your branch with `git push -u origin HEAD` and open a pull request targeting `main`. Describe the change, validation, and experiment impact. Request review, address feedback, and wait for CI. To resolve conflicts, run `git fetch origin` and `git merge origin/main` from the feature branch, resolve conflicts, rerun checks, and push. The maintainer can squash merge reviewed changes.

## References and acknowledgments

We thank Zhimeng Guo and the CodeTracer authors for releasing the upstream implementation. Cite their ICML paper for CodeTracer and preserve all applicable notices when incorporating upstream code. See [CodeTracer upstream](https://github.com/TimeLovercc/CodeTracer), [CodeTracer paper](https://proceedings.mlr.press/v306/guo26am.html), and the [full reference list](docs/references.md).
