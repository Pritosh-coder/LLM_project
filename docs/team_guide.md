# Team guide: how to proceed

This is the working plan for Pritosh and Uthith, with Adarsh (Adarshpandey31) as mentor. Adarsh reviews PRs and helps when you're stuck, but does not write project code or the report. Each of you has a lane with clear inputs and outputs. If everyone keeps to the shared record format, the lanes can be built in parallel and connected at the end.

## 0. Before writing code (both of you, this week)

- [ ] Fill in the course preference sheet if not done (projects are first-come, first-served).
- [ ] **Report rule.** The report must not be written with ChatGPT/Claude. Code may adapt public repos, but cite them (CodeTracer, SWEET, the Green-Red watermark paper, black/ruff, etc.).
- [ ] Get GPU access (Colab / Kaggle / HPC). 1.5B models fit on a 16 GB GPU. The 8B refactoring model needs about 16 GB in bf16, or 4-bit quantization.
- [ ] Request Hugging Face access to `meta-llama/Llama-3.1-8B-Instruct` now, because approval can take a while.
- [ ] Both of you run the setup once:

```sh
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest && ruff check .
```

> Also read: [project plan](project_plan.md) · [pipeline flow](pipeline.md) · [metrics](metrics.md)

## 1. The shared contract (read this first)

All stages exchange **JSON Lines** files of the dataclasses in `src/code_watermarking/schema.py`:

```
datasets ──Task──▶ generation ──GeneratedSample──▶ robustness ──TransformedSample──▶ detection ──DetectionResult──▶ metrics
```

- Samples are paired across methods and transformations by **`(task_id, seed, method)`**.
- `label = 1` means watermarked and `label = 0` means unwatermarked or human control. Every experiment needs both, or AUROC is undefined.
- A failed transformation stays in the file with `status="failed"`. Never drop rows silently; failure rate is a result.
- To change a field, open a small PR that touches only `schema.py` and tag the other person and the mentor.

**Detection ↔ generation interface.** Detection must recompute the green list from the code text alone, so both sides call the **same** function `watermark/green_red.py::green_tokens` with the same tokenizer, key, `green_fraction` and `context_width` from `configs/watermark.yaml`. Agree on this in week 1. It is the one place where a mismatch silently breaks everything (z ≈ 0 for watermarked code).

## 2. Lanes

### Pritosh: baseline, datasets, detection and metrics
1. Clone [CodeTracer](https://github.com/TimeLovercc/CodeTracer) outside this repo, pin a commit, and set `upstream_revision` in `configs/baseline.yaml`.
2. Reproduce their numbers on a **small slice first** (20 HumanEval tasks) with OpenCoder-1.5B-Instruct, then the full benchmark.
3. Implement `datasets/*.py` and `scripts/download_datasets.py`: pin dataset revisions, check counts (HumanEval 164, MBPP train 374 / test 500).
4. Write the baseline outputs as `GeneratedSample` JSONL so the robustness and detection lanes have real data to work on.
5. Execution sandbox (`utils/code_execution.py`): run generated code only in an isolated container with no network and with time/memory limits. Never run it bare on your laptop.
6. `evaluation/watermark_metrics.py` and `evaluation/robustness_metrics.py`.
7. `detection/detector.py`, once the `green_tokens` interface above is agreed.

The detection and metrics stubs contain step-by-step TODOs and test ideas in their docstrings.

### Uthith: generation, robustness transforms and policy training
1. `watermark/green_red.py`: a deterministic green list from `(key, context tokens)`, e.g. seed `torch.Generator` with a hash of the key and the previous token, then `randperm(vocab)[: fraction·vocab]`.
2. `watermark/generation.py`: a `LogitsProcessor` that adds `logit_bias` to green tokens. Add SWEET entropy gating as an option.
3. Robustness transforms, in this order (no GPU needed, each testable on its own; each stub has a step-by-step TODO): `robustness/formatting.py` → `comment_removal.py` → `variable_renaming.py` (hardest; behaviour must not change) → `scripts/evaluate_robustness.py` (read `GeneratedSample` JSONL, apply each `get_transformations()` entry, write `TransformedSample` JSONL, print failure counts) → `llm_refactoring.py` last, on a GPU.
4. Only after Green-Red works end to end: `models/policy_network.py`, `training/grpo.py`, and `training/rewards.py` as CodeTracer does.
5. Proposed method (choose one from the brief and discuss it with the TA): a **refactoring-robustness reward**, where during rollouts you apply the robustness transforms and reward the policy when z stays high.

## 3. Working with the mentor

- Open a PR for every module and request review from `Adarshpandey31`.
- Post a short weekly update (done / next / blocked) in the group chat.
- Bring blockers early: a wrong interface found in week 1 costs an hour; found in week 5 it costs the project.

## 4. Milestones

| Week | Goal (done = merged to `main` with tests) |
| --- | --- |
| 1 | Environment working for both, `green_tokens` interface agreed, datasets download with pinned revisions |
| 2 | Green-Red generation on 20 tasks; detector gives z ≈ 0 on unwatermarked and z > 4 on watermarked; formatting and comment removal merged |
| 3 | CodeTracer baseline reproduced (pass@1, AUROC); renaming and metrics merged; first robustness table for Green-Red |
| 4 | Robustness table for all methods; GRPO policy training runs |
| 5 | Proposed method and ablations; negative results analysed |
| 6 | Model weights on Hugging Face, repo shared with the TA (`tkarthikeyan132`), ACL-format report written by you (no GenAI) |

## 5. Results you must produce (from the brief)

- **Functionality:** Pass@1 (%) and syntax error rate (`ast.parse`).
- **Detectability:** z-score and AUROC, watermarked vs unwatermarked.
- **Robustness:** z / AUROC before vs after black/ruff, renaming, comment stripping and LLM refactoring.
- Eval sets: HumanEval, MBPP-test, and HumanEvalPack (Python/Java/JS) for transfer.

Save each run under `experiments/0X_*/<run_name>/` with the config snapshot, model/dataset revisions, seed, GPU and `pip freeze`.

## 6. Git workflow

```sh
git switch main && git pull --ff-only
git switch -c feature/<topic>
# small commits; run `python -m pytest && ruff check .` before pushing
git push -u origin HEAD   # then open a PR to main and ask your teammate and the mentor to review
```

Keep PRs small, with one module or script each. Don't commit data, checkpoints or `.env`; `.gitignore` already excludes them.
