# Metrics

These are the metrics required by the project brief, with exact definitions so both of you compute them the same way. Where each number comes from in the pipeline is described in [pipeline.md](pipeline.md).

Notation: a sample is one completion for one task, method and seed. `label = 1` means watermarked; `label = 0` means unwatermarked or human code.

## 1. Code functionality

| Metric | Definition | Code |
| --- | --- | --- |
| **Pass@1 (%)** | Share of samples that pass **all** unit tests of their task. With *n* samples per task, *c* of them passing, the unbiased estimator is pass@k = mean over tasks of 1 − C(n−c, k) / C(n, k); for k = 1 this is c / n. | `evaluation/functional_correctness.py` |
| **Syntax error rate (%)** | Share of samples where `ast.parse` fails (Python only). | `evaluation/syntax_validation.py` |
| **Δ Pass@1** | Pass@1(method) − Pass@1(`unwatermarked`), paired on the same tasks and seeds. Report it with a 95% CI. | metrics script |

Notes:
- Execution only inside the sandbox. A timeout counts as a failure.
- Use the same `n`, temperature and max tokens for every method. Upstream uses n = 20 at T = 0.2 for HumanEval (see [baseline_reproduction.md](baseline_reproduction.md)); write down whatever we choose.
- For Java/JS (HumanEvalPack), syntax validity needs the language's compiler or parser, not `ast.parse`.

## 2. Watermark detectability

**Z-score** (one-proportion test). Score T tokens of a sample and count how many, |s|_G, fall in the green list:

```
z = (|s|_G − γ·T) / sqrt(T · γ · (1 − γ))        γ = green_fraction (0.5)
```

- Counted from the code text alone, retokenized with the generation tokenizer: no model, no prompt.
- Count each (context, token) pair once; repeated n-grams in code inflate z otherwise.
- SWEET: T counts only high-entropy positions.
- Fewer than 20 scored tokens: report the sample as "too short" (z = None), never as 0.
- Implemented in `detection/z_score.py`.

**AUROC.** Area under the ROC curve that separates `label = 1` from `label = 0` using z as the score. 0.5 is chance and 1.0 is perfect. Report it separately against `unwatermarked` negatives and against `human` negatives. Code: `detection/auroc.py`.

**Operating points** (`evaluation/watermark_metrics.py`):

| Metric | Definition |
| --- | --- |
| **TPR @ 1% FPR** | Pick the threshold where 1% of negatives are flagged; report the share of positives flagged. `target_fpr` is set in `configs/evaluation.yaml`. |
| **TPR / FPR @ z = 4** | Fixed-threshold view, common in the watermark literature. |

Choose thresholds on a **validation split** (for example 20% of tasks, fixed by seed), then report on the rest. Choosing the threshold on the test set inflates TPR.

## 3. Robustness to real-world edits

Apply each transformation to positives **and** negatives, re-run detection, and compare against `identity`:

| Transformation | Tool | Expected to preserve behaviour? |
| --- | --- | --- |
| Auto-formatting | `black`, `ruff format` | yes |
| Identifier renaming | `variable_renaming` (local vars → `v0, v1, …`) | yes |
| Comment stripping | `comment_removal` (comments + docstrings) | yes |
| LLM paraphrasing | `llm_refactoring` (Llama-3.1-8B-Instruct, greedy) | usually; measure it |

| Metric | Definition |
| --- | --- |
| **AUROC after** | AUROC on transformed positives vs transformed negatives. This is the headline robustness number. |
| **TPR @ 1% FPR after** | Same threshold rule, on the transformed data. |
| **Mean Δz** | Mean over paired samples of z(identity) − z(transformed), with a bootstrap 95% CI. `evaluation/robustness_metrics.py` |
| **z retention** | median z(transformed) / median z(identity). |
| **Transformation failure rate** | Share with `status = "failed"`. |
| **Semantic preservation** | Pass@1 after the transformation vs before. A drop means the attack broke the code; report this, especially for the LLM refactor. |

## 4. Training metrics (policy / GRPO)

Log these every N steps to `results/logs/` (or W&B):

- mean reward, plus each component separately: correctness, detectability, robustness
- mean z and pass rate of rollouts
- KL to the reference model, policy entropy, and the clipped-update fraction
- wall-clock time and GPU memory

Pick the checkpoint by **validation** pass@1 and AUROC, not by training reward.

## 5. Uncertainty and statistics

- Bootstrap over **tasks** (resample task IDs, 1,000×, fixed seed) for 95% CIs of pass@1, AUROC and Δz.
- Paired comparisons: McNemar's test for pass/fail between two methods on the same tasks; Wilcoxon signed-rank for paired z.
- Run at least 3 generation seeds for the final tables and report mean ± std across seeds.
- Report negative and inconclusive results; the brief grades honesty about them.

## 6. Tables the report needs

**Table 1: Main results** (one table per model: OpenCoder-1.5B, Qwen2.5-Coder-1.5B)

| Method | HumanEval Pass@1 ↑ | MBPP Pass@1 ↑ | Syntax err % ↓ | AUROC vs unwm ↑ | AUROC vs human ↑ | TPR@1%FPR ↑ | median z ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| unwatermarked | | | | – | – | – | |
| green_red | | | | | | | |
| sweet | | | | | | | |
| code_tracer | | | | | | | |
| proposed | | | | | | | |

**Table 2: Robustness** (AUROC after / TPR@1%FPR after; one row per method)

| Method | identity | black | ruff | renaming | comments | LLM refactor |
| --- | --- | --- | --- | --- | --- | --- |

**Table 3: Multilingual transfer** (HumanEvalPack Python / Java / JS): Pass@1 and AUROC.

**Table 4: Ablations**: proposed method minus one piece at a time.

| Variant | Pass@1 | AUROC | AUROC after renaming | AUROC after LLM refactor |
| --- | --- | --- | --- | --- |
| full | | | | |
| − robustness reward | | | | |
| − detectability reward | | | | |
| − entropy gating | | | | |
| δ ∈ {1, 2, 4}, γ ∈ {0.25, 0.5} | | | | |

**Figures**: ROC curves (before/after each attack), z vs number of scored tokens, the pass@1-vs-AUROC trade-off as δ varies, and training reward curves.
