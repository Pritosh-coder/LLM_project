# Unified HumanEval experiment: baselines, EWD detection and a context-free variant

Experiment record (not report text). All runs use one model, one prompt format, one decoding setup and one text-based detection protocol, so every number in this file is directly comparable. AI-assisted engineering: cite as such.

## Setup

| Item | Value |
|---|---|
| Model | `infly/OpenCoder-1.5B-Instruct` @ `6d857a7e…`, fp16 on Apple M4 (MPS) |
| Benchmark | HumanEval (`openai/openai_humaneval` @ `7dce6050…`), all 164 tasks |
| Split | fixed by seed 42: **32 validation** tasks (choose every hyperparameter) and **132 test** tasks (every reported number) |
| Decoding | raw prompt, sampling T = 0.8, top-k 0, top-p 1, seed 42 per task and arm, HumanEval function-boundary stop, max 384 tokens (only 1 generation across all arms hit the cap) |
| Watermark | γ = 0.5, context width 1, HMAC key fixed for the experiment; δ ∈ {2, 3} (effective δ/T = 2.5 / 3.75) |
| Negatives | unwatermarked model output **and** human canonical solutions (264 test negatives) |
| Detection | from **text only**: retokenize → replay entropy with the frozen model given the prompt → score. Abstentions (< 10 scored tokens) rank lowest and are never flagged. |
| Correctness | local macOS sandbox (`utils/macos_sandbox.py`: no network, no file writes, no forks, CPU and wall-clock limits); 164/164 canonical pass, 0/164 `return None` pass |
| Attacks | Ruff format, comment and docstring removal, variable renaming (conservative), all three combined. Negatives receive the same attack. |

## Methods

| Arm | Generation | Detectors reported |
|---|---|---|
| Green-Red | bias δ on a key- and previous-token-seeded green list at every position | original z-test; EWD |
| SWEET | same, only where entropy > τ (τ = 0.6 chosen on validation) | original SWEET z-test (gate τ); EWD |
| SWEET + unigram (variant) | SWEET gate, but **one fixed key-derived green list** (context-free, Zhao et al. 2023) | unigram z-test (gate τ); unigram EWD |
| Ablations | SWEET + attack-invariant token mask (no whitespace and no identifier tokens), with and without unigram | matching detectors |

EWD (Lu et al., ACL 2024) weights each scored token by its entropy instead of a hard gate: z = (Σ w·g − γΣw) / √(γ(1−γ)Σw²).

## 1. SWEET threshold (validation only)

| τ | Pass@1 (unwm 21/32) | SWEET AUROC | coverage | EWD AUROC on same outputs |
|---|---|---|---|---|
| 0.3 | 19/32 | 0.651 | 66% | 0.844 |
| **0.6** | **22/32** | 0.609 | 50% | 0.833 |
| 0.9 | 22/32 | 0.510 | 19% | 0.775 |
| 1.2 | 21/32 | 0.480 | 6% | 0.734 |

Rule: best AUROC with at most one lost pass, so **τ = 0.6**. The hard-gated detector rarely sees enough high-entropy tokens in short HumanEval bodies.

## 2. Main table (132 test tasks)

AUROC: watermarked vs both negative sets, with bootstrap 95% CI. TPR @ 1% FPR is the empirical ROC value on the 264 test negatives.

| Arm | Pass@1 [95% CI] | ΔPass@1 (McNemar p) | Detector | AUROC | TPR @ 1% FPR |
|---|---|---|---|---|---|
| Unwatermarked | 0.591 [0.506, 0.671] | – | – | – | – |
| Green-Red δ2 | 0.538 [0.453, 0.621] | −0.053 (0.324) | original | 0.746 [0.690, 0.796] | 0.114 |
| | | | EWD | 0.835 [0.789, 0.878] | 0.273 |
| SWEET δ2 | 0.561 [0.475, 0.642] | −0.030 (0.608) | original | 0.507 [0.449, 0.564] | 0.197 |
| | | | EWD | 0.819 [0.774, 0.864] | 0.242 |
| SWEET δ3 | 0.523 [0.438, 0.606] | −0.068 (0.175) | original | 0.535 [0.473, 0.597] | 0.311 |
| | | | EWD | 0.854 [0.805, 0.898] | **0.439** |
| SWEET + unigram δ2 | **0.583** [0.498, 0.664] | **−0.008** (1.000) | EWD | 0.835 [0.789, 0.875] | 0.242 |
| SWEET + unigram δ3 | 0.538 [0.453, 0.621] | −0.053 (0.265) | EWD | **0.902** [0.866, 0.936] | 0.424 |
| Abl.: + invariant mask δ2 | 0.545 | −0.045 (0.362) | EWD | 0.657 | – |
| Abl.: + unigram + invariant mask δ2 | 0.530 | −0.061 (0.115) | EWD | 0.679 | – |

No watermark arm's Pass@1 drop is statistically significant at n = 132.

## 3. Robustness (AUROC, test)

| Arm / detector | none | Ruff | comments | renaming | all three |
|---|---|---|---|---|---|
| Green-Red δ2 / original | 0.746 | 0.679 | 0.720 | 0.679 | 0.589 |
| Green-Red δ2 / EWD | 0.835 | 0.789 | 0.817 | 0.719 | 0.613 |
| SWEET δ2 / original | 0.507 | 0.514 | 0.498 | 0.537 | 0.521 |
| SWEET δ2 / EWD | 0.819 | 0.779 | 0.800 | 0.706 | 0.613 |
| SWEET δ3 / EWD | 0.854 | 0.806 | 0.830 | 0.711 | 0.619 |
| SWEET + unigram δ2 / EWD | 0.835 | 0.771 | 0.809 | 0.758 | 0.663 |
| **SWEET + unigram δ3 / EWD** | **0.902** | **0.835** | **0.888** | **0.805** | **0.714** |

TPR @ 1% FPR after all three attacks: 0.038 (Green-Red original), 0.053 (SWEET δ3 + EWD), **0.106** (SWEET + unigram δ3 + EWD).

Semantic preservation: every attack kept 100% of originally passing solutions passing (e.g. 71/71, 74/74). Transformations failed on at most 2/132 samples per arm (recorded, not dropped).

## 4. Paired significance (task-level bootstrap, 2,000 resamples, test)

| Comparison | none | Ruff | comments | renaming | all three |
|---|---|---|---|---|---|
| EWD vs original, Green-Red δ2 | +0.089*** | +0.111*** | +0.096*** | +0.040 (p=.07) | +0.024 |
| EWD vs original, SWEET δ2 | +0.312*** | +0.265*** | +0.302*** | +0.169*** | +0.092** |
| unigram vs context, SWEET δ3 + EWD | +0.048* | +0.029 | +0.058** | +0.094** | +0.095*** |
| SWEET+unigram δ3 vs Green-Red δ2 + EWD (same Pass@1) | +0.067** | +0.046 (p=.07) | +0.071** | +0.086** | +0.101*** |
| unigram vs context, SWEET δ2 + EWD | +0.015 | −0.008 | +0.009 | +0.052 (p=.08) | +0.050 (p=.09) |

\* p < .05, \*\* p < .01, \*\*\* p < .001. Full CIs are in `results/main/comparisons.json`.

## 5. Validation-only check (32 tasks)

| Arm / detector | clean | renaming | all three |
|---|---|---|---|
| Green-Red δ2 / EWD | 0.855 | 0.768 | 0.704 |
| SWEET δ3 / EWD | 0.902 | 0.754 | 0.662 |
| SWEET + unigram δ3 / EWD | 0.886 | 0.789 | 0.661 |
| SWEET + unigram + invariant δ2 / EWD | 0.647 | 0.610 | 0.555 |

EWD > original detectors and "invariant mask hurts" replicate on validation. The unigram renaming gain replicates (0.789 vs 0.754), but its combined-attack gain does **not** (0.661 vs 0.662). With 32 tasks, CIs are about ±0.1.

## 6. Null checks (test negatives, no attack)

| Detector | unwatermarked mean / sd | human mean / sd |
|---|---|---|
| Green-Red original | −0.17 / 0.90 | −0.14 / 0.89 |
| EWD | −0.11 / 0.97 | +0.27 / 0.97 |
| unigram EWD | +0.11 / 0.90 | +0.26 / 0.90 |

The detectors are close to N(0, 1) on negatives. Unigram and EWD read slightly positive on human code. The calibrated cutoffs in `results/main/tables.md` use a normal fit to validation negatives (μ + 2.326σ).

## 7. Metrics the project brief asks for, and independent detection

Source: `results/main/setting_summary.json` (`scripts/main_experiment/analyze_setting.py`). Test split, 132 tasks. The TPR in brackets uses a 1%-FPR cutoff fitted on the validation negatives (μ + 2.326σ), so it is not tuned on test.

| Arm | Pass@1 | Syntax-error rate | Detector | What detection needs | Mean z | AUROC clean | AUROC renaming | AUROC all three |
|---|---|---|---|---|---|---|---|---|
| Unwatermarked | 59.1% | 0.0% | – | – | – | – | – | – |
| Green-Red δ=2 | 53.8% | 0.0% | original z | key only | 0.81 | 0.746 (0.21) | 0.679 (0.13) | 0.589 (0.11) |
| Green-Red δ=2 | | | EWD | model + prompt | 1.63 | 0.835 (0.31) | 0.719 (0.11) | 0.613 (0.06) |
| SWEET δ=2 | 56.1% | 0.0% | original SWEET | model + prompt | 2.26 | 0.507 (0.21) | 0.537 (0.07) | 0.521 (0.03) |
| SWEET δ=2 | | | EWD | model + prompt | 1.49 | 0.819 (0.29) | 0.706 (0.08) | 0.613 (0.04) |
| SWEET δ=3 | 52.3% | 1.5% | EWD | model + prompt | 1.94 | 0.854 (0.48) | 0.711 (0.16) | 0.619 (0.08) |
| SWEET + context-free δ=3 | 53.8% | 0.0% | plain z | key only | 1.01 | 0.750 (0.14) | 0.711 (0.09) | 0.627 (0.04) |
| SWEET + context-free δ=3 | | | EWD | model + prompt | 1.90 | 0.902 (0.30) | 0.805 (0.11) | 0.714 (0.07) |

- **Syntax errors are rare.** Only SWEET δ=3 produces any (2 of 132 completions fail `ast.parse`).
- **The brief asks for detection without the model or the prompt.** Only the key-only detectors meet that. With key-only detection, the context-free variant (0.750 clean, 0.627 after all three attacks) is no better than Green-Red (0.746, 0.589). The difference isn't significant: p = 0.89 clean and p = 0.26 after all three attacks (paired bootstrap).
- **The large gains need EWD, which re-runs the model on the prompt.** That is a real trade-off and has to be stated as one. A prompt-free EWD variant (the model re-run on the code alone) is implemented as `score.py --prompt-free-only` but wasn't run before the deadline.
- **The original SWEET z is large (mean 2.3) but its AUROC is near 0.5.** Too few HumanEval completions have ≥ 10 tokens above the entropy gate, and samples without enough scored tokens rank lowest.

## 8. Second model: Qwen2.5-Coder-1.5B-Instruct (partial)

Qwen uses its chat template with the function header pre-filled in the assistant turn. Raw completion understated Qwen (12/32 vs 19/32 on validation). Only the unwatermarked and Green-Red δ=2 arms finished before the deadline. Detection here is key-only (`scripts/main_experiment/keyonly_check.py`).

| Model | Arm | Pass@1 | Syntax-error rate | Mean z (key only) | AUROC clean (key only) | TPR @ cal. 1% cut |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B | Unwatermarked | 53.8% | 0.8% | – | – | – |
| Qwen2.5-Coder-1.5B | Green-Red δ=2 | 51.5% (p=0.74) | 0.8% | 0.58 | 0.751 | 0.18 (FPR 0.03) |
| Qwen2.5-Coder-1.5B | Human | 100.0% | 0.0% | – | – | – |
| OpenCoder-1.5B (same detector) | Unwatermarked | 59.1% | 0.0% | – | – | – |
| OpenCoder-1.5B (same detector) | Green-Red δ=2 | 53.8% (p=0.32) | 0.0% | 0.81 | 0.746 | 0.21 (FPR 0.03) |
| OpenCoder-1.5B (same detector) | Human | 100.0% | 0.0% | – | – | – |

These results are on the test split (132 tasks). Negatives are unwatermarked and human code, scored without attacks. p = exact McNemar test against unwatermarked.

## 9. Implemented but not run before the deadline

The code for each of these is committed and tested (`tests/test_main_experiment.py`), but none of them has results yet:

- **MBPP test (500 tasks)**, via `CWM_SETTING=opencoder-mbpp` / `qwen-mbpp` and `scripts/main_experiment/run_setting.sh`. Each task is converted to HumanEval format. 494 of 500 reference solutions pass in the sandbox; the other 6 are faulty MBPP references.
- **LLM-paraphrase attack** with Llama-3.1-8B-Instruct (4-bit MLX), via `scripts/main_experiment/paraphrase.py` / `run_paraphrase.sh`.
- **Prompt-free EWD** scores.
- **The remaining Qwen arms.**

Expected runtime on the M4 is about 12 h.

## Findings

1. **EWD detection is the largest and most reliable gain.** It adds +0.09 AUROC (Green-Red) and +0.31 AUROC (SWEET) on the same outputs, and it replicates on validation. The original SWEET detector is near chance on HumanEval because only about 30% of outputs have ≥ 10 tokens above the gate.
2. **Context-free (unigram) green lists help against renaming.** At δ = 3 they add +0.094 AUROC after renaming and +0.095 after all attacks vs the context-seeded list (test). The renaming gain replicates on validation; the combined-attack gain does not.
3. **At matched Pass@1 (53.8%),** SWEET + unigram δ3 + EWD beats Green-Red δ2 + EWD on clean (+0.067) and all-attack (+0.101) AUROC.
4. **Restricting the watermark to attack-invariant tokens hurts** (AUROC 0.66–0.68). Too few high-entropy tokens remain. This is a negative result.
5. **Robust detection of short code after combined attacks is still hard.** The best TPR @ 1% FPR is 0.106.
6. **The Green-Red baseline replicates on a second model.** On Qwen2.5-Coder-1.5B, key-only Green-Red δ=2 reaches AUROC 0.751 (OpenCoder: 0.746). Its Pass@1 cost is not significant (−2.3 points, p = 0.74; section 8).
7. **Model-free detection doesn't benefit.** With the key-only detector the context-free variant is no better than Green-Red. The improvements in findings 1–3 need the model and the prompt at detection time (section 7).

## Limitations

- One model (1.5B), one benchmark (HumanEval), one sample per task. Pass@1 CIs are about ±8 points.
- 32 validation tasks give noisy hyperparameter choices. The unigram variant was compared on test after the mask ablation failed. Validation supports the renaming result only.
- A fixed unigram green list is easier to estimate by an adversary who sees many outputs (Zhao et al. discuss this). Spoofing and key-recovery attacks are not evaluated.
- Renaming is conservative (it skips functions with comprehensions or lambdas). The LLM-paraphrase attack and MBPP are implemented but have no results yet (section 9).
- The best detectors need the model and the prompt, which the brief's "independent detection" goal rules out (section 7).
- The macOS sandbox is defense in depth for benchmark code, not a hardened jail.

## Reproduce

```bash
pip install -e ".[research,metrics,dev]"
bash scripts/main_experiment/run_stage1.sh          # base arms + SWEET sweep (validation)
bash scripts/main_experiment/run_stage2.sh 0.6      # chosen τ; see finish.sh for the final arm list
python scripts/main_experiment/score.py --human --files results/main/generations/*.jsonl
python scripts/main_experiment/analyze.py --scores results/main/all_scores.jsonl
python scripts/main_experiment/compare.py && python scripts/main_experiment/figures.py
```

Total runtime on an M4 MacBook (16 GB): about 6 h of generation plus 2 h of scoring.

![Trade-off](figures/fig_tradeoff.png)
![Robustness](figures/fig_robustness.png)
