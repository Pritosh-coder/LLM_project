# Who Wrote This Code? Pushing the Limits of Code Watermarking

IIT Delhi · Trustworthy LLMs · CodeTracer experiment report

## Setup

We compared unwatermarked OpenCoder-1.5B-Instruct with the same model using a supervised CodeTracer watermark head. The frozen model revision was `6d857a7e2ea67aa49af9deb80bad1eb460246b9d`. The head trained on 48 MBPP-Train tasks with 12 validation tasks. Epoch 3 had the lowest validation loss (3.8318). Both arms used matched prompts and sampling settings within each comparison. [Upstream CodeTracer](https://github.com/TimeLovercc/CodeTracer/tree/b36003c1bfd4250127561a1f6f94e7240827a7c0)

## Correctness and detection

| Outcome | Unwatermarked | CodeTracer SFT |
|---|---:|---:|
| MBPP-Test functional pass rate, 90 boundary-matched tasks | 28/90 (31.1%) | 28/90 (31.1%) |
| MBPP-Test detector coverage, 100 completions per arm | 46/100 | 40/100 |
| MBPP-Test detections at the frozen cutoff, among scorable completions | 1/46 | 2/40 |
| HumanEval/53–92 functional Pass@1 | 27/40 (67.5%) | 24/40 (60.0%) |
| HumanEval/53–92 detector coverage | 25/40 (62.5%) | 28/40 (70.0%) |

The HumanEval detector achieved **AUROC 0.795 on 53 scorable completions**. Coverage requires at least 20 scored positions. No cutoff was calibrated for HumanEval. The paired correctness difference was −7.5 percentage points for CodeTracer. Five tasks passed only in the unwatermarked arm and two passed only in CodeTracer (two-sided exact McNemar p = 0.453). The sample leaves the correctness effect uncertain. [HumanEval provenance](https://github.com/Pritosh-coder/LLM_project/pull/41)

For MBPP, the strict cutoff was z > 6.454972243679028, calibrated on 100 separate train-split controls with 36 scorable outputs. Source-text scoring preserved all threshold decisions from the sampled-token analysis. Both detected CodeTracer outputs failed their functional tests. [MBPP protocol and results](https://github.com/Pritosh-coder/LLM_project/blob/c414ea09a54d63b404471c0d4065eedbe6a27097/docs/experiments/mbpp-test100-sft.md)

## Ruff robustness

Ruff changed 82 of 94 control solutions and 81 of 94 CodeTracer solutions with exact extraction boundaries. Control detections stayed at one and CodeTracer detections went from two to one. All 47 changed solutions selected because they had passed the original functional tests passed after formatting (24 controls and 23 CodeTracer). This subset had zero detections before formatting, so retention among functionally correct detections is unestimated. [Ruff results and artifacts](https://github.com/Pritosh-coder/LLM_project/blob/c414ea09a54d63b404471c0d4065eedbe6a27097/docs/experiments/mbpp-test100-sft.md)

## Qwen Green-Red follow-up

Qwen2.5-Coder-1.5B-Instruct (revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`) generated one completion per arm on HumanEval/53–92. Both arms used raw prompt prefixes, seed 42, temperature 0.8 and a 128-token cap. The Green-Red arm used a greenlist ratio of 0.5 and logit bias 2.

| Outcome | Unwatermarked | Green-Red |
|---|---:|---:|
| Functional Pass@1 | 19/40 (47.5%) | 13/40 (32.5%) |
| Syntax errors | 3/40 | 1/40 |
| Mean detection z-score | −0.454 | +1.328 |

The paired correctness difference was −15 percentage points for Green-Red. Both arms passed on 11 tasks. Eight passed only without watermarking and two passed only with Green-Red (two-sided exact McNemar p = 0.109). The HPC log reported no transport errors. Scoring used the same function-boundary extraction as the OpenCoder follow-up.

The detector achieved AUROC 0.756 on all 80 saved completion token sequences. Green-Red scored higher on 32 pairs, tied on two and scored lower on six. This experiment used saved generation tokens. The OpenCoder CodeTracer experiment used extracted source text and reported AUROC for its scorable subset. The model, watermark method and detection protocol all differ.

Artifacts are `qwen_humaneval_followup40.zip`, `qwen_humaneval_followup40_detection.zip` and the HPC verdicts in `qwen-humaneval-followup40.9lJixQ/results.jsonl`.

## HumanEvalPack multilingual pilot

Qwen2.5-Coder-1.5B-Instruct used the same pinned model and Green-Red configuration as the HumanEval follow-up. We generated one completion per arm on tasks 0–2 in Python, Java and JavaScript at dataset revision `9a41762f73a8cb23bb5811b73d5aab164efcf378`.

| Language | Unwatermarked Pass@1 | Green-Red Pass@1 |
|---|---:|---:|
| Python | 1/3 | 2/3 |
| Java | 3/3 | 2/3 |
| JavaScript | 1/3 | 1/3 |
| Total | 5/9 | 5/9 |

Incomplete bodies count in the denominator. They affected Java/1 in the Green-Red arm and JavaScript/1 in both arms. The aggregate scores tie on this nine-task smoke sample. The sample leaves the effect by language uncertain.

All nine canonical reference cases passed runtime checks. Java and JavaScript used Temurin 17.0.21.1 and Node.js 22.23.5 in separate Apptainer images. Each host-verdict runner then passed three canonical cases and four behavioral checks covering a correct return, a wrong return, an early exit and a timeout. The JavaScript host fixture compared `truncateNumber(123.456)` with `0.456`, making the intended input and tolerance check explicit.

Generation archives are `qwen_humanevalpack_python_smoke3.zip` and `qwen_humanevalpack_java_js_smoke3.zip`. HPC verdicts are in `qwen-humanevalpack-python.f2conn/results.jsonl` and `qwen-humanevalpack-java-js.5vjN7L/results.jsonl`.

## GRPO watermark-strength pilot

A linear policy on OpenCoder's last hidden state sampled the logit bias at positions eligible under the entropy gate and frozen CodeTracer SFT switch. The first and second on-policy training batches used the same ten MBPP train tasks, with four and eight rollouts per task respectively. The rewards combined correctness-gated original detection and correctness-gated post-Ruff detection. Two clipped Adam steps were run per batch. Batch 2 started at the first checkpoint with fresh optimizer moments. Reward varied within 4/10 groups in batch 1 and 5/10 in batch 2.

On ten MBPP validation tasks, the first checkpoint and initial policy both passed 5/10, with all five passing solutions retaining correctness after Ruff. On 40 matched MBPP test tasks excluded from the earlier 100-task evaluation, the second checkpoint and initial policy generated identical token sequences for every task.

| Held-out metric | Initial | After update 2 |
|---|---:|---:|
| Original Pass@1 | 11/40 | 11/40 |
| Ruff Pass@1 | 11/40 | 11/40 |
| Original passes retained after Ruff | 11/11 | 11/11 |
| Original Z-score coverage | 23/40 | 23/40 |
| Ruff Z-score coverage | 22/40 | 22/40 |
| Passing pairs with Z-scores before and after Ruff | 6/11 | 6/11 |
| Mean paired Z-score change after Ruff | +0.075 | +0.075 |

Three unresolved solution boundaries per arm count in the Pass@1 denominator. All 160 verdicts were matched to candidate source hashes. The two-batch pilot showed no effect on held-out generations at these settings. The paired watermark change describes formatting effects on the six passing pairs with both scores.

### Held-out artifact hashes

- Rollout ZIP SHA-256 `f6c7b4244ddba17b3d5675dce39e97da90c978a7d9bc37ddf9d63dfa5e66c41a`
- HPC verdict JSONL SHA-256 `0e72e2f1ca377e2d70570934eb3ba4e4c38f420e26880237efa90525f245fbcb`

### Fixed-bias and learning-rate sensitivity

In a fresh 40-task MBPP test comparison, fixed bias 0, 1.5 and 3.0 achieved 13/40, 12/40 and 14/40 original Pass@1. Ruff retained every pass. The bias 3.0 arm gained three passes and lost two compared with bias 0. On the four scorable matched pairs that passed both original and Ruff tests in both arms, the mean post-Ruff Z-score gain was +0.785. [Fixed-bias results](grpo-mbpp-fixed-bias-test40.md)

A training-only sweep repeated batch two with learning rates from `1e-5` to `3e-3`. It selected `3e-4` under preset KL and clipping limits. On a separate 40-task MBPP test cohort, the current checkpoint, larger update and fixed bias 3.0 all passed the same 23 tasks, before and after Ruff. The larger update changed one extracted solution, which failed in all arms, and had identical post-Ruff Z-scores to the current checkpoint across 11 scorable matched passing pairs. Fixed bias 3.0 increased mean post-Ruff Z-score by +0.440 across 10 scorable matched passing pairs. [Learning-rate results](grpo-mbpp-lr-test40.md)

## Interpretation and reproducibility

The HumanEval follow-up shows score separation for the scorable subset. Abstention is common, and the MBPP cutoff yielded few positive detections. Report coverage alongside AUROC and preserve each benchmark's functional denominator.

HumanEval detection archive SHA-256 is `333ee25ea57c43783f277daf216aeaccebdd059ab42c37f3be12445b4b26579a`. The sandbox configuration, 164/164 canonical verification, pilot timeout retest and follow-up result path are recorded in the draft PR. Results cover supervised CodeTracer on OpenCoder and Green-Red on Qwen. A larger multilingual HumanEvalPack evaluation and GRPO training beyond the two-batch pilot remain pending. [Validation and artifacts](https://github.com/Pritosh-coder/LLM_project/pull/41)
