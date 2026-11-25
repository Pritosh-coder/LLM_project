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

## Interpretation and reproducibility

The HumanEval follow-up shows score separation for the scorable subset. Abstention is common, and the MBPP cutoff yielded few positive detections. Report coverage alongside AUROC and preserve each benchmark's functional denominator.

HumanEval detection archive SHA-256 is `333ee25ea57c43783f277daf216aeaccebdd059ab42c37f3be12445b4b26579a`. The sandbox configuration, 164/164 canonical verification, pilot timeout retest and follow-up result path are recorded in the draft PR. Results cover supervised CodeTracer on OpenCoder. Full GRPO, Qwen and multilingual HumanEvalPack comparisons are outside the completed runs. [Validation and artifacts](https://github.com/Pritosh-coder/LLM_project/pull/41)
