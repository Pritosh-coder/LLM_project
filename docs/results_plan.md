# Results plan: what the final report needs

Mentor review of the results on main as of 2026-11-29 (#40–#48). The engineering is strong: sandbox, hashes, pinned revisions and paired designs. What would cost marks now is the **science**: small 40-task slices, mixed protocols across tables, a detector with very low power, and a GRPO pilot that did not change the policy. This plan fixes those, in priority order.

New tooling for this plan (PR adding this file):
- `detection/ewd.py`: entropy-weighted detection (Lu et al., ACL 2024)
- `evaluation/watermark_metrics.py`: `calibrate_threshold`, `evaluate_detection` (AUROC, coverage, TPR/FPR at a calibrated cutoff and at z = 4)
- `evaluation/statistics.py`: Wilson CIs, exact McNemar, paired and AUROC bootstrap, `null_diagnostics`

## 1. Diagnose the CodeTracer null first (1 hour, no GPU)
The MBPP cutoff z > 6.45 and a control at z = 7.8 cannot happen under a valid binomial null. Run `null_diagnostics` on the saved control z-scores (calibration + test controls), and report the empirical green fraction of the controls.
- **If the mean is ≫ 0:** the green-list definition is correlated with the model's own preferences, so γ ≠ 0.5 under the null. Either use the empirical γ from controls in the z-formula, or (better) make the green list depend only on the key and context, as in Green-Red.
- This is likely the single biggest reason detection power is low.

## 2. One main table, one protocol, full benchmarks
Every comparison in the report must use the **same** model, prompts, decoding, extraction and detector inputs. Run the full **HumanEval (164)** and **MBPP test (500)**, not 40-task slices.

| Arm | Generation | Detectors to report |
|---|---|---|
| Unwatermarked | base model | all (negatives) |
| Human | canonical / reference solutions | all (negatives) |
| Green-Red | δ = 2, γ = 0.5 | Green-Red, EWD |
| SWEET | threshold from step 3 | SWEET, EWD |
| CodeTracer SFT | head | its own detector |
| Ours (GRPO) | step 5 | its own detector, EWD |

Columns: Pass@1 (Wilson CI), ΔPass@1 vs unwatermarked (McNemar p), AUROC vs unwatermarked and vs human (bootstrap CI), TPR at 1% FPR (threshold calibrated on MBPP-train controls), coverage.

**Sample size:** calibrating at 1% FPR needs ≥ 100 negatives, and ≥ 300 for a stable cutoff (`calibrate_threshold(...)["stable"]`). Generate controls on MBPP train (374 tasks) for calibration.

**Sanity check:** compare unwatermarked Pass@1 with the published OpenCoder-1.5B-Instruct and Qwen2.5-Coder-1.5B-Instruct HumanEval/MBPP numbers. If ours is far lower, fix the prompt (chat template) or extraction **before** running anything else, since every Pass@1 comparison inherits the gap.

## 3. Choose the SWEET threshold properly
The current runs use 0.05 nats, which gates almost nothing, so SWEET ≈ Green-Red. Sweep {0.3, 0.6, 0.9, 1.2} on a validation split (#32). Pick the best AUROC with ΔPass@1 ≤ 2 points. Freeze it.

## 4. Cheap coverage win: EWD
40–60% of outputs abstain (< 20 scored positions). Re-score the **saved** traces with `detect_ewd`. It needs no new generation. Report coverage and AUROC side by side with the hard-gated detector, and try `min_scored_tokens` ∈ {10, 20}.

## 5. Make GRPO actually learn
In the pilot, after update 2 the held-out tokens were **identical** to the initial policy, and the mean bias change was 0.002. Reasons and fixes:
- **Sparse reward:** a thresholded detection reward is 0 for most rollouts (reward varied in only 4–5 of 10 groups). Use a **dense** reward, e.g. correctness-gated `sigmoid((z − z0)/s)` or the green fraction of eligible positions, so every group has variance.
- **Too few updates:** 2 batches × 2 Adam steps is not training. Run ≥ 200 steps on ≥ 100 MBPP-train tasks with G = 8. Plot reward, KL, Pass@1 and z on validation every 20 steps.
- **Check the gradient path:** confirm the policy's bias output changes the logits (a unit test that ∂logits/∂θ ≠ 0 at eligible positions).
- Keep the correctness gate, and watch for reward hacking (z ↑ but Pass@1 ↓ on validation).

A clear negative result ("GRPO with these rewards does not beat a fixed δ = 3") is acceptable **if** the training was long enough to be conclusive.

## 6. Robustness beyond Ruff
The main robustness table should include Ruff, comment removal, renaming, a composite of all three, and the LLM-refactor attack (#37), with semantic preservation measured in the sandbox. Report AUROC after the attack plus TPR at the *frozen* 1% FPR threshold.

## 7. Report hygiene
- One figure: Pass@1 (x) vs AUROC after the LLM refactor (y), one point per method, with error bars.
- State that the effective bias is δ / T with temperature T = 0.8.
- Cite all reused code (CodeTracer, human-eval) and AI-assisted tooling.
- **The report text must be written by the students** (course rule).
