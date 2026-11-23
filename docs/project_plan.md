# Project plan

**Goal.** Build and evaluate a code watermark that (1) keeps generated code working, (2) is statistically detectable from the code alone, and (3) survives formatting, renaming, comment stripping and LLM refactoring. Start from the CodeTracer baseline and improve on it.

**Team.** Pritosh-coder (baseline, datasets, sandbox, detection, metrics) and Uthith1233 (generation, robustness transforms, policy training). Mentor and reviewer: Adarshpandey31.

Related docs: [team guide](team_guide.md) (lanes and workflow) · [pipeline flow](pipeline.md) · [metrics](metrics.md) · [baseline reproduction](baseline_reproduction.md) · [experiments](experiments.md) · [reproducibility](reproducibility.md)

## Research questions

1. **RQ1: Baseline.** How do Green-Red, SWEET and CodeTracer trade pass@1 against detectability (AUROC, TPR@1%FPR) on HumanEval and MBPP?
2. **RQ2: Robustness.** How much detectability does each method lose after black/ruff, identifier renaming, comment stripping and LLM refactoring?
3. **RQ3: Proposed method.** Does adding a refactoring-robustness reward to CodeTracer-style GRPO training raise post-attack AUROC without lowering pass@1?
4. **RQ4: Transfer.** Do the results hold on Java and JavaScript (HumanEvalPack) and on a second model (Qwen2.5-Coder-1.5B)?

## Phases and milestones

Each phase is done when its outputs are merged to `main` with tests, reviewed by the other student and the mentor.

| Week | Phase | Pritosh | Uthith | Exit criterion |
| --- | --- | --- | --- | --- |
| 1 | Setup | Pin datasets ✅, pin upstream ✅, dataset loaders + 20-task smoke set | `green_tokens` + agree on the detection interface; `formatting.py` | Both environments pass `pytest`; interface written in `configs/watermark.yaml` |
| 2 | Green-Red end to end | Detector + z-score on real outputs; sandbox design | Green-Red `LogitsProcessor`; `comment_removal.py` | Sanity checks 1–2 in [pipeline.md](pipeline.md) pass on the smoke set |
| 3 | Baselines | Sandbox + pass@1; `watermark_metrics.py` | SWEET gating; `variable_renaming.py`; `evaluate_robustness.py` | Table 1 filled for unwatermarked / Green-Red / SWEET on the smoke set |
| 4 | Full benchmark + training | Full HumanEval + MBPP runs; `robustness_metrics.py`; Table 2 | GRPO policy training on MBPP-train (our CodeTracer reproduction) | CodeTracer row in Table 1; Table 2 for the baselines |
| 5 | Proposed method | Ablation runner; Qwen + HumanEvalPack runs | Robustness reward; `llm_refactoring.py` | Tables 1–4 complete, 3 seeds |
| 6 | Wrap-up | Figures; repo shared with TA `tkarthikeyan132` | Push checkpoints to Hugging Face with revision | ACL-format report written **by the students**; code and README reproducible |

## Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| No public CodeTracer checkpoint ([confirmed](baseline_reproduction.md)) | Train our own with the upstream recipe; if compute runs short, report Green-Red and SWEET as the main baselines and CodeTracer on MBPP only |
| GPU time is limited | 1.5B models only; LoRA for the policy; smoke set for every iteration; full runs only for final tables |
| Llama-3.1-8B access delayed or too large | 4-bit quantization, or a smaller instruct model for refactoring; document the swap |
| Detector mismatch (z ≈ 0 on watermarked code) | Shared `green_tokens` function plus sanity checks before any large run |
| Executing generated code is unsafe | Docker with no network and CPU/memory/time limits; until then, report syntax validity only |
| Proposed method does not help | Still report it; analyse why with the ablations (negative results are graded) |

## Deliverables (from the brief)

- [ ] Working code: generation, training loop, detection pipeline, reproducible HumanEval/MBPP evaluation scripts
- [ ] Trained policy weights on Hugging Face, documented with a revision
- [ ] Report in ACL format: problem, method, results, ablations, negative results, citations for all reused code
- [ ] GitHub repo shared with the consulting TA before the deadline
