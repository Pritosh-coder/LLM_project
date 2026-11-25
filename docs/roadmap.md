# Roadmap: from pipeline to paper-quality results

Mentor guidance (Adarshpandey31), 2026-11-25. Each task has a GitHub issue with acceptance tests. **Do the phases in order**: a later phase is meaningless if an earlier measurement is wrong.

## Where we are

| Area | Status |
|---|---|
| Green-Red generation and detection | ✅ correct (verified against simulation in #29) |
| SWEET gating and entropy replay | ✅ replay parity 40/40; ❌ threshold not chosen |
| Attacks: Ruff, comment removal, renaming | ✅ implemented; ❌ scoring tokenization mismatch (#29) |
| Functional correctness (Pass@1) | ❌ sandbox is a fail-closed stub |
| Detection metrics (`evaluate_detection`) | ❌ stub |
| Human-written negatives | ❌ not used |
| CodeTracer / proposed GRPO method | ❌ reward only |

## What the literature says we should add

| Paper | Key idea | What it means for us |
|---|---|---|
| SWEET, Lee et al., ACL 2024 ([2305.15060](https://arxiv.org/abs/2305.15060)) | Watermark and detect only tokens above an entropy threshold | Our main baseline. They **sweep** the threshold and report AUROC against **human-written** code. We must do both. |
| EWD, Lu et al., ACL 2024 ([2403.13485](https://arxiv.org/abs/2403.13485)) | Detection-only: weight each token by its entropy instead of a hard gate | **Cheap new baseline**: reuses our saved entropy traces, needs no new generation. |
| STONE, Kim et al., EACL Findings 2026 ([2502.18851](https://arxiv.org/abs/2502.18851)) | SWEET often watermarks syntax tokens (keywords, operators, delimiters), which breaks code; watermark only non-syntax tokens | **Cheap ablation**: add a syntax-token mask to SWEET and measure Pass@1 and robustness. |
| CodeTracer ([2508.11925](https://arxiv.org/abs/2508.11925)) | Frozen LLM, small policy picks where and what to bias; GRPO with execution and detectability rewards | Our proposed-method template. Read §3 (Gumbel top-k, reward design) before writing GRPO. |
| RoSeMary ([2502.02068](https://arxiv.org/abs/2502.02068)), RoCoMark ([2611.11399](https://arxiv.org/abs/2611.11399)) | LLM-based **functionality-preserving rewriting** is the attack that matters; report AUROC under it | Our LLM-refactoring attack is the headline robustness result, gated by the sandbox. |
| Disappearing Ink ([2507.05512](https://arxiv.org/abs/2507.05512)) | Obfuscation breaks n-gram watermarks in theory and in practice | Add an obfuscation-style attack (dead code, identifier noise) and an honest limitations section. |

## Phases

### Phase A: valid measurements (blocking)
- **A1** Tokenization fix and identity control (#29)
- **A2** Sandbox and Pass@1 (#30)
- **A3** Detection metrics with human-written negatives (#31)
- **A4** SWEET threshold sweep on a validation split (#32)

### Phase B: stronger baselines (cheap, reuse saved generations)
- **B1** EWD detector (#33)
- **B2** SWEET with a STONE-style syntax mask, ablation (#34)
- **B3** δ / γ sweep → Pass@1 vs AUROC Pareto plot (#35)

### Phase C: attack suite
- **C1** Attack-strength curves and composite attacks (#36)
- **C2** LLM refactoring attack, gated by the sandbox (#37)

### Phase D: proposed method
- **D1** Minimal GRPO loop on 10 MBPP tasks, then scale (#38)

### Phase E: reporting
- Bootstrap CIs over tasks; McNemar's test for paired Pass@1; TPR@1%FPR with the threshold from the validation split only.
- One Pareto figure: Pass@1 (x) vs AUROC after the LLM-refactor attack (y), one point per method.

## Testing rules for every PR
1. Every new metric gets a test against a **known answer**: a hand-computed example, sklearn, or a simulation with a known truth.
2. Every attack gets a **semantics test** once the sandbox exists: canonical HumanEval solutions still pass after the attack.
3. Every experiment script writes JSONL plus a summary, and is archived with `scripts/archive_results.py` before the Kaggle session ends.
4. A negative control (unwatermarked and human code) runs alongside every experiment.
