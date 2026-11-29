# Final steps for Pritosh (submission day)

Do these in order. Everything you need is already in the repository; nothing else is pending. Full details are in `docs/SUBMISSION.md`.

## 1. Merge the code (about 10 minutes)

1. Open PR #49 (EWD detector, metrics and statistics toolkit) and click **Merge**.
2. Open PR #51 (unified HumanEval experiment). If its base still says `feature/evaluation-toolkit`, click **Edit** next to the title and change the base to `main`. Then click **Merge**.
3. PR #50 (adaptive SWEET GRPO): merge it only if you will report its results. Otherwise leave it open and call it ongoing work in the report.

## 2. Check that `main` works (about 5 minutes)

```bash
git checkout main && git pull
pip install -e ".[research,metrics,dev]"
pytest -q
ruff check .
```

All tests should pass. If a test fails, don't submit a broken `main`: revert the last merge and submit with only #49 merged.

## 3. Tag the submitted version

```bash
git tag -a submission-v1 -m "Course submission"
git push origin submission-v1
```

Put the repository link and the tag `submission-v1` in the submission form.

## 4. Write the report yourselves (most of the remaining time)

The course does not allow AI-written reports, so the text must be your own. Take the numbers from `docs/experiments/main-humaneval-results.md` and use the figures in `docs/experiments/figures/` (`fig_tradeoff.png`, `fig_robustness.png`). Suggested sections (the doc's section numbers are in brackets):

1. **Problem:** why Green-Red breaks code, and SWEET, ACW and CodeTracer.
2. **Approach:**
   - EWD detection (entropy-weighted z-score);
   - the context-free green list;
   - the attack-invariant token mask, which is a negative ablation;
   - GRPO, if #50 is merged.
3. **Setup:** OpenCoder-1.5B, HumanEval with a 32/132 validation/test split, sandboxed grading, and three attacks.
4. **Results:**
   - main table (section 2);
   - robustness (section 3);
   - significance tests (section 4);
   - the brief's metrics: Pass@1, syntax-error rate, mean z, AUROC (section 7);
   - Qwen2.5-Coder (section 8).
5. **Ablations:** SWEET τ sweep, δ = 2 vs δ = 3, and the token masks.
6. **Limitations.** Say these plainly:
   - the best detectors (EWD) need the model and the prompt; with only the key, the context-free variant is no better than Green-Red (section 7);
   - only one benchmark has full results;
   - Qwen covers only two arms;
   - MBPP, the LLM-paraphrase attack and prompt-free EWD are implemented but not run (section 9). Call them future work.

Headline numbers (test set, 132 tasks):

| Result | Number |
|---|---|
| Best configuration | SWEET + context-free green list, δ=3, EWD detector |
| Best configuration, AUROC | 0.902 clean, 0.805 after renaming, 0.714 after all three attacks |
| Best configuration, Pass@1 | 53.8% (unwatermarked: 59.1%; drop not significant) |
| EWD vs original detector | +0.31 AUROC for SWEET, +0.09 for Green-Red (p < 0.001) |
| Context-free vs context-seeded (δ=3) | +0.094 AUROC after renaming (p < 0.01), +0.095 after all three (p < 0.001); see section 4 |
| Syntax-error rate | 0% for every arm except SWEET δ=3 (1.5%) |
| Qwen2.5-Coder, Green-Red δ=2 (key only) | AUROC 0.751; Pass@1 51.5% vs 53.8% (p = 0.74) |

## 5. AI-use declaration (required)

Add a sentence like this to the report, in your own words and in the form the course asks for:

> The evaluation code in PRs #49 and #51 (EWD detector, statistics toolkit, macOS sandbox, `scripts/main_experiment/`) was written with AI assistance (Claude Code). The report text is our own.

## 6. Last check before you press submit

- [ ] #49 and #51 are merged, and `pytest -q` passes on `main`.
- [ ] Every number in the report matches `docs/experiments/main-humaneval-results.md`.
- [ ] Both figures are in the report with captions.
- [ ] Each Hugging Face checkpoint link opens (see `docs/reproducibility.md`).
- [ ] The report has a limitations section and the AI-use declaration.
- [ ] The tag `submission-v1` is pushed, and the repository link and tag are in the submission form.
