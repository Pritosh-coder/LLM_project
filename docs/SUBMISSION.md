# How to finalise and submit

This is a checklist for the team. It maps each deliverable in the project brief to what is in this repository and lists the steps still to do. The write-up itself must be written by the team (the course does not allow GenAI-written reports).

## 1. Merge the open pull requests (in this order)

1. **#49 – EWD detector, metrics and statistics toolkit** (`feature/evaluation-toolkit`). Merge it into `main`.
2. **#51 – unified HumanEval experiment** (`experiment/main-humaneval`). It is stacked on #49. Once #49 is merged, change #51's base to `main` (GitHub does this automatically if the #49 branch is deleted), then merge it.
3. **#50 – adaptive SWEET GRPO.** This one is the team's decision. Merge it only if its results go in the write-up; otherwise leave it open and say in the write-up that it is ongoing work.

After merging, check locally:

```bash
git checkout main && git pull
pip install -e ".[research,metrics,dev]"
pytest -q            # expect all tests to pass
ruff check .
```

Then tag the submitted version so the graders see a fixed snapshot:

```bash
git tag -a submission-v1 -m "Course submission"
git push origin submission-v1
```

## 2. Deliverables in the brief and where they are

| Brief deliverable | Where it is | Status |
|---|---|---|
| Working code: watermark generation, training loop, detection | `src/code_watermarking/` (watermark, detection, evaluation, utils), `scripts/main_experiment/`, GRPO scripts (`scripts/grpo_*`) | Done |
| Reproducible evaluation scripts for HumanEval and MBPP | HumanEval: `scripts/main_experiment/run_stage*.sh`, `score.py`, `analyze.py`. MBPP: `CWM_SETTING=opencoder-mbpp scripts/main_experiment/run_setting.sh opencoder-mbpp` | HumanEval run done. MBPP is implemented and tested but has no results yet (about 5 h per model on an M4) |
| Trained policy checkpoints on Hugging Face, documented | Checkpoint provenance and download docs from #46–#48 (`docs/reproducibility.md`, `docs/experiments.md`) | Check that the HF link and checksums in those docs are current |
| Research write-up (problem, approach, results, ablations) | **To be written by the team.** Use the numbers in `docs/experiments/main-humaneval-results.md` and the figures in `docs/experiments/figures/` | Not started (team) |

## 3. Metrics in the brief and where each number comes from

| Brief metric | Source |
|---|---|
| Pass@1 | Section 2 and section 7 of `docs/experiments/main-humaneval-results.md` |
| Syntax-error rate (`ast.parse`) | Section 7 |
| Z-score | Section 7 (mean z per detector); null checks in section 6 |
| AUROC vs human / unwatermarked | Sections 2, 3 and 7 |
| Robustness: auto-format, renaming, comment stripping | Section 3 (Ruff format, renaming, comment removal, all three) |
| Robustness: LLM paraphrasing | Implemented (`scripts/main_experiment/paraphrase.py`, Llama-3.1-8B). **No results yet; list it as future work.** |
| HumanEvalPack (multilingual) | Pilot from #43 (`docs/experiments.md`) |

## 4. Suggested write-up structure

The section numbers in brackets point to the matching parts of `docs/experiments/main-humaneval-results.md`.

1. **Problem and background:** Green-Red, SWEET, ACW and CodeTracer.
2. **Approach:**
   - EWD detection (entropy-weighted z-score);
   - the context-free green list;
   - the attack-invariant token mask, which is the negative ablation;
   - the GRPO policy work, if #50 is included.
3. **Setup:** model, decoding, validation/test split, sandboxed grading and attacks (Setup and Methods sections).
4. **Results:** main table, robustness, paired significance tests and the brief's metrics (sections 2–4 and 7).
5. **Ablations:** SWEET threshold sweep, δ = 2 vs 3, and the token masks (sections 1 and 2).
6. **Limitations and honest negatives:**
   - the best detectors need the model and the prompt (section 7);
   - only one benchmark has full results;
   - the second model is partial (section 8);
   - LLM paraphrase and MBPP are not yet run (section 9).

## 5. AI-use declaration (required)

The code and analysis in #49 and #51 (`src/code_watermarking/detection/ewd.py`, `src/code_watermarking/evaluation/`, `src/code_watermarking/utils/macos_sandbox.py`, `scripts/main_experiment/`) were written with AI assistance (Claude Code), and every such file says so in its docstring. Declare this in the write-up's acknowledgements or contribution statement in the form the course requires. The write-up prose must be the team's own.

## 6. Final checks before you press submit

- [ ] #49 and #51 are merged. `pytest -q` and `ruff check .` pass on `main`.
- [ ] Every number in the write-up appears in `docs/experiments/main-humaneval-results.md` or `docs/experiments/main_results/`.
- [ ] Figures `fig_tradeoff.png` and `fig_robustness.png` are in the write-up with captions.
- [ ] Each Hugging Face checkpoint link opens and matches its documented checksum.
- [ ] The write-up has a limitations section and the AI-use declaration.
- [ ] The tag `submission-v1` is pushed, and the repository link plus that tag go into the submission form.
