# Final matched MBPP results

The independent evaluation used 40 previously unused MBPP test tasks, six methods, 240 generated programs, and 960 transformation evaluations. Training produced 240 rollouts and 12 optimizer updates. The final 40 task IDs exclude all 100 tasks from the earlier partial benchmark. `scripts/verify_final_artifacts.py` recalculates the table from committed records and `benchmark/robustness_results.csv`.

| Method | Functional correctness | Clean adjusted AUROC | Mean attack AUROC | Worst attack AUROC |
| --- | ---: | ---: | ---: | ---: |
| Unwatermarked | 40.0% | 0.5000 | 0.5000 | 0.5000 |
| Green-Red | 37.5% | 0.8034 | 0.7569 | 0.7359 |
| CodeTracer GRPO | 37.5% | 0.4606 | 0.4673 | 0.4497 |
| SWEET fixed strength 2 | 37.5% | 0.6978 | 0.6635 | 0.6444 |
| Adaptive SWEET initial | 40.0% | 0.7141 | 0.6777 | 0.6509 |
| Adaptive SWEET trained | 47.5% | 0.6613 | 0.6416 | 0.6350 |

The trained policy has the highest observed correctness. Relative to fixed SWEET, four tasks pass only for trained adaptive SWEET and none only for fixed SWEET; exact two-sided McNemar p = 0.125. The pipeline's prompt-bootstrap correctness-difference 95% interval is [0.025, 0.200], but the exact paired test does not support a conventional significance claim. The adjusted AUROC difference (trained minus fixed) is -0.0366, with bootstrap 95% interval [-0.1528, 0.0841]. Green-Red has the strongest absolute clean and post-attack discrimination here.

Ruff and Black produced identical transformed source for every final record, so those outcomes are not independent attack effects. Comment removal and variable renaming are the other attacks. No independent calibration or false-positive validation cohort was available: **TPR at verified 1% FPR is unavailable**. Matched-budget reward ablations remain pending. This 40-problem evaluation follows only 12 policy updates and does not establish overall superiority or broad generalization.

Artifacts: [benchmark table](../results/final/benchmark/final_benchmark.csv), [robustness table](../results/final/benchmark/robustness_results.csv), [confidence intervals](../results/final/benchmark/confidence_intervals.csv), [paired comparisons](../results/final/benchmark/paired_comparisons.csv), [cohort](../results/final/benchmark/cohort.json), [verification](../results/final/verification.json), [method figure](../results/final/figures/final_method_comparison.png), and [attack figure](../results/final/figures/robustness_transformations.png). Original generated report, all figures, and all records remain in `results/final/`.
