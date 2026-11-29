# Results across models and benchmarks (test split of each)

Test tasks: OpenCoder / HumanEval 132. τ = 0.6 frozen from the OpenCoder/HumanEval validation sweep.

## Functionality: Pass@1 and syntax-error rate

| Arm | OpenCoder / HumanEval |
|---|---|
| Unwatermarked | 59.1%, syntax err 0.0% |
| Green-Red δ=2 | 53.8% (p=0.32), syntax err 0.0% |
| SWEET δ=2 | 56.1% (p=0.61), syntax err 0.0% |
| SWEET δ=3 | 52.3% (p=0.18), syntax err 1.5% |
| SWEET + context-free δ=3 | 53.8% (p=0.26), syntax err 0.0% |
| Human | 100.0%, syntax err 0.0% |

p = exact McNemar test against unwatermarked on the same tasks.

## OpenCoder / HumanEval: AUROC (TPR at calibrated 1% FPR) by attack

| Detector | needs | mean z | clean | Ruff format | comments removed | renaming | all three |
|---|---|---|---|---|---|---|---|
| Green-Red, original z | key only | 0.81 | 0.746 (0.21) | 0.679 (0.14) | 0.720 (0.20) | 0.679 (0.13) | 0.589 (0.11) |
| Green-Red, EWD | model + prompt | 1.63 | 0.835 (0.31) | 0.789 (0.15) | 0.817 (0.29) | 0.719 (0.11) | 0.613 (0.06) |
| SWEET δ2, original | model + prompt | 2.26 | 0.507 (0.21) | 0.514 (0.14) | 0.498 (0.17) | 0.537 (0.07) | 0.521 (0.03) |
| SWEET δ2, EWD | model + prompt | 1.49 | 0.819 (0.29) | 0.779 (0.15) | 0.800 (0.25) | 0.706 (0.08) | 0.613 (0.04) |
| SWEET δ3, EWD | model + prompt | 1.94 | 0.854 (0.48) | 0.806 (0.28) | 0.830 (0.45) | 0.711 (0.16) | 0.619 (0.08) |
| Context-free δ3, plain z | key only | 1.01 | 0.750 (0.14) | 0.687 (0.07) | 0.738 (0.14) | 0.711 (0.09) | 0.627 (0.04) |
| Context-free δ3, EWD | model + prompt | 1.90 | 0.902 (0.30) | 0.835 (0.17) | 0.888 (0.26) | 0.805 (0.11) | 0.714 (0.07) |

## Paired task-level bootstrap of ΔAUROC (2000 resamples)

| Setting | A − B | attack | Δ AUROC [95% CI] | p |
|---|---|---|---|---|
| OpenCoder / HumanEval | Green-Red, EWD − Green-Red, original z | clean | +0.089 [+0.057, +0.121] | 0.000 |
| OpenCoder / HumanEval | Green-Red, EWD − Green-Red, original z | Ruff format | +0.111 [+0.072, +0.150] | 0.000 |
| OpenCoder / HumanEval | Green-Red, EWD − Green-Red, original z | comments removed | +0.096 [+0.063, +0.128] | 0.000 |
| OpenCoder / HumanEval | Green-Red, EWD − Green-Red, original z | renaming | +0.040 [-0.000, +0.079] | 0.054 |
| OpenCoder / HumanEval | Green-Red, EWD − Green-Red, original z | all three | +0.024 [-0.020, +0.067] | 0.272 |
| OpenCoder / HumanEval | SWEET δ2, EWD − SWEET δ2, original | clean | +0.312 [+0.263, +0.364] | 0.000 |
| OpenCoder / HumanEval | SWEET δ2, EWD − SWEET δ2, original | Ruff format | +0.265 [+0.216, +0.316] | 0.000 |
| OpenCoder / HumanEval | SWEET δ2, EWD − SWEET δ2, original | comments removed | +0.302 [+0.256, +0.351] | 0.000 |
| OpenCoder / HumanEval | SWEET δ2, EWD − SWEET δ2, original | renaming | +0.169 [+0.108, +0.230] | 0.000 |
| OpenCoder / HumanEval | SWEET δ2, EWD − SWEET δ2, original | all three | +0.092 [+0.033, +0.148] | 0.001 |
| OpenCoder / HumanEval | Context-free δ3, EWD − SWEET δ3, EWD | clean | +0.048 [+0.002, +0.097] | 0.041 |
| OpenCoder / HumanEval | Context-free δ3, EWD − SWEET δ3, EWD | Ruff format | +0.029 [-0.020, +0.082] | 0.262 |
| OpenCoder / HumanEval | Context-free δ3, EWD − SWEET δ3, EWD | comments removed | +0.058 [+0.006, +0.114] | 0.030 |
| OpenCoder / HumanEval | Context-free δ3, EWD − SWEET δ3, EWD | renaming | +0.094 [+0.040, +0.154] | 0.002 |
| OpenCoder / HumanEval | Context-free δ3, EWD − SWEET δ3, EWD | all three | +0.095 [+0.038, +0.153] | 0.003 |
| OpenCoder / HumanEval | Context-free δ3, EWD − Green-Red, EWD | clean | +0.067 [+0.022, +0.114] | 0.004 |
| OpenCoder / HumanEval | Context-free δ3, EWD − Green-Red, EWD | Ruff format | +0.046 [-0.003, +0.096] | 0.072 |
| OpenCoder / HumanEval | Context-free δ3, EWD − Green-Red, EWD | comments removed | +0.071 [+0.024, +0.119] | 0.004 |
| OpenCoder / HumanEval | Context-free δ3, EWD − Green-Red, EWD | renaming | +0.086 [+0.029, +0.141] | 0.001 |
| OpenCoder / HumanEval | Context-free δ3, EWD − Green-Red, EWD | all three | +0.101 [+0.045, +0.157] | 0.000 |
| OpenCoder / HumanEval | Context-free δ3, plain z − Green-Red, original z | clean | +0.005 [-0.051, +0.059] | 0.889 |
| OpenCoder / HumanEval | Context-free δ3, plain z − Green-Red, original z | Ruff format | +0.008 [-0.052, +0.068] | 0.775 |
| OpenCoder / HumanEval | Context-free δ3, plain z − Green-Red, original z | comments removed | +0.018 [-0.041, +0.074] | 0.547 |
| OpenCoder / HumanEval | Context-free δ3, plain z − Green-Red, original z | renaming | +0.032 [-0.034, +0.092] | 0.324 |
| OpenCoder / HumanEval | Context-free δ3, plain z − Green-Red, original z | all three | +0.038 [-0.028, +0.104] | 0.258 |
