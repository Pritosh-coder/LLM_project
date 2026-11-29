# Final experiment results

## Methodology

Frozen OpenCoder-1.5B with the pinned chat protocol, keyed half-vocabulary SWEET green sets, and entropy gating.
Adaptive GRPO changes watermark strength only. Candidate code is graded by the isolated WASI worker;
trusted host tests return verdicts. Detector scores use retokenized extracted source only.
Generation entropy is prompt-inclusive while detection entropy is source-only; token-context alignment is recorded per generation.
Matched methods share held-out prompts, seeds and decoding settings.
Adjusted evidence is empirically calibrated; its normalization is not guaranteed standard normal.

## Training and datasets

Selected checkpoint: main_best; policy SHA-256: 5cd29c33c291ede2e0929b9bee0934e9c0886ce4b696e854b54929cdcae8ffd5.
Pilot task IDs: [766, 701, 935, 860, 908, 963, 689, 698, 841, 692]; main task IDs: [906, 974, 690, 799, 819, 748, 801, 750, 964, 700, 710, 907, 823, 876, 969, 814, 944, 913, 635, 838].
Ablation task IDs: [747, 763, 844, 843, 758, 946, 810, 654, 864, 721]; selection IDs: [569, 521, 553, 512, 583, 577, 526, 537, 576, 579].
Development feasibility IDs: [551, 543, 556, 558, 578, 530, 570, 566, 573, 581, 562, 567, 560, 574, 544, 519, 548, 582, 541, 554, 572, 552, 550, 599, 557, 588, 523, 547, 534, 529].
Pilot optimizer updates: 4; main updates: 8.
The resolved configuration is in `config_resolved.yaml`.

## Held-out method comparison

Held-out records: 240; distinct MBPP test prompts: 40.
Calibration status: provisional_or_unavailable.

| Method | Pass@1 | Adjusted AUROC | Detection rate |
|---|---:|---:|---:|
| codetracer_latest | 0.375 | 0.461 | N/A |
| green_red | 0.375 | 0.803 | N/A |
| sweet_fixed:2 | 0.375 | 0.698 | N/A |
| sweet_initial | 0.400 | 0.714 | N/A |
| sweet_trained | 0.475 | 0.661 | N/A |
| unwatermarked | 0.400 | 0.500 | N/A |

## Paired adaptive versus fixed SWEET bias 2

- correctness_difference: 0.100; prompt-bootstrap 95% CI [0.025, 0.2].
- detection_difference: N/A; prompt-bootstrap 95% CI None.
- joint_difference: N/A; prompt-bootstrap 95% CI None.
- adjusted_score_difference: -0.496; prompt-bootstrap 95% CI [-1.0007268881489886, 0.032757132872855296].
- raw_auroc_difference: 0.006; prompt-bootstrap 95% CI [-0.10062499999999996, 0.12062499999999998].
- adjusted_auroc_difference: -0.037; prompt-bootstrap 95% CI [-0.15281250000000002, 0.08406250000000004].

## Matched-budget reward ablations

- No completed ablation measurements.

## Calibration and statistical limits

Independent calibration controls: 0; FPR validation controls: 0.
AUROC and paired intervals resample distinct prompts, retaining all seeds of each sampled prompt.
The experiment is exploratory if the independent cohorts have fewer than 300 distinct prompts each.

## Stage status and limitations

- ablations: pending.
- benchmark: complete.
- calibration: skipped.
- main: complete.
- pilot: complete.
- preflight: complete.
- report: pending.

No superiority claim is made unless the paired interval excludes zero.
Unscorable outputs count as nondetections in overall metrics. Transformation failures are missing data.
A partial stage is not a complete experiment. HumanEval and multilingual evaluation were not required.
