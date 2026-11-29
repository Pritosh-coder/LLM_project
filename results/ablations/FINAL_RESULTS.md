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

Held-out records: 160; distinct MBPP test prompts: 40.
Calibration status: provisional_or_unavailable.

| Method | Pass@1 | Adjusted AUROC | Detection rate |
|---|---:|---:|---:|
| ablation_correctness | 0.375 | 0.692 | N/A |
| ablation_detection | 0.375 | 0.691 | N/A |
| ablation_full | 0.375 | 0.691 | N/A |
| unwatermarked | 0.425 | 0.500 | N/A |

## Paired adaptive versus fixed SWEET bias 2

- correctness_difference: N/A; prompt-bootstrap 95% CI None.
- detection_difference: N/A; prompt-bootstrap 95% CI None.
- joint_difference: N/A; prompt-bootstrap 95% CI None.
- adjusted_score_difference: N/A; prompt-bootstrap 95% CI None.
- raw_auroc_difference: N/A; prompt-bootstrap 95% CI None.
- adjusted_auroc_difference: N/A; prompt-bootstrap 95% CI None.

## Matched-budget reward ablations

- correctness: complete; 80 rollouts; common development reward 0.606.
- detection: complete; 80 rollouts; common development reward 0.606.
- full: complete; 80 rollouts; common development reward 0.606.

## Calibration and statistical limits

Independent calibration controls: 0; FPR validation controls: 0.
AUROC and paired intervals resample distinct prompts, retaining all seeds of each sampled prompt.
The experiment is exploratory if the independent cohorts have fewer than 300 distinct prompts each.

## Stage status and limitations

- ablations: complete.
- benchmark: complete.
- calibration: skipped.
- main: complete.
- pilot: complete.
- preflight: complete.
- report: pending.

No superiority claim is made unless the paired interval excludes zero.
Unscorable outputs count as nondetections in overall metrics. Transformation failures are missing data.
A partial stage is not a complete experiment. HumanEval and multilingual evaluation were not required.
