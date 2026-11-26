# GRPO learning-rate sensitivity on 40 held-out MBPP tasks

The current checkpoint used a batch-two learning rate of `1e-5`. The larger update reused the batch-two behavior checkpoint, rollouts, rewards and two Adam steps. A training-only sweep selected `3e-4`, the largest tested rate that improved training loss while keeping mean decision KL from the behavior policy at or below 0.02 and the fraction of observed ratios outside the clipping interval at or below 25% at each step. The mean absolute same-noise bias change from the behavior policy was 0.0022 for the current update and 0.0489 for the larger update.

The final comparison used 40 fresh MBPP test tasks after excluding 180 previously evaluated tasks. The three arms shared prompts and seeds. The fixed-bias arm applied a logit bias of 3.0 at the same type of eligible positions, using the base-model entropy gate and frozen CodeTracer switch. All 240 original and Ruff verdicts matched their source hashes.

| Metric | Current GRPO | Larger GRPO update | Fixed bias 3.0 |
|---|---:|---:|---:|
| Original Pass@1 | 23/40 | 23/40 | 23/40 |
| Ruff Pass@1 | 23/40 | 23/40 | 23/40 |
| Original passes retained after Ruff | 23/23 | 23/23 | 23/23 |
| Original Z-score coverage | 17/40 | 17/40 | 17/40 |
| Post-Ruff Z-score coverage | 18/40 | 18/40 | 18/40 |
| Token sequences changed vs. current GRPO | 0/40 | 4/40 | 36/40 |
| Extracted original solutions changed vs. current GRPO | 0/40 | 1/40 | 17/40 |

All three arms passed the same 23 tasks. The larger update changed the extracted solution on MBPP/470, which failed in all arms. The larger update's post-Ruff Z-scores were unchanged on the 11 scorable matched passing pairs. Fixed bias 3.0 increased mean post-Ruff Z-score by 0.440 over the current checkpoint on 10 scorable matched passing pairs. Each comparison requires both arms to pass the original and Ruff tests and to have a post-Ruff Z-score.

Ruff retained all original passes. Among passing solutions with scores available before and after Ruff, mean within-arm changes were +0.104 on 10 pairs for each GRPO arm and −0.048 on nine pairs for fixed bias 3.0. The unresolved-boundary counts were two, two and one per arm. They remain in the Pass@1 denominators.

The larger update moved the policy on training traces. On the final held-out cohort it yielded the same correctness, pass retention and paired detection scores on correct solutions as the current checkpoint. The smaller scorable subset suggests a post-Ruff detection advantage for fixed bias 3.0 on this cohort. A larger sample with higher detector coverage is needed to estimate its magnitude.

## Artifacts

- Generation ZIP SHA-256 `f53e6886be0bccdbf6b8475202127e44a80dbe768bc26285a31808b38fb63796`
- HPC grades JSONL SHA-256 `56891bb08b2e28b3bcba127a365eeddfe30473810eba5b31062ad535580fe402`
