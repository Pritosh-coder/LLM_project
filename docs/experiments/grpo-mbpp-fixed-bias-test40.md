# Fixed-bias comparison on 40 fresh MBPP test tasks

The three arms used the same prompts and seeds with the pinned OpenCoder and CodeTracer SFT setup. Fixed bias was applied at positions where base-model entropy exceeded 0.05 nats and the CodeTracer switch was active. The cohort excluded the 140 tasks from earlier MBPP test runs.

## Correctness and Ruff robustness

| Metric | Bias 0 | Bias 1.5 | Bias 3.0 |
|---|---:|---:|---:|
| Original Pass@1 | 13/40 | 12/40 | 14/40 |
| Ruff Pass@1 | 13/40 | 12/40 | 14/40 |
| Original passes retained after Ruff | 13/13 | 12/12 | 14/14 |
| Original Z-score coverage | 23/40 | 20/40 | 20/40 |
| Ruff Z-score coverage | 23/40 | 20/40 | 20/40 |
| Retained passes with both Z-scores | 6/13 | 4/12 | 6/14 |
| Mean Z-score change after Ruff among those pairs | +0.001 | +0.104 | −0.033 |

Against bias 0, bias 1.5 gained two passes and lost three. Bias 3.0 gained three and lost two. Both counts also apply after Ruff. Among tasks where both arms passed before and after Ruff and both post-Ruff Z-scores were available, mean post-Ruff Z-score gains against bias 0 were +0.665 for bias 1.5 (three pairs) and +0.785 for bias 3.0 (four pairs).

Bias 3.0 had one additional pass relative to bias 0 and higher post-Ruff Z-scores on the small scorable passing subset. The observed advantage requires replication on a larger cohort.

## Grading and artifacts

All 240 HPC records matched their source hashes. MBPP/473 at bias 0 timed out on the original submission. Its Ruff submission had identical source bytes and the same SHA-256 and independently returned a fail verdict. The analysis uses that verdict for the original. The two, three and one unresolved tasks at biases 0, 1.5 and 3.0 respectively remain in the Pass@1 denominators.

- Generation ZIP SHA-256 `90d587a21335d0f8a738565bc9306cf2128dace88694bca03fac42f9851db1a2`
- HPC grades JSONL SHA-256 `f32cae6f2da89a1876997947c1d3eb2c95e41e9eab3a3957ceee9c910f5725ab`
