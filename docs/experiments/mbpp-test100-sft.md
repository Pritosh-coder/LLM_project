# OpenCoder SFT watermark on MBPP-Test

This experiment evaluates a supervised CodeTracer watermark head before GRPO. The frozen OpenCoder revision was `6d857a7e2ea67aa49af9deb80bad1eb460246b9d`. The head used CodeTracer commit `b36003c1bfd4250127561a1f6f94e7240827a7c0`. [Upstream CodeTracer](https://github.com/TimeLovercc/CodeTracer/tree/b36003c1bfd4250127561a1f6f94e7240827a7c0)

## Protocol

- Dataset: `google-research-datasets/mbpp`, full configuration, revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`. The head trained on 48 train-split tasks with 12 validation tasks. Epoch 3 had the lowest validation loss (3.8318). Checkpoint SHA-256: `398b5c791cac79db554dab4094db720760fc8fdc2e03570c7921042a00959ca9`.
- Calibration used 100 additional train-split control tasks. Of 92 exact boundaries, 36 were scorable. The upper order statistic for a 5% target among scorable controls was rank 36 of 36. Freeze the strict decision rule `z > 6.454972243679028`.
- Test selection: sample 100 of 500 sorted test IDs with Python Random seed 20261125. Reset sampling seed 42 per arm and task. Temperature 0.8, top-p 1, top-k 0, maximum 256 new tokens. Both arms used identical prompts including a reference-derived function-name hint where applicable.
- The learned head uses a two-token context, top-half green list, switch probability above 0.5 and logit bias 2. Score distinct trigrams within the extracted solution using the original generated token prefix. Require 20 active scored positions. This evaluates detection with access to sampled token IDs; standalone retokenization of arbitrary source text requires separate verification.
- All 200 outputs reached the token cap. Extraction required a parseable solution and exact decoded prefix and stopped at recognized top-level test, fence or next-problem markers. Record unresolved boundaries and insufficient positions as abstentions.

## Results

| Outcome | Unwatermarked | CodeTracer SFT |
|---|---:|---:|
| Completions | 100 | 100 |
| Exact boundaries | 94 | 94 |
| Scorable | 46 | 40 |
| Positive among scorable | 1/46 (2.2%) | 2/40 (5.0%) |
| Passed MBPP tests among 90 boundary-matched tasks | 28/90 | 28/90 |

Both arms were scorable on 34 tasks. The SFT score was higher on 26, equal on 6 and lower on 2. The mean paired increase was 0.758. The calibrated detector identified two of the 100 watermarked outputs, with 60 abstentions.

The resource-limited IIT Delhi Apptainer runner executed 180 programs paired by task and verified solution hash. Both arms passed on 26 tasks and failed on 60. Only control passed on tasks 23 and 330. Only SFT passed on 163 and 214. Equal totals on this one-seed subset do not establish equivalence.

Task 177 crossed the cutoff in both arms and both failed the tests. Task 402 crossed it in the SFT arm and failed a supplementary sandbox test. Its control boundary was unresolved, so the supplementary result is excluded from the 90-pair table. Neither of the two detected SFT outputs passed the functional tests.

## Source-text detection

Retokenization reproduced the sampled token IDs for 279 of 280 exact-boundary solutions across calibration and test. MBPP/440 in the SFT arm changed from z = 1.786 to 1.361 and stayed below the cutoff. Recalibration from source text yielded the same strict cutoff, z > 6.454972243679028, and all test decisions matched the sampled-ID analysis. See `codetracer_text_detection_audit.zip`.

## Ruff formatting

Ruff 0.11.13 formatted all 188 exact-boundary test solutions using `ruff format --isolated --stdin-filename solution.py -`. Original and formatted code were both scored from source text with the same frozen detector and cutoff.

| Method | Text changed | Scorable before → after | Positive before → after | Mean Δz on changed solutions scorable both times |
|---|---:|---:|---:|---:|
| Unwatermarked | 82/94 | 46 → 44 | 1 → 1 | +0.044 (40 solutions) |
| CodeTracer SFT | 81/94 | 40 → 39 | 2 → 1 | −0.148 (36 solutions) |

The watermarked output for MBPP/177 remained positive (7.839 → 7.603), and its control remained a false positive. The watermarked output for MBPP/402 fell below the cutoff (6.656 → 6.193). Both of those watermarked outputs failed their original functional tests.

All 47 changed solutions that had passed the original tests passed again in the Apptainer sandbox after formatting (24/24 controls and 23/23 SFT solutions). Each functional result was matched to the formatted code by SHA-256. In this passing subset, 9 controls and 5 SFT solutions were scorable both times. Their mean Δz values were +0.028 and −0.083, respectively. Both arms had zero detections before and after formatting in this subset, so retention among functionally correct detections could not be estimated.

Ruff detection records are in `codetracer_mbpp_test100_ruff.zip`. The sandbox retest records are in `functional_results_101513b24b44.jsonl`.

## Artifact provenance

Generation run ID: `1d0038b1f0586bf8`. Calibration run ID: `efe81a1ddc09ea28`. The scored test archive is `codetracer_mbpp_test100_scored.zip`. Paired sandbox records are in `functional_results_e02b8d5f170e.jsonl`; the task 402 supplementary record is in `functional_results_34e70d2935cd.jsonl`. These filenames identify experiment artifacts held outside Git. The supplementary solution SHA-256 is `1a8f57ce050f8b578d14ff0e9f30cd2a26960614987caefaf48c468a6b09a428`.
