# OpenCoder HumanEval Ruff pilot

## Scope

This pilot evaluates whether Ruff formatting changes detector Z-scores for completions generated from HumanEval tasks 3–22 with the pinned OpenCoder configuration. It is a robustness-pipeline check, not a functional-correctness or benchmark claim.

- Tasks attempted: 20
- Methods: unwatermarked, Green-Red, SWEET
- SWEET entropy threshold: 0.05
- Transformation: `ruff format --isolated -`
- Replay tolerance: 0.05 nats with zero entropy-gate mismatches required
- Generated code was parsed and AST equality was checked before and after formatting.
- Generated code was not executed.

## Verified results

The Kaggle process completed with return code 0.

| Method | Valid comparisons | Other status | Ruff changed | Detector | Scorable pairs | Mean post − pre Z |
|---|---:|---|---:|---|---:|---:|
| Unwatermarked | 19 | 1 invalid original syntax | 17 | Green-Red | 17 | -0.1479 |
| Unwatermarked | 19 | 1 invalid original syntax | 17 | SWEET | 10 | +0.0419 |
| Green-Red | 19 | 1 replay mismatch | 18 | Green-Red | 18 | -0.3560 |
| Green-Red | 19 | 1 replay mismatch | 18 | SWEET | 9 | -0.2136 |
| SWEET | 19 | 1 replay mismatch | 18 | Green-Red | 18 | -0.3560 |
| SWEET | 19 | 1 replay mismatch | 18 | SWEET | 9 | -0.2136 |

The SWEET detector had 10 scorable changed samples before formatting and 9 after formatting for the watermarked outputs. Therefore, a paired mean alone does not capture the coverage loss.

## Interpretation

Ruff formatting reduced the mean paired Z-score for both detectors on the watermarked outputs in this small pilot. Green-Red and SWEET rows are identical because the threshold-0.05 SWEET generations in the preceding 20-task pilot had identical token sequences to Green-Red; this does not establish equivalence between the methods.

The unwatermarked SWEET mean increased slightly on its 10 scorable pairs, illustrating why paired distributions, coverage, confidence intervals, and negative controls are needed before drawing conclusions.

## Exceptions and limitations

- HumanEval/14 unwatermarked output had invalid original syntax.
- HumanEval/20 Green-Red and SWEET outputs failed entropy replay parity and were excluded.
- No generated completion was executed, so functional correctness and pass@1 were not measured.
- Twenty tasks are insufficient for final benchmark conclusions.
- The temporary Kaggle output directory was later cleared. This report records the complete console summary supplied from the successful run; no per-sample artifact is claimed to remain available.
- A secured, resource-limited execution backend is still required before correctness-gated rewards or training can be validated.

## Next steps

1. Persist future per-sample JSONL and summaries before ending a Kaggle session.
2. Investigate the HumanEval/20 replay mismatch.
3. Add seeded bootstrap confidence intervals and coverage reporting to the full benchmark.
4. Run isolated functional tests only after a vetted sandbox backend is available.
