"""Paired statistics for the final report tables.

* ``wilson_interval``: 95% CI for a pass rate (better than normal at small n).
* ``exact_mcnemar``: paired Pass@1 comparison of two arms on the same tasks.
* ``paired_bootstrap``: task-level bootstrap CI for a mean paired difference.
* ``auroc_bootstrap``: CI for AUROC, resampling positives and negatives.
* ``null_diagnostics``: checks that negative z-scores look like N(0, 1).

AI-assisted contribution (mentor tooling); cite as such in the report.
"""

from collections.abc import Sequence
from math import comb, isfinite, sqrt
from random import Random
from statistics import mean, pstdev

from code_watermarking.detection.auroc import auroc


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("Require 0 <= successes <= n and n > 0")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def exact_mcnemar(a_passed: Sequence[bool], b_passed: Sequence[bool]) -> dict:
    """Two-sided exact McNemar test on discordant pairs."""
    if len(a_passed) != len(b_passed) or not a_passed:
        raise ValueError("Arms must be aligned and nonempty")
    only_a = sum(a and not b for a, b in zip(a_passed, b_passed, strict=True))
    only_b = sum(b and not a for a, b in zip(a_passed, b_passed, strict=True))
    discordant = only_a + only_b
    if discordant == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2 * sum(comb(discordant, i) for i in range(k + 1)) / 2**discordant)
    return {
        "n": len(a_passed),
        "only_a": only_a,
        "only_b": only_b,
        "difference": (sum(a_passed) - sum(b_passed)) / len(a_passed),
        "p_value": p,
    }


def paired_bootstrap(
    differences: Sequence[float], *, samples: int = 10_000, seed: int = 42
) -> dict:
    """Mean of per-task paired differences with a percentile 95% CI."""
    values = list(differences)
    if not values or any(not isfinite(v) for v in values):
        raise ValueError("Need finite differences")
    rng = Random(seed)
    boots = sorted(mean(rng.choices(values, k=len(values))) for _ in range(samples))
    return {
        "n": len(values),
        "mean": mean(values),
        "ci95": (boots[int(0.025 * samples)], boots[int(0.975 * samples) - 1]),
    }


def auroc_bootstrap(
    positive: Sequence[float], negative: Sequence[float], *, samples: int = 2000, seed: int = 42
) -> dict:
    if not positive or not negative:
        raise ValueError("Need both classes")
    rng = Random(seed)
    labels = [1] * len(positive) + [0] * len(negative)
    point = auroc(labels, list(positive) + list(negative))
    boots = sorted(
        auroc(
            labels,
            rng.choices(list(positive), k=len(positive))
            + rng.choices(list(negative), k=len(negative)),
        )
        for _ in range(samples)
    )
    return {
        "auroc": point,
        "ci95": (boots[int(0.025 * samples)], boots[int(0.975 * samples) - 1]),
    }


def null_diagnostics(negative_z: Sequence[float | None]) -> dict:
    """Summarize negatives. A valid binomial detector gives mean ~0, sd ~1.

    ``expected_above_4`` is the N(0, 1) rate (3.2e-5). A mean far above 0
    means the null green fraction is not gamma for this generator.
    """
    scored = [z for z in negative_z if z is not None]
    if not scored:
        return {"n": len(negative_z), "n_scorable": 0}
    return {
        "n": len(negative_z),
        "n_scorable": len(scored),
        "mean": mean(scored),
        "sd": pstdev(scored),
        "max": max(scored),
        "fraction_above_2": sum(z > 2 for z in scored) / len(scored),
        "fraction_above_4": sum(z > 4 for z in scored) / len(scored),
        "expected_above_2": 0.02275,
        "expected_above_4": 3.17e-5,
        "looks_standard_normal": abs(mean(scored)) < 3 / sqrt(len(scored)) + 0.1
        and 0.7 < pstdev(scored) < 1.3,
    }
