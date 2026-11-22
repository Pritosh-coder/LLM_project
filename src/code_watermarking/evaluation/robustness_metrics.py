"""Summarize paired detector scores after a robustness transformation."""

from math import isfinite
from random import Random
from statistics import mean, median, quantiles


def compare_scores(
    before: list[float | None],
    after: list[float | None],
    *,
    transformation_failed: list[bool] | None = None,
    seed: int = 42,
    bootstrap_samples: int = 1000,
) -> dict:
    """Report before-minus-after Z-score drops and paired bootstrap intervals.

    Inputs must be aligned in task order. None means the detector did not return
    a score. Supply transformation failures separately to distinguish failures
    from successful transformations with insufficient token evidence. Score
    summaries and the interval use only samples scored on both sides.
    """
    if len(before) != len(after):
        raise ValueError("Before and after scores must have the same length")
    if transformation_failed is not None and len(transformation_failed) != len(before):
        raise ValueError("Transformation failure flags must align with scores")
    if bootstrap_samples < 2:
        raise ValueError("At least two bootstrap samples are required")
    if any(score is not None and not isfinite(score) for series in (before, after) for score in series):
        raise ValueError("Scores must be finite or None")

    flags = transformation_failed if transformation_failed is not None else [False] * len(before)
    if any(failed and score is not None for failed, score in zip(flags, after, strict=True)):
        raise ValueError("A failed transformation cannot have an after score")

    pairs = [(a, b) for a, b in zip(before, after, strict=True) if a is not None and b is not None]
    result = {
        "n": len(before),
        "n_failed": None if transformation_failed is None else sum(flags),
        "n_before_scorable": sum(score is not None for score in before),
        "n_after_scorable": sum(score is not None for score in after),
        "n_paired": len(pairs),
        "mean_z_before": None,
        "median_z_before": None,
        "mean_z_after": None,
        "median_z_after": None,
        "mean_paired_drop": None,
        "bootstrap_95_ci": None,
    }
    if not pairs:
        return result

    a, b = zip(*pairs, strict=True)
    drops = [left - right for left, right in pairs]
    rng = Random(seed)
    bootstrap = [mean(rng.choices(drops, k=len(drops))) for _ in range(bootstrap_samples)]
    percentiles = quantiles(bootstrap, n=40, method="inclusive")
    result.update(
        mean_z_before=mean(a),
        median_z_before=median(a),
        mean_z_after=mean(b),
        median_z_after=median(b),
        mean_paired_drop=mean(drops),
        bootstrap_95_ci=(percentiles[0], percentiles[-1]),
    )
    return result
