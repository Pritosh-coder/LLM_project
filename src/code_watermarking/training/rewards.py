"""Combine externally evaluated policy reward components."""

from math import isfinite, tanh


def weighted_reward(
    correctness: float,
    detectability: float,
    robustness: float,
    *,
    weights: tuple[float, float, float],
) -> float:
    """Combine three finite scalar reward components with configured weights."""
    values = (correctness, detectability, robustness)
    if len(weights) != len(values) or not all(map(isfinite, (*values, *weights))):
        raise ValueError("Expected three finite reward components and weights")
    return sum(value * weight for value, weight in zip(values, weights, strict=True))


def refactoring_robustness_reward(
    post_transform_z: float | None,
    *,
    original_tests_passed: bool,
    transformed_tests_passed: bool,
    target_z: float,
    scale: float = 1.0,
) -> float:
    """Return bounded credit for detection after a correctness-preserving transform.

    A missing score receives zero training credit. Evaluation should still
    record it as missing. Test outcomes must come from the isolated evaluator.
    The score mapping has its midpoint at target_z and rises with post-transform Z.
    """
    if not isfinite(target_z) or not isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite target_z and positive finite scale")
    if post_transform_z is not None and not isfinite(post_transform_z):
        raise ValueError("Expected a finite post-transform Z-score or None")
    if not original_tests_passed or not transformed_tests_passed or post_transform_z is None:
        return 0.0
    return (1.0 + tanh((post_transform_z - target_z) / scale / 2.0)) / 2.0
