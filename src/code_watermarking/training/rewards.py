"""Combine externally evaluated policy reward components."""


def weighted_reward(
    correctness: float,
    detectability: float,
    robustness: float,
    *,
    weights: tuple[float, float, float],
) -> float:
    """Combine three finite scalar reward components with configured weights."""
    from math import isfinite

    values = (correctness, detectability, robustness)
    if len(weights) != len(values) or not all(map(isfinite, (*values, *weights))):
        raise ValueError("Expected three finite reward components and weights")
    return sum(value * weight for value, weight in zip(values, weights, strict=True))
