"""Binomial-normal approximation for green-token counts."""

from math import sqrt


def z_score(green_count: int, token_count: int, green_probability: float) -> float:
    """Return the standardized count for a nonempty scored span."""
    if token_count <= 0 or not 0 <= green_count <= token_count:
        raise ValueError("Require 0 <= green_count <= token_count and token_count > 0")
    if not 0 < green_probability < 1:
        raise ValueError("Green probability must be in (0, 1)")
    expected = token_count * green_probability
    return (green_count - expected) / sqrt(expected * (1 - green_probability))
