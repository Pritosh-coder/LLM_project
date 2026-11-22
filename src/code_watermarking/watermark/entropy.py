"""Entropy utilities for entropy-aware watermark experiments."""

from math import isclose, log


def shannon_entropy(probabilities: list[float]) -> float:
    """Calculate Shannon entropy in nats."""
    if any(not 0 <= p <= 1 for p in probabilities) or not isclose(sum(probabilities), 1):
        raise ValueError("Expected a normalized probability distribution")
    return -sum(p * log(p) for p in probabilities if p > 0)
