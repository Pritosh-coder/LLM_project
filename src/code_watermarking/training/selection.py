"""Deterministic development-only checkpoint selection."""


def selection_key(metrics: dict) -> tuple:
    """Prioritize correctness-gated reward, then coverage and safety metrics."""
    return (float(metrics['mean_reward']), float(metrics['coverage']),
            float(metrics['correctness']), float(metrics['detectability']),
            float(metrics['robustness']),
            -int(metrics['cursor']))


def should_select(candidate: dict, incumbent: dict | None) -> bool:
    return incumbent is None or selection_key(candidate) > selection_key(incumbent)
