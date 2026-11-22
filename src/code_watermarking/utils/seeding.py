"""Random seed helpers."""

import random


def seed_python(seed: int) -> None:
    """Seed Python's random generator."""
    random.seed(seed)
