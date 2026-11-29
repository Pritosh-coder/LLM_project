"""Rescore cached, distinct CodeTracer trigram evidence without generation."""
from __future__ import annotations

import math


def rescore(features: list[dict], *, switch_threshold: float = .5,
            min_positions: int = 20, entropy_threshold: float | None = None) -> dict:
    if not 0 <= switch_threshold <= 1 or min_positions < 1:
        raise ValueError('Invalid detector configuration')
    if entropy_threshold is not None and entropy_threshold < 0:
        raise ValueError('Invalid entropy threshold')
    selected = [f for f in features if f['switch_probability'] > switch_threshold
                and (entropy_threshold is None or f.get('entropy') is not None and f['entropy'] > entropy_threshold)]
    n = len(selected)
    green = sum(bool(f['green']) for f in selected)
    return dict(scored_tokens=n, green_count=green, green_fraction=green / n if n else None,
                z_score=(2 * green - n) / math.sqrt(n) if n >= min_positions else None,
                continuous_z=(2 * green - n) / math.sqrt(n) if n else None)


def calibrate_clustered(rows: list[dict], *, target_fpr: float = .01) -> dict:
    """One independent prompt is one control unit; duplicate generations are rejected."""
    if not 0 < target_fpr < 1:
        raise ValueError('Invalid target FPR')
    prompts = [row['task_id'] for row in rows]
    if len(set(prompts)) != len(prompts):
        raise ValueError('Repeated prompt controls require prompt-cluster calibration')
    scores = [row.get('z_score') for row in rows]
    if any(z is not None and not math.isfinite(z) for z in scores):
        raise ValueError('Nonfinite control score')
    values = sorted((z for z in scores if z is not None), reverse=True)
    allowed = math.floor(target_fpr * len(rows))
    threshold = values[min(allowed, len(values) - 1)] if values else None
    observed = sum(z > threshold for z in values) / len(rows) if threshold is not None else 0.0
    return dict(threshold=threshold, n_prompts=len(rows), scorable=len(values),
                observed_fpr=observed, underpowered=len(rows) < 300,
                decision='strict_gt')


def auc(controls: list[float | None], positives: list[float | None], *, overall=False):
    a = [(-float('inf') if z is None else z) for z in controls] if overall else [z for z in controls if z is not None]
    b = [(-float('inf') if z is None else z) for z in positives] if overall else [z for z in positives if z is not None]
    if not a or not b:
        return None
    wins = sum((x > y) + .5 * (x == y) for x in b for y in a)
    return wins / (len(a) * len(b))
