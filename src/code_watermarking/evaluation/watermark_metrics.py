"""Detection metrics: AUROC, calibrated thresholds, TPR/FPR and coverage.

Labels: 1 = watermarked, 0 = unwatermarked or human. Scores: z-scores, where
None means the detector abstained (too few scored tokens).

Protocol (docs/metrics.md): choose the threshold on *validation negatives*
with ``calibrate_threshold`` and pass it to ``evaluate_detection`` on the
test split. Never choose it on test data.

AI-assisted contribution (mentor tooling); cite as such in the report.
"""

from collections.abc import Sequence
from math import ceil, isfinite

from code_watermarking.detection.auroc import auroc


def calibrate_threshold(negative_scores: Sequence[float | None], target_fpr: float) -> dict:
    """Return the smallest strict cutoff whose empirical FPR <= target_fpr.

    Abstentions count as negatives that are never flagged, so they lower the
    FPR. The result also reports the minimum number of scorable negatives for
    the target to be meaningful: at least 1 / target_fpr, otherwise the cutoff
    is just the maximum negative and is unstable.
    """
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be in (0, 1)")
    if not negative_scores:
        raise ValueError("Need at least one negative")
    scored = sorted(s for s in negative_scores if s is not None)
    if any(not isfinite(s) for s in scored):
        raise ValueError("Scores must be finite or None")
    allowed = int(target_fpr * len(negative_scores))  # negatives allowed above cutoff
    if not scored:
        threshold = float("-inf")
    elif allowed >= len(scored):
        threshold = float("-inf")
    else:
        # Strict rule z > threshold flags exactly the `allowed` largest (ties aside).
        threshold = scored[len(scored) - allowed - 1]
    achieved = sum(s > threshold for s in scored) / len(negative_scores)
    return {
        "threshold": threshold,
        "target_fpr": target_fpr,
        "achieved_fpr": achieved,
        "n_negatives": len(negative_scores),
        "n_scorable_negatives": len(scored),
        "min_negatives_recommended": ceil(1 / target_fpr),
        "stable": len(negative_scores) >= ceil(1 / target_fpr) * 3,
    }


def evaluate_detection(
    labels: Sequence[int],
    scores: Sequence[float | None],
    *,
    threshold: float | None = None,
    fixed_z: float = 4.0,
) -> dict:
    """Return AUROC (abstentions ranked lowest), coverage and operating points.

    ``threshold`` should come from ``calibrate_threshold`` on validation data.
    """
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must be aligned and nonempty")
    if set(labels) != {0, 1}:
        raise ValueError("Need both classes")
    finite = [s for s in scores if s is not None]
    if any(not isfinite(s) for s in finite):
        raise ValueError("Scores must be finite or None")
    floor = (min(finite) - 1.0) if finite else 0.0
    filled = [floor if s is None else s for s in scores]

    def rates(cut: float) -> tuple[float, float]:
        pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
        neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
        tpr = sum(s is not None and s > cut for s in pos) / len(pos)
        fpr = sum(s is not None and s > cut for s in neg) / len(neg)
        return tpr, fpr

    def coverage(label: int) -> float:
        group = [s for s, y in zip(scores, labels, strict=True) if y == label]
        return sum(s is not None for s in group) / len(group)

    tpr_z, fpr_z = rates(fixed_z)
    scorable = [(y, s) for y, s in zip(labels, scores, strict=True) if s is not None]
    result = {
        "auroc": auroc(list(labels), filled),
        "auroc_scorable_only": (
            auroc([y for y, _ in scorable], [s for _, s in scorable])
            if {y for y, _ in scorable} == {0, 1}
            else None
        ),
        "coverage_positive": coverage(1),
        "coverage_negative": coverage(0),
        f"tpr_at_z{fixed_z:g}": tpr_z,
        f"fpr_at_z{fixed_z:g}": fpr_z,
        "threshold": threshold,
        "tpr_at_threshold": None,
        "fpr_at_threshold": None,
    }
    if threshold is not None:
        result["tpr_at_threshold"], result["fpr_at_threshold"] = rates(threshold)
    return result
