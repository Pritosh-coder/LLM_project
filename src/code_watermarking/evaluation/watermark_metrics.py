"""Report AUROC and thresholded TPR and FPR.

TODO (metrics owner):
* ``labels``: 1 = watermarked, 0 = unwatermarked/human. ``scores``: z-scores.
* Return ``{"auroc", "tpr_at_fpr_1pct", "threshold_at_fpr_1pct",
  "tpr_at_z4", "fpr_at_z4"}``. Use ``sklearn.metrics.roc_curve`` and take the
  largest TPR whose FPR <= target (``target_fpr`` in configs/evaluation.yaml).
* Choose the threshold on a validation split, not on the test set
  (docs/experiments.md).
* Reuse ``detection.auroc.auroc`` for the AUROC value.
"""


def evaluate_detection(labels: list[int], scores: list[float]) -> dict:
    """Return AUROC and TPR/FPR at the configured operating points."""
    raise NotImplementedError("watermark_metrics is planned")
