"""Report paired changes and transformation failure counts.

TODO (metrics owner):
* Input: z-scores of the same samples before (identity) and after one
  transformation, aligned by (task_id, seed, method). ``None`` in ``after``
  means the transformation failed.
* Return a dict with: ``n``, ``n_failed``, mean/median z before and after,
  mean paired drop (before - after), and a bootstrap 95% CI for the mean drop
  (``random.Random(seed)``, ~1000 resamples).
* Separately (in the script), recompute AUROC and TPR@1%FPR on the transformed
  watermarked samples vs the *transformed* unwatermarked controls. That is the
  headline robustness number in the brief.
"""


def compare_scores(before: list[float], after: list[float | None]) -> dict:
    """Summarize paired score changes and count failed transformations."""
    raise NotImplementedError("robustness_metrics is planned")
